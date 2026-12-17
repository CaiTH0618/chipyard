import asyncio
from collections import deque
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call as call_mock

from online.host.serve import Board, Pending, Service, VISION_SCHEDULING, VISION_TIMING, WORD, admin_socket, call, listen
from online.host.wire import (ONLINE_COMMAND, SERVE_CANCELLED, SERVE_INFER, SERVE_INHERIT,
                              SERVE_INPUT_TIMEOUT, SERVE_TEST, TEST_CANCEL_OFFSET)


class OnlineMailboxTest(unittest.IsolatedAsyncioTestCase):
    def test_vision_timing_is_separate_from_logits(self):
        board = Board.__new__(Board)
        board.plan = {"vision_timing": True}
        board.models = {"pointnet": {"output_cols": 2}}
        board.model_ids = {name: i for i, name in enumerate(board.models)}
        item = SimpleNamespace(id=1, request={"op": "infer", "model": "pointnet"}, received=0)
        logits = b"\x00\x00\x00\x3c"
        lease = 5 | (524288 << 32)
        reply = board.decode(item, 0, logits + VISION_TIMING.pack(3, 7, 4)
                             + VISION_SCHEDULING.pack(lease, lease, 0, 0), 0, 1, 10, 20)
        self.assertEqual(reply["leases"]["first"], {"mask": 5, "offset_bytes": 0, "bytes": 524288})
        self.assertEqual(reply["result"]["logits_fp16_hex"], logits.hex())
        self.assertEqual(reply["rocket_cycles"], {"relocation": 3, "cnpu": 7, "longest_subgraph": 4})

    async def test_registration_and_payload_publication_are_distinct(self):
        board = Board.__new__(Board)
        board.base, board.stride = 0x10000, 0x1000
        board.models = {"pointnet": {}}
        board.model_ids = {name: i for i, name in enumerate(board.models)}
        board.pause_started = None
        board.refresh = Mock(return_value=0)
        board.channel = SimpleNamespace(timeout=1)
        board.dma = Mock()
        board.dma.read.return_value = WORD.pack(0)
        loop = asyncio.get_running_loop()
        first = Pending(1, {"op": "infer", "model": "pointnet"}, loop.create_future(), 0, None)
        test = Pending(2, {"op": "test"}, loop.create_future(), 0, b"")
        slots = {}
        board.cycle(deque((first, test)), slots)
        self.assertEqual(list(slots.values()), [first, test])
        self.assertFalse(first.sent)
        self.assertTrue(test.sent)
        descriptor = ONLINE_COMMAND.unpack(WORD.pack(1) + board.dma.write.call_args_list[0].args[1])
        self.assertEqual(descriptor[:5], (1, 0, SERVE_INFER, 0, 0))
        self.assertEqual(descriptor[5:], (SERVE_INHERIT,) * 7 + (0,))
        first.payload = b"input"
        board.cycle(deque(), slots)
        self.assertEqual(board.dma.write.call_args_list[-3:], [
            call_mock(0x10080, b"input"), call_mock(0x10010, WORD.pack(5)), call_mock(0x10004, WORD.pack(1)),
        ])

    async def test_transport_uses_only_bram_for_cancellation_during_measurement(self):
        board = Board.__new__(Board)
        transport = Mock()
        board.refresh = transport.refresh
        board.refresh.return_value = 12
        board.pause_started = None
        board.snapshot = {"test_id": 12, "test_config": {"hbm_rate": 0}}
        board.dma = transport.dma
        board.ack_address = 0x20000
        board.base, board.stride = 0x10000, 0x1000
        board.dma.read.return_value = WORD.pack(0)
        board.channel = transport.channel
        board.channel.timeout = 60
        board.channel.request.side_effect = TimeoutError
        test = Pending(12, {"op": "test"}, asyncio.get_running_loop().create_future(), 0, b"",
                       terminal=SERVE_CANCELLED)
        self.assertEqual(board.cycle(deque(), {0: test}), [])
        self.assertEqual(transport.mock_calls, [
            call_mock.refresh(), call_mock.dma.read(0x10040, WORD.size),
            call_mock.dma.write(0x20000, WORD.pack(12)),
        ])
        transport.reset_mock()
        self.assertEqual(board.cycle(deque(), {0: test}), [])
        self.assertEqual(transport.mock_calls, [
            call_mock.channel.session.write(TEST_CANCEL_OFFSET, WORD.pack(12)),
            call_mock.channel.request(timeout=0),
        ])
        transport.reset_mock()
        self.assertEqual(board.cycle(deque(), {0: test}), [])
        self.assertEqual(transport.mock_calls, [call_mock.channel.request(timeout=0)])
        transport.reset_mock()
        board.channel.request.side_effect = None
        board.channel.receive.return_value = WORD.pack(12)
        board.refresh.return_value = 0
        self.assertEqual(board.cycle(deque(), {}), [])
        self.assertIsNone(board.pause_started)
        self.assertEqual(transport.mock_calls, [
            call_mock.channel.request(timeout=0), call_mock.channel.receive(WORD.size), call_mock.refresh(),
        ])

    async def test_request_order_does_not_depend_on_payload_readiness(self):
        board = SimpleNamespace(models={"pointnet": {}}, profiles=["default"])
        service = Service(board)
        infer = service.register({"op": "infer", "model": "pointnet"})
        test = service.register({"op": "test"})
        self.assertIsNone(infer.payload)
        self.assertEqual([item.id for item in service.pending], [1, 2])
        self.assertIs(service.tests[2], test)
        self.assertEqual(test.request["op"], "test")

    async def test_stalled_input_becomes_terminal_without_publishing_payload(self):
        board = SimpleNamespace(models={"pointnet": {}}, profiles=["default"], client_info={})
        service = Service(board, input_timeout=.01)
        request = service.register({"op": "infer", "model": "pointnet"})
        reader = asyncio.StreamReader()
        writer = Mock()
        async def drain():
            return None
        writer.drain = drain
        await service.receive_input(request, reader, writer)
        self.assertEqual(request.terminal, SERVE_INPUT_TIMEOUT)
        self.assertIsNone(request.payload)

    async def test_socket_permissions_and_repeatable_test_status(self):
        board = SimpleNamespace(models={}, profiles=["default"], snapshot={}, last_hbm=None)
        service = Service(board)
        test = service.register({"op": "test"})
        test.future.set_result({"state": "cancelled", "error": "request cancelled"})
        stop = asyncio.Event()
        service.run = stop.wait
        with TemporaryDirectory() as folder:
            user = Path(folder) / "serve.sock"
            admin = admin_socket(user)
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.bind(str(Path(folder) / "probe.sock"))
                except PermissionError:
                    self.skipTest("sandbox disallows binding Unix sockets")
            task = asyncio.create_task(listen(service, user))
            try:
                async with asyncio.timeout(2):
                    while not admin.exists():
                        if task.done():
                            await task
                        await asyncio.sleep(.001)
                self.assertEqual(admin.stat().st_mode & 0o777, 0o600)
                self.assertIn("not allowed", (await call(user, {"op": "status"}))["error"])
                self.assertIn("not allowed", (await call(admin, {"op": "infer"}))["error"])
                await call(admin, {"op": "wait", "id": test.id})
                status = await call(admin, {"op": "status", "test": test.id})
                self.assertEqual(status["state"], "cancelled")
            finally:
                stop.set()
                await task
