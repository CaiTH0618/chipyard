import asyncio
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from online.host.serve import Board, Pending, Service, VISION_TIMING, WORD
from online.host.wire import ONLINE_COMMAND, SERVE_INFER, SERVE_INHERIT, SERVE_TEST


class OnlineMailboxTest(unittest.IsolatedAsyncioTestCase):
    def test_vision_timing_is_separate_from_logits(self):
        board = Board.__new__(Board)
        board.plan = {"vision_timing": True}
        board.models = {"pointnet": {"output_cols": 2}}
        board.model_ids = {name: i for i, name in enumerate(board.models)}
        item = SimpleNamespace(id=1, request={"op": "infer", "model": "pointnet"}, received=0)
        logits = b"\x00\x00\x00\x3c"
        reply = board.decode(item, 0, logits + VISION_TIMING.pack(3, 7, 4), 0, 1, 10, 20)
        self.assertEqual(reply["result"]["logits_fp16_hex"], logits.hex())
        self.assertEqual(reply["rocket_cycles"], {"relocation": 3, "cnpu": 7, "longest_subgraph": 4})

    async def test_registration_and_payload_publication_are_distinct(self):
        board = Board.__new__(Board)
        board.base, board.stride = 0x10000, 0x1000
        board.models = {"pointnet": {}}
        board.model_ids = {name: i for i, name in enumerate(board.models)}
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
        self.assertEqual(descriptor[5:], (SERVE_INHERIT,) * 6)
        first.payload = b"input"
        board.cycle(deque(), slots)
        self.assertEqual(board.dma.write.call_args_list[-3:], [
            call(0x10080, b"input"), call(0x10010, WORD.pack(5)), call(0x10004, WORD.pack(1)),
        ])

    async def test_transport_waits_on_cfos_during_test_measurement(self):
        board = Board.__new__(Board)
        transport = Mock()
        board.refresh = transport.refresh
        board.refresh.side_effect = [12, 0]
        board.dma = transport.dma
        board.ack_address = 0x10000
        board.channel = transport.channel
        board.channel.receive.return_value = WORD.pack(12)
        self.assertEqual(board.cycle(deque(), {}), [])
        self.assertEqual(transport.mock_calls, [
            call.refresh(), call.dma.write(0x10000, WORD.pack(12)),
            call.channel.receive(WORD.size), call.refresh(),
        ])

    async def test_request_order_does_not_depend_on_payload_readiness(self):
        board = SimpleNamespace(models={"pointnet": {}}, profiles=["default"])
        service = Service(board)
        infer = service.register({"op": "infer", "model": "pointnet"})
        test = service.register({"op": "test"})
        self.assertIsNone(infer.payload)
        self.assertEqual([item.id for item in service.pending], [1, 2])
        self.assertIs(service.tests[2], test.future)
        self.assertEqual(test.request["op"], "test")
