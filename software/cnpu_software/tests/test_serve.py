import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from online.host.serve import Service


class FakeBoard:
    models = {"pointnet": {}, "mobilenet_v2": {}}
    rate, max_rate, version = 0, 64000, 0
    profile = "default"
    profiles = {name: {"resources": {}} for name in ("default", "shared-512k")}
    channel = SimpleNamespace(run=42)

    def __init__(self):
        self.calls = []

    def execute(self, seq, request):
        self.calls.append((seq, request["op"]))
        if request["op"] == "set":
            self.rate = request.get("hbm_rate", self.rate)
            self.profile = request.get("sram_profile", self.profile)
            self.version += 1
            return {"hbm_rate": self.rate}
        return request["op"]

    def execute_pair(self, first, second):
        self.calls.append((first[0], second[0]))
        if first[1]["sample"] == 99:
            raise ValueError("recoverable context fault")
        return {seq: {"result": request["model"]} for seq, request in (first, second)}


class ServeTest(unittest.IsolatedAsyncioTestCase):
    async def test_test_runs_after_earlier_input_and_before_later_requests(self):
        board = FakeBoard()
        service = Service(board)
        infer = {"op": "infer", "model": "pointnet", "sample": 0}
        first = asyncio.create_task(service.dispatch(infer))
        earlier = asyncio.create_task(service.dispatch(infer))
        await asyncio.sleep(0)
        test = await service.dispatch({"op": "test"})
        later = asyncio.create_task(service.dispatch(infer))
        await asyncio.sleep(0)
        status = await service.dispatch({"op": "status"})
        self.assertEqual(status["queued"], 4)
        stop = asyncio.create_task(service.dispatch({"op": "stop"}))
        result = service.dispatch({"op": "wait", "id": test["test_id"]})
        async def execute_inline(function, *args):
            return function(*args)

        with patch("online.host.serve.asyncio.to_thread", execute_inline):
            _, a, b, c, report, _ = await asyncio.wait_for(
                asyncio.gather(service.run(), first, earlier, later, result, stop), 5)
        self.assertEqual((report["id"], report["result"]), (3, "test"))
        self.assertEqual([a["id"], b["id"], c["id"]], [1, 2, 4])
        self.assertEqual(board.calls, [(1, "infer"), (2, "infer"), (3, "test"),
                                       (4, "infer"), (5, "stop")])

    async def test_config_is_queued_and_invalid_rate_leaves_it_unchanged(self):
        board = FakeBoard()
        service = Service(board)
        with self.assertRaisesRegex(ValueError, "rate"):
            await service.dispatch({"op": "set", "hbm_rate": 64001})
        with self.assertRaisesRegex(ValueError, "profile"):
            await service.dispatch({"op": "set", "sram_profile": "unknown"})
        first = asyncio.create_task(service.dispatch({"op": "infer", "model": "pointnet", "sample": 0}))
        change = asyncio.create_task(service.dispatch({"op": "set", "hbm_rate": 2560, "sram_profile": "shared-512k"}))
        await asyncio.sleep(0)
        status = await service.dispatch({"op": "status"})
        self.assertEqual(status["hbm_rate"], 0)
        self.assertEqual(status["pending_config"], [{"id": 2, "hbm_rate": 2560, "sram_profile": "shared-512k"}])
        stop = asyncio.create_task(service.dispatch({"op": "stop"}))

        async def execute_inline(function, *args):
            return function(*args)

        with patch("online.host.serve.asyncio.to_thread", execute_inline):
            await asyncio.wait_for(asyncio.gather(service.run(), first, change, stop), 5)
        status = await service.dispatch({"op": "status"})
        self.assertEqual(board.calls, [(1, "infer"), (2, "set"), (3, "stop")])
        self.assertEqual((status["hbm_rate"], status["config_version"]), (2560, 1))
        self.assertEqual(status["sram_profile"], "shared-512k")
        self.assertEqual(status["pending_config"], [])

    async def test_dual_preserves_policy_and_test_boundary(self):
        board = FakeBoard()
        service = Service(board)

        async def submit(request):
            task = asyncio.create_task(service.dispatch(request))
            await asyncio.sleep(0)
            return task

        async def infer(model, sample=0):
            return await submit({"op": "infer", "model": model, "sample": sample})

        change = await submit({"op": "set", "vision_execution": "dual", "policy": "sjf"})
        mobile = await infer("mobilenet_v2")
        point = await infer("pointnet", sample=99)
        test = await service.dispatch({"op": "test"})
        single = await infer("pointnet")
        point2 = await infer("pointnet")
        mobile2 = await infer("mobilenet_v2")
        stop = await submit({"op": "stop"})

        async def execute_inline(function, *args):
            return function(*args)

        with patch("online.host.serve.asyncio.to_thread", execute_inline):
            await asyncio.wait_for(service.run(), 5)
        self.assertEqual((await change)["result"]["vision_execution"], "dual")
        self.assertEqual((await mobile)["error"], (await point)["error"])
        self.assertEqual((await single)["result"], "infer")
        self.assertEqual(((await point2)["result"], (await mobile2)["result"]), ("pointnet", "mobilenet_v2"))
        self.assertEqual(board.calls, [(1, "set"), (3, 2), (4, "test"), (5, "infer"), (6, 7), (8, "stop")])
        self.assertEqual(test["test_id"], 4)
        await stop
