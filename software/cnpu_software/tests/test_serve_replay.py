import asyncio
from pathlib import Path
import unittest
from unittest.mock import patch

from online.host.serve_replay import compare_latency, replay


class ServeReplay(unittest.IsolatedAsyncioTestCase):
    async def test_second_arrival_does_not_wait_for_first_reply(self):
        second_arrived = asyncio.Event()
        arrivals = []

        async def request(path, command, *, prepared=None, timestamps=None):
            if command["op"] == "status":
                return {"active": [], "queued": 0, "pending_config": [], "test_id": None,
                        "client_info": {}, "run_id": 7, "error": None}
            if command["op"] == "set":
                return {"result": command}
            arrivals.append((command["sample"], prepared))
            timestamps["sent"] = asyncio.get_running_loop().time()
            if command["sample"] == 0:
                await asyncio.wait_for(second_arrived.wait(), 1)
            else:
                second_arrived.set()
            return {"result": command["sample"]}

        trace = [{"at_ms": sample, "op": "infer", "model": "pointnet", "sample": sample}
                 for sample in range(2)]
        with patch("online.host.serve_replay.call", side_effect=request), \
                patch("online.host.serve_replay.encode_input", return_value=(b"input", None)):
            result = await replay(Path("serve.sock"), trace, "sjf", "coarse", "dual", "2:2")
        self.assertEqual(arrivals, [(0, (b"input", None)), (1, (b"input", None))])
        self.assertEqual(result["models"]["pointnet"]["completed"], 2)
        compare_latency(result, result)
        self.assertEqual([row["latency_ratio_vs_baseline"] for row in result["events"]], [1, 1])
