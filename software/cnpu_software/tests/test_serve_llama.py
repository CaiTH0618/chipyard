import struct
import unittest
from online.host.serve import Board
from online.host.wire import SERVE_INHERIT


class LlamaServiceTest(unittest.TestCase):
    def test_one_turn_result_carries_board_generated_tokens_and_kv_positions(self):
        board = Board.__new__(Board)
        board.plan = {"llama": {"timing": True}}
        from types import SimpleNamespace
        import time
        item = SimpleNamespace(id=7, request={"op": "chat", "session": 1}, received=time.monotonic())
        reply = board.decode(item, 0, struct.pack("<4I4Q", 7, 11, 20, 30, 100, 4, 6, 80), SERVE_INHERIT, 4, 0, 0)
        self.assertEqual(reply["result"], {"session": 1, "prefix_before": 7, "prefix_after": 11, "tokens": [20, 30]})
        self.assertEqual(reply["rocket_cycles"], {"total": 100, "relocation": 4, "preparation": 6,
                                                 "cnpu_dispatch_and_wait": 80})
        board.plan = {"llama": {}}
        legacy = board.decode(item, 0, struct.pack("<4I", 7, 11, 20, 30), SERVE_INHERIT, 4, 0, 0)
        self.assertEqual(legacy["result"], reply["result"])
        self.assertNotIn("rocket_cycles", legacy)
        board.plan = {"llama": {"timing": "subgraph"}}
        subgraph = board.decode(item, 0, struct.pack("<4I5Q", 7, 11, 20, 30, 100, 4, 6, 80, 12),
                                SERVE_INHERIT, 4, 0, 0)
        self.assertEqual(subgraph["result"], reply["result"])
        self.assertEqual(subgraph["rocket_cycles"]["longest_subgraph"], 12)
