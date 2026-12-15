import struct
import unittest
from online.host.serve import Board
from online.host.wire import SERVE_INHERIT


class LlamaServiceTest(unittest.TestCase):
    def test_one_turn_result_carries_board_generated_tokens_and_kv_positions(self):
        board = Board.__new__(Board)
        from types import SimpleNamespace
        import time
        item = SimpleNamespace(id=7, request={"op": "chat", "session": 1}, received=time.monotonic())
        reply = board.decode(item, 0, struct.pack("<4I", 7, 11, 20, 30), SERVE_INHERIT, 4, 0, 0)
        self.assertEqual(reply["result"], {"session": 1, "prefix_before": 7, "prefix_after": 11, "tokens": [20, 30]})
