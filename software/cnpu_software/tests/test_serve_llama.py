from types import SimpleNamespace
import struct
import unittest

import numpy as np

from online.host.serve import Board, pick_request
from online.host.wire import SERVE_LLAMA


class LlamaServiceTest(unittest.TestCase):
    def test_sessions_use_independent_prefixes(self):
        board = Board.__new__(Board)
        board.prefix = [0, 0]
        board.llama = {"context": 64}
        board.text = SimpleNamespace(embedding=np.zeros((10, 2048), dtype="<f2"),
                                     tokenizer=SimpleNamespace(bos_token_id=1, decode=lambda ids, **_: str(ids)),
                                     eos=9)
        windows = []

        def exchange(op, seq, session, body, *, size):
            self.assertEqual(op, SERVE_LLAMA)
            prefix, rows, score = struct.unpack_from("<3I", body)
            windows.append((session, prefix))
            return struct.pack("<2I", prefix + rows, 2 if score else 0xffffffff)

        board.exchange = exchange
        for session in (0, 1, 0):
            board.chat(1, {"session": session, "tokens": [3], "max_tokens": 1})
        self.assertEqual(windows, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (0, 4)])
        self.assertEqual(board.prefix, [5, 3])

    def test_sjf_respects_barriers_and_session_order(self):
        slow = {"op": "chat", "tokens": [1, 2, 3], "max_tokens": 10, "session": 0}
        visual = {"op": "infer", "model": "pointnet"}
        test = {"op": "test"}
        def queue(*items):
            return [(i, item, None) for i, item in enumerate(items)]
        self.assertEqual(pick_request(queue(slow, visual, test), "fifo"), 0)
        self.assertEqual(pick_request(queue(slow, visual, test), "sjf"), 1)
        self.assertEqual(pick_request(queue(slow, test, visual), "sjf"), 0)
        self.assertEqual(pick_request(queue(slow, dict(slow, max_tokens=1)), "sjf"), 0)
