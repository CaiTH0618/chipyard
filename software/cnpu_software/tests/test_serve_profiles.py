"""Check the service-specific profile packing and protocol."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from online.host.serve import Board
from online.host.serve_profiles import merge_profiles
from online.host.wire import SERVE_BW_STATE, SERVE_PROFILE


class ServeProfiles(unittest.TestCase):
    def test_reject_incompatible_interface(self):
        model = {"name": "pointnet", "serve_input": {"rows": 1}, "output_cols": 40}
        row = {"models": [model], "serve_assets": {"defines": {}, "input_sizes": [64]}}
        incompatible = copy.deepcopy(row)
        incompatible["models"][0]["serve_input"]["rows"] = 2
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "interface"):
            merge_profiles(Path(directory), 0, [row, incompatible], [])

    def test_set_profile_and_bandwidth_in_one_exchange(self):
        board = Board.__new__(Board)
        board.rate, board.version, board.profile = 0, 0, "default"
        board.names = ["default", "shared-512k"]
        board.profiles = {name: {} for name in board.names}

        def exchange(op, seq, rate, body, *, size):
            self.assertEqual((seq, rate, body), (7, 2560, SERVE_PROFILE.pack(1)))
            self.assertEqual(size, SERVE_BW_STATE.size)
            return SERVE_BW_STATE.pack(2560, 1, 1)

        board.exchange = exchange
        actual = board.execute(7, {"op": "set", "hbm_rate": 2560, "sram_profile": "shared-512k"})
        self.assertEqual(actual, {"hbm_rate": 2560, "config_version": 1, "sram_profile": "shared-512k"})
