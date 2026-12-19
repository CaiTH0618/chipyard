"""Check the service-specific profile packing and protocol."""
import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from online.host.serve import Board
from online.host.runner import DEFAULT_PAIR, SERVE_MODELS, plan_pair
from cnpu_fixtures import quad
from offline.backend.contract import SHAPED_PROGRAM_TAG, SHAPES
from online.host.serve_profiles import SERVICE_CAPACITY, merge_profiles, write_runtime
from online.host.wire import ONLINE_COMMAND, SERVE_INHERIT, SERVE_REBALANCE, SERVE_SET


class ServeProfiles(unittest.TestCase):
    def test_reject_incompatible_interface(self):
        model = {"name": "pointnet", "serve_input": {"rows": 1}, "output_cols": 40}
        row = {"models": [model], "serve_assets": {"defines": {}, "input_sizes": [64]}}
        incompatible = copy.deepcopy(row)
        incompatible["models"][0]["serve_input"]["rows"] = 2
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "interface"):
            merge_profiles(Path(directory), 0, [row, incompatible], [])

    def test_shaped_service_sizes_hbm_buffers_from_assets(self):
        target = replace(quad(), config="QuadShapedCNPUConfig", mxu_shape=SHAPES[0],
                         program_tag=SHAPED_PROGRAM_TAG)
        model = {"name": "pointnet", "serve_input": {"rows": 1}, "output_cols": 40}
        image_bytes = 7 << 20
        work, request = 116 << 20, 64 << 20
        limits = SERVICE_CAPACITY | {"MAX_IMAGE_BYTES": image_bytes, "WORK_BYTES": work,
                                     "REQUEST_WORK_BYTES": request}
        row = {"models": [model], "serve_assets": {"defines": limits, "input_sizes": [64]}}
        with TemporaryDirectory() as folder, patch("online.host.serve_profiles.pack_cases", return_value={}):
            directory = Path(folder)
            merge_profiles(directory, target.contract_tag, [row] * 4, [], target=target)
            write_runtime(directory, target, shape_policy="fixed")
            with self.assertRaisesRegex(ValueError, "different MXU shape policies"):
                write_runtime(directory, target, shape_policy="adaptive")
            definitions = (directory / "assets.h").read_text()
            for name, size in (("MAX_IMAGE_BYTES", image_bytes), ("WORK_BYTES", work),
                               ("REQUEST_WORK_BYTES", request)):
                self.assertIn(f"#define {name} {size}u", definitions)

    def test_set_profile_and_bandwidth_in_one_descriptor(self):
        board = Board.__new__(Board)
        board.profiles = ["default", "shared-512k"]
        board.dma = Mock()
        request = SimpleNamespace(id=7, terminal=0, request={"op": "set", "hbm_rate": 2560, "sram_profile": "shared-512k"})
        board.header(0x10000, request)
        writes = board.dma.write.call_args_list
        values = ONLINE_COMMAND.unpack(writes[1].args[1] + writes[0].args[1])
        self.assertEqual(values[:7], (7, 0, SERVE_SET, 0, 0, 1, 2560))

    def test_registered_models_do_not_expand_the_fixed_test_pair(self):
        plan = {"models": [{"name": model} for model in SERVE_MODELS], "experiment": {"pair": DEFAULT_PAIR}}
        self.assertIn("resnet50", SERVE_MODELS)
        self.assertIn("vit_b_16", SERVE_MODELS)
        self.assertEqual(plan_pair(plan), DEFAULT_PAIR)

    def test_rebalance_only_publishes_lease_fields(self):
        board = Board.__new__(Board)
        board.dma = Mock()
        item = SimpleNamespace(id=8, terminal=0, request={"op": "rebalance", "core_masks": [1, 14], "shared_split_kib": 256})
        board.header(0x10000, item)
        body, identifier = board.dma.write.call_args_list
        values = ONLINE_COMMAND.unpack(identifier.args[1] + body.args[1])
        self.assertEqual(values, (8, 0, SERVE_REBALANCE, 0, 0, *([SERVE_INHERIT] * 4), 0xe1, 262144, 1, 0))
