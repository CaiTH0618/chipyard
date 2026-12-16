import unittest

from offline.backend.resources import Limits
from online.host.serve_tests import vision_plan
from online.host.wire import TEST_PLAN, WIRE


class ResidentExperimentPlan(unittest.TestCase):
    def test_matrix_carries_both_samples_and_non_default_model_ids(self):
        limits = Limits()
        names = ("pointnet", "mobilenet_v2", "resnet50", "vit_b_16")
        variants = {name: {f"{cores}:{quota}": [cores, 8]
                           for cores in range(1, 5) for quota in limits.shared_spm_lease_sizes_bytes}
                    for name in names}
        profile = {"resources": limits.record(), "resources_sha256": limits.digest(),
                   "models": [{"name": name, "output_cols": 1000} for name in names],
                   "serve_assets": {"variants": variants}}
        payload, meta = vision_plan({"models": ["vit_b_16", "resnet50"], "matrix": True},
                                    profile, {"resnet50": b"abc", "vit_b_16": b"def"},
                                    {"resnet50": b"ref", "vit_b_16": b"other"})
        count, a, b, first, second = TEST_PLAN.unpack_from(payload)
        self.assertEqual((count, a, b), (144, 2, 3))
        self.assertEqual((first % 64, second % 64), (0, 0))
        self.assertEqual((payload[first:first + 3], payload[second:second + 3]), (b"abc", b"def"))
        self.assertGreaterEqual(first, TEST_PLAN.size + count * WIRE["scenario"].size)
        self.assertEqual(len(meta["scenarios"]), count)
        self.assertEqual(sum(len(scene["outputs"]) == 2 for scene in meta["scenarios"]), 54)
        self.assertEqual(meta["output_bytes"], max(
            offset for scene in meta["scenarios"] for offset in scene["outputs"].values()) + 2000)
