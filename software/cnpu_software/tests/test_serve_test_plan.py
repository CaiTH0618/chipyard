import unittest
from unittest.mock import patch

from offline.backend.resources import Limits
from online.host.serve_profiles import PRIVATE_ONLY
from online.host.serve_tests import vision_plan, vision_results
from online.host.wire import SERVE_CASE_BW, TEST_PLAN, WIRE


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

    def test_private_only_matrix_and_selected_pair(self):
        names = ("resnet50", "vit_b_16")
        profile = {"resources": PRIVATE_ONLY.record(), "resources_sha256": PRIVATE_ONLY.digest(),
                   "models": [{"name": name, "output_cols": 1000} for name in names],
                   "serve_assets": {"variants": {name: {f"{n}:0": [n, 8] for n in range(1, 5)}
                                                  for name in names}}}
        samples = dict.fromkeys(names, b"test")
        request = {"models": names, "core_ratio": "2:2"}
        _, matrix = vision_plan(request | {"matrix": True}, profile, samples, samples)
        self.assertEqual(len(matrix["scenarios"]), 9)
        self.assertEqual(sum(len(case["outputs"]) == 2 for case in matrix["scenarios"]), 3)
        payload, solo_case = vision_plan(request | {"case": "pair"}, profile, samples, samples)
        self.assertEqual(TEST_PLAN.unpack_from(payload)[0], 1)
        case, = solo_case["scenarios"]
        self.assertEqual(case["name"], "pair")
        self.assertEqual([lease["lease_bytes"] for lease in case["phases"][0].values()], [0, 0])
        self.assertEqual(solo_case["case_hbm_bytes"], SERVE_CASE_BW.size)
        with self.assertRaisesRegex(ValueError, "unknown vision test case"):
            vision_plan(request | {"case": "unknown"}, profile, samples, samples)

    def test_hbm_trailer_preserves_scenario_order(self):
        cases = [{"name": "solo"}, {"name": "pair"}]
        plan = {"output_bytes": 3, "case_hbm_bytes": 2 * SERVE_CASE_BW.size}
        payload = b"abc" + SERVE_CASE_BW.pack(100, 32, 64, 1, 2) + SERVE_CASE_BW.pack(200, 96, 128, 3, 4)
        with patch("online.host.serve_tests.read_report", return_value=({}, cases)) as decode:
            _, rows = vision_results(plan, payload, 2560, True)
            decode.assert_called_once_with(plan, b"abc")
        self.assertEqual([(row["name"], row["hbm"]["read_bytes"]) for row in rows], [("solo", 32), ("pair", 96)])
        self.assertEqual(rows[1]["hbm"]["observed_bytes_per_kcycle"], 1120)
        with self.assertRaisesRegex(ValueError, "report size"):
            vision_results(plan, payload[:-1], 2560, True)
