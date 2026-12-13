import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from online.host.runner import DEFAULT_PAIR, RATIOS, default_cases, parse_samples, resolve_pair, solo_key
from online.host.static_report import summarize


class StaticPartitionMatrix(unittest.TestCase):
    def test_pair_order_and_named_samples(self):
        requested = DEFAULT_PAIR[::-1]
        self.assertEqual(resolve_pair(requested), DEFAULT_PAIR)
        self.assertEqual(parse_samples(requested, ("mobilenet_v2=16", "pointnet=42")),
                         {"pointnet": 42, "mobilenet_v2": 16})
        with self.assertRaisesRegex(ValueError, "two distinct models"):
            resolve_pair(("pointnet", "pointnet"))
        with self.assertRaisesRegex(ValueError, "one MODEL=ID"):
            parse_samples(requested, ("pointnet=0", "pointnet=42"))

    def test_full_matrix_and_single_ratio_batches(self):
        cases = default_cases()
        pairs = {name: phases for name, phases in cases.items() if len(phases[0]) == 2}
        solos = {name: phases for name, phases in cases.items() if len(phases[0]) == 1}
        self.assertEqual((len(pairs), len(solos)), (18, 30))
        expected = {(0, 0), (0, 1), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1, 0)}
        for ratio, masks in RATIOS.items():
            for repeat in range(3):
                batch = default_cases(core_ratio=ratio, repeat=repeat)
                batch_pairs = {name: phases for name, phases in batch.items() if len(phases[0]) == 2}
                batch_solos = {name: phases for name, phases in batch.items() if len(phases[0]) == 1}
                self.assertEqual((len(batch_pairs), len(batch_solos)), (6, 10))
                quotas = set()
                for phases in batch_pairs.values():
                    resources = phases[0]
                    pn_mask, pn_offset, pn_size, pn_event = resources[DEFAULT_PAIR[0]]
                    mb_mask, mb_offset, mb_size, mb_event = resources[DEFAULT_PAIR[1]]
                    self.assertEqual((pn_mask, mb_mask), masks)
                    self.assertEqual((pn_offset, pn_event, mb_event), (0, 0, 16))
                    self.assertEqual(mb_offset, pn_size if mb_size else 0)
                    quotas.add((pn_size / (1 << 20), mb_size / (1 << 20)))
                self.assertEqual(quotas, expected)
                resources = {(name, resource) for phases in batch_pairs.values()
                             for name, resource in phases[0].items()}
                matched = {(name, resource) for phases in batch_solos.values()
                           for name, resource in phases[0].items()}
                self.assertEqual(resources, matched)


class StaticPartitionSummary(unittest.TestCase):
    def test_summarizes_nine_runs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for ratio, masks in RATIOS.items():
                for repeat in range(3):
                    run_dir = root / f"{ratio.replace(':', '_')}_{repeat}"
                    run_dir.mkdir()
                    pair_cases, solo_cases = [], {}
                    quotas = ((0, 0), (0, 1), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1, 0))
                    for pn_size, mb_size in quotas:
                        resources = {
                            DEFAULT_PAIR[0]: {"mask": masks[0], "lease_offset": 0, "lease_mib": pn_size,
                                       "lease_bytes": round(pn_size * (1 << 20)), "event_base": 0},
                            DEFAULT_PAIR[1]: {"mask": masks[1], "lease_offset": round(pn_size * (1 << 20)) if mb_size else 0,
                                       "lease_mib": mb_size, "lease_bytes": round(mb_size * (1 << 20)),
                                       "event_base": 16},
                        }
                        streams = {}
                        speedups = []
                        for index, name in enumerate(DEFAULT_PAIR):
                            baseline = 100 + 100 * index
                            speedup = 1 + (pn_size if index == 0 else mb_size) / 10 + repeat / 1000
                            speedups.append(speedup)
                            streams[name] = {"avg_iter_cycles": baseline / speedup, "completed_iters": 10,
                                             "solo_iter_cycles": baseline - 20,
                                             "relative_throughput": (baseline - 20) / (baseline / speedup)}
                        case = {"resources": [resources], "phases": [], "switch_costs": None,
                                "streams": streams, "window_cycles": 1000,
                                "weighted_speedup": sum(flow["relative_throughput"] for flow in streams.values()),
                                **{f"{key}_pct": 5 for key in ("device", "bind", "lease", "submit", "ack")}}
                        if (pn_size, mb_size) == (0, 0):
                            baseline_case = case
                        pair_cases.append(((pn_size, mb_size), case))
                        for name, resource in resources.items():
                            key = solo_key(name, resource)
                            if key not in solo_cases:
                                solo_cases[key] = {
                                    "resources": [{name: resource}], "phases": [], "switch_costs": None,
                                    "streams": {name: {"avg_iter_cycles": 80 + 100 * DEFAULT_PAIR.index(name),
                                                       "completed_iters": 10}},
                                    "window_cycles": 1000,
                                    **{f"{kind}_pct": 5 for kind in ("device", "bind", "lease", "submit", "ack")}}
                    for _, case in pair_cases:
                        for name in DEFAULT_PAIR:
                            baseline_cycles = baseline_case["streams"][name]["avg_iter_cycles"]
                            case["streams"][name]["hbm_iter_cycles"] = baseline_cycles
                    cases = list(solo_cases.values()) + [case for _, case in pair_cases]
                    record = {"cfos_exit": 0, "report_only_accuracy": False, "cases": cases,
                              "elf_sha256": f"elf-{ratio}-{repeat}", "board_session": f"session-{repeat}"}
                    plan = {"target_tag": "target", "resources_sha256": "resources", "input_sha256": "input",
                            "experiment": {"name": "static_partition", "core_ratio": ratio, "repeat": repeat},
                            "models": [{"name": name, "sample": 0, "bundle_sha256": name, "reference_hex": "00",
                                        "traffic": [{"core_count": 1, "lease_bytes": 0, "hbm_read": 100}]}
                                       for name in DEFAULT_PAIR]}
                    (run_dir / "run.json").write_text(json.dumps(record))
                    (run_dir / "plan.json").write_text(json.dumps(plan))
                    runs.append(run_dir)
            output = root / "summary"
            summarize(runs, output)
            self.assertEqual(len((output / "pair_results.csv").read_text().splitlines()) - 1, 18)
            self.assertEqual(len((output / "solo_results.csv").read_text().splitlines()) - 1, 30)
            raw = json.loads((output / "raw_results.json").read_text())
            self.assertEqual((len(raw["pairs"]), len(raw["solos"])), (54, 90))
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(set(summary["conclusions"]), set(RATIOS))
            row = summary["pair_results"][0]
            self.assertEqual((row["model_a"], row["model_b"]), DEFAULT_PAIR)
            self.assertIn("model_a_iter_cycles", row)

            summarize(runs, root / "legacy", legacy_columns=True)
            legacy = json.loads((root / "legacy/summary.json").read_text())
            self.assertEqual(legacy["pair_results"][0]["pn_iter_cycles"], row["model_a_iter_cycles"])
            self.assertEqual(legacy["conclusions"], summary["conclusions"])

            record_path = runs[0] / "run.json"
            record = json.loads(record_path.read_text())
            record_path.write_text(json.dumps({**record, "mem_bw_bytes_per_kcycle": "2560"}))
            with self.assertRaisesRegex(ValueError, "bandwidth caps"):
                summarize(runs, output)


if __name__ == "__main__":
    unittest.main()
