"""Aggregate the three repeated static-partition experiments."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess

from offline.analyze import COLUMNS
from offline.backend.resources import MIB
from .runner import NAMES, RATIOS, app_marker, solo_key


PREFIX = {"pointnet": "pn", "mobilenet_v2": "mb"}
PAIR_METRICS = ("pn_iter_cycles", "mb_iter_cycles", "pn_hbm_speedup", "mb_hbm_speedup",
                "overall_hbm_speedup", "total_throughput_per_mcycle", "weighted_speedup",
                "device_pct", "bind_pct", "lease_pct", "submit_pct", "ack_pct")
SOLO_METRICS = ("iter_cycles", "total_throughput_per_mcycle", "device_pct", "bind_pct", "lease_pct",
                "submit_pct", "ack_pct")


def distribution(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    flattened = []
    for row in rows:
        flat = {}
        for key, value in row.items():
            if isinstance(value, dict):
                for statistic, number in value.items():
                    flat[f"{key}_{statistic}"] = number
            else:
                flat[key] = value
        flattened.append(flat)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)


def load_run(directory):
    directory = directory.resolve()
    record = json.loads((directory / "run.json").read_text())
    plan = json.loads((directory / "plan.json").read_text())
    experiment = plan.get("experiment", {})
    ratio, repeat = experiment.get("core_ratio"), experiment.get("repeat")
    if experiment.get("name") != "static_partition" or ratio not in RATIOS or repeat not in range(3):
        raise ValueError(f"{directory}: not a single-ratio static-partition run")
    if record.get("cfos_exit") or record.get("error") or record.get("report_only_accuracy"):
        raise ValueError(f"{directory}: run did not pass full accuracy and execution checks")
    pairs, solos = {}, {}
    for case in record["cases"]:
        resources = case["resources"][0]
        if case["phases"] or case["switch_costs"] is not None:
            raise ValueError(f"{directory}: resource switching is not part of the static experiment")
        if len(resources) == 2:
            quota = tuple(resources[name]["lease_bytes"] for name in NAMES)
            pairs[quota] = case
        else:
            name, resource = next(iter(resources.items()))
            solos[solo_key(name, resource)] = case
    if len(pairs) != 6 or len(solos) != 10 or (0, 0) not in pairs:
        raise ValueError(f"{directory}: expected six pair and ten deduplicated solo scenarios")
    fingerprint = (plan["target_tag"], plan["resources_sha256"], plan["input_sha256"],
                   tuple((model["name"], model["sample"], model["bundle_sha256"], model["reference_hex"])
                         for model in plan["models"]))
    return {"directory": directory, "record": record, "plan": plan, "ratio": ratio, "repeat": repeat,
            "fingerprint": fingerprint, "pairs": pairs, "solos": solos}


def pair_row(run, quota, case):
    baseline = run["pairs"][(0, 0)]
    row = {"core_ratio": run["ratio"], "repeat": run["repeat"],
           "pn_lease_mib": quota[0] / MIB, "mb_lease_mib": quota[1] / MIB}
    speedups = []
    for name in NAMES:
        prefix = PREFIX[name]
        flow = case["streams"][name]
        cycles = flow["avg_iter_cycles"]
        baseline_cycles = baseline["streams"][name]["avg_iter_cycles"]
        speedup = baseline_cycles / cycles
        speedups.append(speedup)
        row[f"{prefix}_iter_cycles"] = cycles
        row[f"{prefix}_completed_iters"] = flow["completed_iters"]
        row[f"{prefix}_hbm_iter_cycles"] = baseline_cycles
        row[f"{prefix}_hbm_speedup"] = speedup
        row[f"{prefix}_solo_iter_cycles"] = flow["solo_iter_cycles"]
        row[f"{prefix}_relative_throughput"] = flow["relative_throughput"]
    row["overall_hbm_speedup"] = sum(speedups) / 2
    row["total_throughput_per_mcycle"] = 1_000_000 * sum(
        flow["completed_iters"] for flow in case["streams"].values()) / case["window_cycles"]
    row["weighted_speedup"] = case["weighted_speedup"]
    for key in ("device", "bind", "lease", "submit", "ack"):
        row[f"{key}_pct"] = case[f"{key}_pct"]
    return row


def solo_row(run, key, case):
    name = key[0]
    resource = case["resources"][0][name]
    flow = case["streams"][name]
    return {"core_ratio": run["ratio"], "repeat": run["repeat"], "model": name,
            "mask": resource["mask"], "lease_mib": resource["lease_mib"],
            "lease_offset": resource["lease_offset"], "event_base": resource["event_base"],
            "iter_cycles": flow["avg_iter_cycles"],
            "total_throughput_per_mcycle": 1_000_000 * flow["completed_iters"] / case["window_cycles"],
            **{f"{kind}_pct": case[f"{kind}_pct"] for kind in ("device", "bind", "lease", "submit", "ack")}}


def aggregate(rows, keys, metrics):
    groups = {}
    for row in rows:
        identity = tuple(row[key] for key in keys)
        groups.setdefault(identity, []).append(row)
    result = []
    for identity, group in groups.items():
        if len(group) != 3:
            raise ValueError(f"configuration {identity} has {len(group)} repeats instead of three")
        row = dict(zip(keys, identity))
        row.update({key: distribution([entry[key] for entry in group]) for key in metrics})
        result.append(row)
    return sorted(result, key=lambda row: tuple(row[key] for key in keys))


def comparison(best, other, raw_best, raw_other):
    if best is other:
        return {"status": "same_configuration"}
    differences = [a["overall_hbm_speedup"] - b["overall_hbm_speedup"]
                   for a, b in zip(raw_best, raw_other, strict=True)]
    separated = (best["overall_hbm_speedup"]["min"] > other["overall_hbm_speedup"]["max"]
                 or best["overall_hbm_speedup"]["max"] < other["overall_hbm_speedup"]["min"])
    consistent = all(value > 0 for value in differences) or all(value < 0 for value in differences)
    stable = separated and consistent
    return {"status": "stable_difference" if stable else "no_stable_advantage",
            "difference_median": median(differences), "paired_differences": differences}


def create_manifest(root):
    root = root.resolve()
    source_root = Path(__file__).resolve().parents[4]
    batches = []
    unique_pairs, unique_solos, identities = set(), set(), set()
    for ratio in RATIOS:
        tag = ratio.replace(":", "_")
        for repeat in range(3):
            directory = root / tag / f"repeat_{repeat}"
            assets = directory / "online"
            plan_bytes = (assets / "plan.json").read_bytes()
            plan = json.loads(plan_bytes)
            app = assets / "app.elf"
            if plan["experiment"] != {"name": "static_partition", "core_ratio": ratio, "repeat": repeat}:
                raise ValueError(f"{directory}: incorrect experiment identity")
            if app_marker(plan_bytes).encode() not in app.read_bytes():
                raise ValueError(f"{directory}: ELF does not match its plan")
            scenarios = plan["scenarios"]
            pairs = [case for case in scenarios if len(case["phases"][0]) == 2]
            solos = [case for case in scenarios if len(case["phases"][0]) == 1]
            if (len(scenarios), len(pairs), len(solos)) != (16, 6, 10):
                raise ValueError(f"{directory}: expected 16 scenarios")
            if any(case["warmup_iters"] != 1 or case["min_iters"] != 10 or case["switch_after"] != 0
                   or len(case["phases"]) != 1 for case in scenarios):
                raise ValueError(f"{directory}: not a static warmup-1/minimum-10 experiment")
            if any(len(model["traffic"]) != 5 for model in plan["models"]):
                raise ValueError(f"{directory}: incomplete image traffic")
            solo_keys = set()
            for case in solos:
                name, resource = next(iter(case["phases"][0].items()))
                key = (name, resource["mask"], resource["lease_bytes"], resource["lease_offset"],
                       resource["event_base"])
                solo_keys.add(key)
                if repeat == 0:
                    unique_solos.add((ratio, *key))
            for case in pairs:
                resources = case["phases"][0]
                quota = tuple(resources[name]["lease_bytes"] for name in NAMES)
                if repeat == 0:
                    unique_pairs.add((ratio, quota))
                for name in NAMES:
                    resource = resources[name]
                    key = (name, resource["mask"], resource["lease_bytes"], resource["lease_offset"],
                           resource["event_base"])
                    if key not in solo_keys:
                        raise ValueError(f"{directory}: missing matched solo for {key}")
            identities.add((plan["target_tag"], plan["resources_sha256"], plan["input_sha256"],
                            tuple(model["bundle_sha256"] for model in plan["models"])))
            batches.append({"core_ratio": ratio, "repeat": repeat, "directory": str(directory.relative_to(root)),
                            "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                            "elf_sha256": hashlib.sha256(app.read_bytes()).hexdigest(), "elf_bytes": app.stat().st_size,
                            "scenario_count": len(scenarios),
                            "pair_order": [case["name"] for case in pairs]})
    if len(identities) != 1 or len(unique_pairs) != 18 or len(unique_solos) != 30:
        raise ValueError("inconsistent or incomplete static-partition build")
    first = json.loads((root / "1_3/repeat_0/online/plan.json").read_text())
    record = {
        "experiment": "static_partition", "target_tag": first["target_tag"],
        "resources": first["resources"], "resources_sha256": first["resources_sha256"],
        "input_sha256": first["input_sha256"],
        "models": [{"name": model["name"], "sample": model["sample"], "bundle_sha256": model["bundle_sha256"]}
                   for model in first["models"]],
        "source": {
            "chipyard": subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip(),
            "cnpu": subprocess.check_output(["git", "-C", str(source_root / "generators/cnpu"),
                                              "rev-parse", "HEAD"], text=True).strip(),
        },
        "unique_pair_configurations": len(unique_pairs), "unique_solo_configurations": len(unique_solos),
        "batches": batches,
    }
    (root / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Static-partition manifest written to {root / 'manifest.json'}")


def summarize(directories, output):
    runs = [load_run(directory) for directory in directories]
    grouped = {}
    for run in runs:
        identity = run["ratio"], run["repeat"]
        if identity in grouped:
            raise ValueError(f"duplicate static-partition run for {identity}")
        grouped[identity] = run
    expected = {(ratio, repeat) for ratio in RATIOS for repeat in range(3)}
    if set(grouped) != expected:
        raise ValueError("summarize requires all three core ratios and repeats 0, 1 and 2")
    if len({run["fingerprint"] for run in runs}) != 1:
        raise ValueError("runs use different targets, inputs, models or SRAM limits")

    raw_pairs, raw_solos = [], []
    for ratio in RATIOS:
        for repeat in range(3):
            run = grouped[ratio, repeat]
            raw_pairs.extend(pair_row(run, quota, case) for quota, case in run["pairs"].items())
            raw_solos.extend(solo_row(run, key, case) for key, case in run["solos"].items())
    raw_pairs.sort(key=lambda row: (row["core_ratio"], row["repeat"], row["pn_lease_mib"], row["mb_lease_mib"]))
    raw_solos.sort(key=lambda row: (row["core_ratio"], row["repeat"], row["model"], row["lease_mib"],
                                    row["lease_offset"]))
    pair_results = aggregate(raw_pairs, ("core_ratio", "pn_lease_mib", "mb_lease_mib"), PAIR_METRICS)
    solo_results = aggregate(raw_solos, ("core_ratio", "model", "mask", "lease_mib", "lease_offset", "event_base"),
                             SOLO_METRICS)
    if len(pair_results) != 18 or len(solo_results) != 30:
        raise ValueError("unexpected aggregate matrix size")

    conclusions = {}
    proportional = {"1:3": (0.25, 0.75), "2:2": (0.5, 0.5), "3:1": (0.75, 0.25)}
    for ratio in RATIOS:
        candidates = [row for row in pair_results if row["core_ratio"] == ratio]
        best = max(candidates, key=lambda row: row["overall_hbm_speedup"]["median"])
        identity = (best["pn_lease_mib"], best["mb_lease_mib"])
        raw_best = [row for row in raw_pairs if row["core_ratio"] == ratio
                    and (row["pn_lease_mib"], row["mb_lease_mib"]) == identity]

        def find(quota):
            return next(row for row in candidates if (row["pn_lease_mib"], row["mb_lease_mib"]) == quota)

        def raw_for(quota):
            return [row for row in raw_pairs if row["core_ratio"] == ratio
                    and (row["pn_lease_mib"], row["mb_lease_mib"]) == quota]

        baseline = find((0, 0))
        same = find(proportional[ratio])
        equal = find((0.5, 0.5))
        conclusions[ratio] = {
            "best_quota_mib": {"pointnet": identity[0], "mobilenet_v2": identity[1]},
            "overall_hbm_speedup": best["overall_hbm_speedup"],
            "hbm_improvement_pct_median": 100 * (best["overall_hbm_speedup"]["median"] - 1),
            "total_throughput_per_mcycle": best["total_throughput_per_mcycle"],
            "weighted_speedup": best["weighted_speedup"],
            "versus_hbm": comparison(best, baseline, raw_best, raw_for((0, 0))),
            "versus_core_proportional": comparison(best, same, raw_best, raw_for(proportional[ratio])),
            "versus_equal_sram": comparison(best, equal, raw_best, raw_for((0.5, 0.5))),
        }

    traffic = {}
    for run in runs:
        for model in run["plan"]["models"]:
            for entry in model["traffic"]:
                key = model["name"], entry["core_count"], entry["lease_bytes"]
                if key in traffic and traffic[key] != entry:
                    raise ValueError(f"inconsistent image traffic for {key}")
                traffic[key] = entry
    traffic_rows = [{"model": key[0], **entry} for key, entry in sorted(
        traffic.items(), key=lambda item: (NAMES.index(item[0][0]), item[0][1], item[0][2]))]

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "pair_results.csv", pair_results)
    write_csv(output / "solo_results.csv", solo_results)
    write_csv(output / "traffic.csv", traffic_rows)
    (output / "raw_results.json").write_text(json.dumps({"pairs": raw_pairs, "solos": raw_solos}, indent=2) + "\n")
    summary = {"conclusions": conclusions, "pair_results": pair_results,
               "runs": [{"core_ratio": run["ratio"], "repeat": run["repeat"],
                         "directory": str(run["directory"]), "elf_sha256": run["record"]["elf_sha256"],
                         "board_session": run["record"]["board_session"]} for run in runs],
               "traffic_columns": COLUMNS}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Static-partition summary written to {output}")
