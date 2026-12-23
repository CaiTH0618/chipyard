"""Summarize fixed PointNet + MobileNetV2 continuous runs at 50 MHz."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent / "results/pilot/continuous-storage"
HZ = 50_000_000


def main():
    groups = defaultdict(list)
    for file in sorted(ROOT.glob("*/*/report.json")):
        report = json.loads(file.read_text())
        header, (pair,) = report["result"]
        streams = [pair["streams"][name] for name in ("pointnet", "mobilenet_v2")]
        if header["error"] or any(s["hash_mismatches"] for s in streams):
            raise ValueError(f"Failed measurement in {file}")
        window = pair["window_cycles"]
        span = min(s["last_done_cycle"] for s in streams) - max(s["first_done_cycle"] for s in streams)
        hbm = header["hbm"]
        groups[hbm["rate"], file.parent.name].append([
            window / HZ, sum(s["completed_iters"] for s in streams) * HZ / window,
            *(HZ / s["avg_iter_cycles"] for s in streams),
            span / window * 100, hbm["read_bytes"] + hbm["write_bytes"], report["elapsed_seconds"]])
    with (ROOT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("rate,allocation,runs,window_s,combined_per_s,pointnet_per_s,mobilenet_v2_per_s,common_completion_span_pct,full_hbm_bytes,host_s,combined_gain_pct,pointnet_gain_pct,mobilenet_v2_gain_pct".split(","))
        for (rate, name), runs in sorted(groups.items()):
            base = list(map(median, zip(*groups[rate, "private-384k-0-0"])))
            values = list(map(median, zip(*runs)))
            gains = [(values[i] / base[i] - 1) * 100 for i in (1, 2, 3)]
            writer.writerow([rate, name, len(runs), *[round(v, 6) for v in values + gains]])


if __name__ == "__main__":
    main()
