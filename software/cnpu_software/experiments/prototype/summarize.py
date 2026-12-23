"""Summarize one joint pilot directory."""
import csv
from pathlib import Path
from statistics import mean
import sys

root = Path(sys.argv[1])
with (root / "summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["shape", "profile", "scheduler", "mean_s", "vit_s", "pointnet_s", "top1_matches", "shared_bytes"])
    for path in sorted(root.glob("*/*/requests.csv")):
        with path.open() as source:
            rows = list(csv.DictReader(source))
        for policy in ("fifo", "sjf"):
            group = [r for r in rows if r["policy"] == policy]
            times = [mean(float(r["latency_s"]) for r in group if not model or model == r["model"])
                     for model in ("", "vit_b_16", "pointnet")]
            writer.writerow([*path.relative_to(root).parts[:2], policy, *times,
                             sum(r["top1"] == r["reference_top1"] for r in group),
                             ",".join(sorted({r["shared_bytes"] for r in group}))])
