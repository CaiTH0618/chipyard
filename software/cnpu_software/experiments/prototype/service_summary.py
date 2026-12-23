"""Combine identical joint traces, retaining per-run and median metrics."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent / "results/pilot/service-mix"


def metrics(rows):
    long = [r for r in rows if r["model"] == "mobilenet_v2"]
    short = [r for r in rows if r["model"] == "pointnet"]
    duration = max(float(r["finish_s"]) for r in rows)
    pending = sum(any(float(l["arrival_s"]) <= float(r["arrival_s"]) < float(l["finish_s"])
                      for l in long) for r in short)
    def average(group):
        return mean(float(r["latency_s"]) for r in group)
    return [average(rows), average(short), average(long), duration, len(rows) / duration,
            sum(int(r["met"]) for r in rows), sum(int(r["met"]) for r in short),
            sum(int(r["met"]) for r in long), pending, sum(int(r["paused"]) > 0 for r in rows),
            sum(int(r["paused"]) for r in rows) / 50e6, max(float(r["lag_s"]) for r in rows),
            sum(r["top1"] == r["expected"] for r in rows)]


def main():
    groups = defaultdict(list)
    columns = "shape,profile,mode,policy,mean_s,pointnet_s,mobilenet_s,duration_s,requests_per_s,met,pointnet_met,mobilenet_met,pointnet_arrived_during_long,paused_requests,paused_s,max_send_lag_s,top1_matches".split(",")
    with (ROOT / "runs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp"] + columns)
        for path in sorted(ROOT.glob("*/*/*/requests.csv")):
            folder = path.parent
            if not (folder.parent / "deadlines.json").exists():
                continue
            config = json.loads((folder / "config.json").read_text())
            if config["hbm_rate"] != 1280:
                continue
            key = (folder.parent.name, config["sram_profile"], config["vision_execution"], config["policy"])
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 24:
                raise ValueError(path)
            data = metrics(rows)
            writer.writerow([folder.parents[1].name, *key, *data])
            groups[key].append(data)
    with (ROOT / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repeats"] + columns)
        for key, runs in sorted(groups.items()):
            writer.writerow([len(runs), *key, *[round(median(v), 6) for v in zip(*runs)]])


if __name__ == "__main__":
    main()
