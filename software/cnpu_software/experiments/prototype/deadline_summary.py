"""Aggregate measured responses, retaining the original deadlines as a sensitivity check."""
from collections import defaultdict
from statistics import mean, median
import json

from .coverage_summary import BASE, read, write
from .deadline_replay import TRACE, LIMITS
from .multistream import DEADLINES


def main():
    groups = defaultdict(list)
    runs = []
    models = defaultdict(list)
    for path in sorted(BASE.glob("deadline-replay/*/*/*/requests.csv")):
        folder, shape, stamp = path.parents[:3]
        cfg = json.loads((folder / "config.json").read_text())
        rows = read(path)
        assert len(rows) == len(TRACE) and cfg["hbm_rate"] == 1280
        name = (shape.name, cfg["sram_profile"], cfg["policy"])
        delays = []
        finishes = []
        overlap = 0
        for r, event in zip(rows, TRACE):
            m, t, d = r["model"], float(r["arrival_s"]), float(r["latency_s"])
            assert (m,t) == (event["model"], event["at_ms"]/1000)
            assert r["top1"] == r["expected"] and int(r["met"]) == (d <= LIMITS[m])
            overlap += any(f > t for f in finishes)
            finishes.append(float(r["finish_s"]))
            delays.append(d)
            models[name,m].append(d)
        values = [mean(delays), sum(int(r["met"]) for r in rows),
                  sum(d <= DEADLINES[r["model"]] for d,r in zip(delays,rows)),
                  max(finishes), overlap, max(float(r["lag_s"]) for r in rows)]
        runs.append([stamp.name, *name, *values])
        groups[name].append(values)
    header = "shape profile policy mean_s met previous_limits_met elapsed_s overlapping_arrivals max_send_lag_s"
    write("deadline_runs", "timestamp "+header, runs)
    write("deadline_summary", "rounds "+header,
          [[len(group), *name, *map(median,zip(*group))] for name,group in groups.items()])
    write("deadline_models", "shape profile policy model count mean_s worst_s limit_s met",
          [[*name,m,len(ds),mean(ds),max(ds),LIMITS[m],sum(d<=LIMITS[m] for d in ds)]
           for (name,m),ds in models.items()])


if __name__ == "__main__":
    main()
