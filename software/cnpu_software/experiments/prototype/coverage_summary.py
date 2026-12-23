"""Summarize the newest complete cases for report selection."""
import csv
from collections import defaultdict
from statistics import mean, median

from .shape import ROOT

BASE = ROOT / "results/coverage"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, header, rows):
    with (BASE / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([round(v, 6) if isinstance(v, float) else v for v in row])


def gain(a, b):
    return 100 * (1-b/a)


def shapes():
    groups = defaultdict(dict)
    for p in sorted(BASE.glob("shape/*/*/models.csv")):
        rows = read(p)
        for m in dict.fromkeys(r["model"] for r in rows):
            block = [r for r in rows if r["model"] == m and int(r["repeat"])]
            if len(block) == 3:
                assert all(r["top1"] == r["reference"] for r in block)
                groups[m][p.parent.name] = [median(float(r[k]) for r in block)
                                           for k in ("latency_ms", "cycles")]
    rows = []
    for m, cases in groups.items():
        if len(cases) == 2:
            (a, c), (b, d) = cases["fixed"], cases["adaptive"]
            rows.append([m, a, b, gain(a,b), c, d, gain(c,d)])
    if rows:
        write("shape", "model fixed_ms adaptive_ms reduction_pct fixed_device_cycles adaptive_device_cycles device_reduction_pct", rows)


def operators():
    groups = defaultdict(dict)
    for f in sorted(BASE.glob("operators/*/*/cycles.csv")):
        for r in read(f):
            m, op, policy = r["model"], r["operator"], r["policy"]
            metrics = r
            groups[m, op][policy] = (int(r["median_cycles"]), metrics)
    rows = []
    for (m, op), cases in groups.items():
        (a, fixed), (b, adaptive) = cases["fixed"], cases["adaptive"]
        rows.append([m, op, a, b, gain(a,b), *[adaptive.get(f"shape_{i}_runs",0) for i in range(3)],
                     fixed["hbm_read"], adaptive["hbm_read"]])
    write("operators", "model operator fixed_cycles adaptive_cycles reduction_pct runs_8x16 runs_32x4 runs_4x32 fixed_static_read_bytes adaptive_static_read_bytes", rows)


def requests():
    groups = {}
    for p in sorted(BASE.glob("mixed-scheduling/*/*/*.csv")):
        groups[("mixed", p.parent.name, "default", p.stem)] = read(p)
    for p in sorted(BASE.glob("vision-joint/*/*/*/requests.csv")):
        profile, scheduler = p.parent.name.split("-serial-")
        groups[("vision", p.parents[1].name, profile, scheduler)] = read(p)
    rows = []
    for case, data in groups.items():
        if not data:
            continue
        assert all(r["top1"] == r.get("expected", r.get("reference")) for r in data)
        durations = [float(r["latency_s"]) for r in data]
        overlap = sum(any(float(pr["finish_s"]) > float(r["arrival_s"]) for pr in data[:i])
                      for i, r in enumerate(data))
        per_model = [mean(values) if (values := [t for r,t in zip(data,durations) if r["model"] == m]) else ""
                     for m in ("pointnet", "mobilenet_v2", "resnet50", "vit_b_16", "llama_3_2_1b")]
        rows.append([*case, len(data), mean(durations), sum(int(r["met"]) for r in data),
                     max(float(r["finish_s"]) for r in data), overlap, *per_model])
    write("requests", "trace shape profile scheduler count mean_s met duration_s overlap_arrivals pointnet_s mobilenet_s resnet_s vit_s llama_s", rows)


def storage():
    rows = []
    for p in sorted(BASE.glob("paired-storage/*/*/models.csv")):
        data = read(p)
        for a, b in zip(data[::2], data[1::2]):
            assert not int(a["hash_mismatches"]) and not int(b["hash_mismatches"])
            window = int(a["window_cycles"])
            common = min(int(s["last_done"]) for s in (a,b))-max(int(s["first_done"]) for s in (a,b))
            rows.append([a["profile"], a["lease_kib"], b["lease_kib"], window/50e6, a["completed"], b["completed"],
                         sum(int(s["completed"]) for s in (a,b))*50e6/window,
                         *(50e6/float(s["avg_iter_cycles"]) for s in (a,b)), 100*common/window])
    if rows:
        write("storage", "profile pointnet_kib resnet_kib seconds pointnet_count resnet_count combined_per_s pointnet_per_s resnet_per_s common_pct", rows)


if __name__ == "__main__":
    shapes()
    operators()
    requests()
    storage()
