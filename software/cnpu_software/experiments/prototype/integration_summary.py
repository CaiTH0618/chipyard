"""Report per-run and per-model results. Keep repeats separate."""
import json
from statistics import mean
from .coverage_summary import BASE, read, write, gain
from .integration import workload, LLAMA


def main():
    runs, models, comparisons = [], [], []
    for name in ("vision-poisson", "compact-periodic", "mixed-chat", "mixed-capped"):
        trace, limits, rate = workload(name)
        results = {}
        for file in sorted(BASE.glob(f"{name}/*/*/*/requests.csv")):
            folder, shape, stamp = file.parents[:3]
            cfg = json.loads((folder / "config.json").read_text())
            rows = read(file)
            assert len(rows) == len(trace)
            assert cfg["vision_execution"] == "serial"
            assert cfg["hbm_rate"] == (0 if rate == "off" else int(rate))
            profile, policy = cfg["sram_profile"], cfg["policy"]
            pool = profile in ("shared-512k", "private-256k-pool-512k")
            label = "+".join(k for k, active in (("shape", shape.name == "adaptive"),
                             ("pool", pool), ("schedule", policy == "sjf")) if active) or "off"
            keys = [name, stamp.name, label, shape.name, profile, cfg["hbm_rate"], policy]
            overlap, end = 0, 0
            for row, event in zip(rows, trace):
                m, t = row["model"], float(row["arrival_s"])
                assert m == event.get("model", LLAMA) and t == event["at_ms"]/1000
                assert row["top1"] == row["expected"]
                if m != LLAMA:
                    assert int(row["mask"]) == 15 and int(row["shared_bytes"]) == pool*524288
                overlap += t < end
                end = max(end, float(row["finish_s"]))
            for m in limits:
                delays = [float(r["latency_s"]) for r in rows if r["model"] == m]
                models.append([*keys, m, len(delays), mean(delays), max(delays), limits[m],
                               sum(d <= limits[m] for d in delays)])
            avg = mean(float(r["latency_s"]) for r in rows)
            met = sum(int(r["met"]) for r in rows)
            runs.append([*keys, len(rows), avg, met, overlap, end, max(float(r["lag_s"]) for r in rows)])
            results[label] = avg, met, overlap
        if len(results) == 8:
            single, pair = [min((k for k in results if k != "off" and k.count("+") == n),
                                key=lambda k: results[k][0]) for n in (0, 1)]
            off, s, p = [results[k][0] for k in ("off", single, pair)]
            full, met, overlap = results["shape+pool+schedule"]
            comparisons.append([name, len(trace), off, single, s, pair, p, full, met, overlap,
                                gain(off, full), gain(s, full), gain(p, full)])
    keys = "scenario timestamp enabled shape profile hbm_rate policy "
    write("integration_runs", keys + "count mean_s met overlapping_arrivals elapsed_s max_lag_s", runs)
    write("integration_models", keys + "model count mean_s worst_s limit_s met", models)
    write("integration_summary", "scenario count off_s single single_s pair pair_s full_s met overlap "
          "vs_off_pct vs_single_pct vs_pair_pct", comparisons)


if __name__ == "__main__":
    main()
