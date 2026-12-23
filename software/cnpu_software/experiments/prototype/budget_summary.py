"""Compact report tables for the equal-capacity experiments."""
import json
from statistics import median, mean

from .coverage_summary import BASE, read, write


def summarize():
    runs = []
    for f in sorted(BASE.glob("budget-joint/*/*/*/requests.csv")):
        case = f.parent
        config = json.loads((case / "config.json").read_text())
        rows = read(f)
        vals = [float(r["latency_s"]) for r in rows]
        pool = int(rows[0]["shared_bytes"])
        assert all(r["top1"] == r["expected"] and int(r["shared_bytes"]) == pool and r["mask"] == "15" for r in rows)
        runs.append([case.parents[1].name, config["hbm_rate"], case.parent.name,
                     config["sram_profile"], config["policy"], len(rows), mean(vals),
                     sum(int(r["met"]) for r in rows), max(float(r["finish_s"]) for r in rows),
                     pool // 1024])
    write("budget_joint", "timestamp rate shape profile scheduler count mean_s met elapsed_s lease_kib", runs)
    schedules = []
    for folder in ["mixed-scheduling", "budget-scheduling"]:
        for f in sorted(BASE.glob(folder + "/*/*/*.csv")):
            settings = f.parent / "settings.json"
            cfg = json.loads(settings.read_text()) if settings.exists() else {"profile":"default","llama_cost":250}
            rows = read(f)
            assert all(r["top1"] == r["reference"] for r in rows)
            llama = [r for r in rows if r["model"] == "llama_3_2_1b"]
            schedules.append([f.parents[1].name, cfg["profile"], f.stem, cfg["llama_cost"],
                              mean(float(r["latency_s"]) for r in rows), sum(int(r["met"]) for r in rows),
                              mean(float(r["latency_s"]) for r in llama), sum(int(r["met"]) for r in llama)])
    write("budget_scheduling", "timestamp profile policy llama_cost mean_s met llama_s llama_met", schedules)
    storage = []
    for f in sorted(BASE.glob("llama-storage/*/*/requests.csv")):
        rows = read(f)
        assert all(r["token"] == r["reference"] for r in rows)
        storage.append([f.parents[1].name, f.parent.name,
                        *(median(float(r[key]) for r in rows[1:]) for key in ("latency_s", "device_cycles","total_cycles"))])
    write("llama_storage", "timestamp profile median_s device_cycles total_cycles", storage)


if __name__ == "__main__":
    summarize()
