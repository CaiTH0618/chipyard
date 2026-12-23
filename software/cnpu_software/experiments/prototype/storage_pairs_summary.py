"""Summarize equal-budget paired measurements at 50 MHz."""
import csv
from pathlib import Path

root = Path(__file__).parent / "results/coverage/storage-pairs"
with (root / "summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow("run,partner,rate,profile,pointnet_count,partner_count,seconds,total_per_s,pointnet_per_s,partner_per_s,common_pct,full_hbm_bytes,total_gain_pct,pointnet_gain_pct,partner_gain_pct".split(","))
    for file in sorted(root.glob("*/*/models.csv")):
        rows = list(csv.DictReader(file.open()))
        values = {}
        for a,b in (rows[:2],rows[2:]):
            assert a["hash_mismatches"] == b["hash_mismatches"] == "0"
            folder = file.parent / f"{a['profile']}-{a['lease_kib']}-{b['lease_kib']}"
            h = next(csv.DictReader((folder / "hbm_scenarios.csv").open()))
            window = int(a["window_cycles"])
            span = min(int(r["last_done"]) for r in (a,b))-max(int(r["first_done"]) for r in (a,b))
            counts = [int(r["completed"]) for r in (a,b)]
            values[a["profile"]] = [*counts,window/5e7,sum(counts)*5e7/window,
                                    *(5e7/float(r["avg_iter_cycles"]) for r in (a,b)),
                                    span*100/window,int(h["read_bytes"])+int(h["write_bytes"])]
        base = values["private-384k"]
        for profile,v in values.items():
            writer.writerow([file.parents[1].name,b["model"],a["rate"],profile,*v,
                             *(round((v[i]/base[i]-1)*100,4) for i in (3,4,5))])
