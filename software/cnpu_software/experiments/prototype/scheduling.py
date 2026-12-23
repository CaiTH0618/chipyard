"""Standalone five-model scheduling comparison, with common relative deadlines."""
import asyncio
import csv
import json
from statistics import mean

from .coverage import LLAMA, SOCKET, admin, chat, check, output, replay
from .multistream import MOB, PN, RES, VIT, event

LIMITS = {PN: 4, MOB: 9, RES: 9, VIT: 18, LLAMA: 60}
ORIGINAL = {PN: 3, MOB: 5, RES: 9, VIT: 18, LLAMA: 40}
WAVE = [(1100, VIT), (2700, PN), (13000, RES), (21000, MOB), (22000, PN),
        (29000, RES), (31000, PN), (38000, MOB), (40000, PN)]


def main():
    out = output("scheduling-steady", "fixed")
    trace = []
    for session in range(2):
        start = 56000 * session
        trace.append(chat(start, session))
        trace.extend(event(start + ms, m) for ms, m in WAVE)
    (out / "trace.json").write_text(json.dumps(trace, indent=2))
    admin("config", "set", "--sram-profile", "default", "--hbm-rate", "off")
    for policy, boundary in (("fifo", "request"), ("sjf", "subgraph")):
        result = asyncio.run(replay(SOCKET, trace, policy, boundary, "serial", "2:2", "fixed"))
        (out / f"{policy}.json").write_text(json.dumps(result["configuration"], indent=2))
        rows = []
        for e in result["events"]:
            m, reply = e["model"], e["reply"]
            actual, expected, error = check(m, reply)
            delay = e["received_s"] - e["arrival_s"]
            rows.append(dict(model=m, arrival_s=e["arrival_s"], lag_s=e["send_lag_s"],
                             finish_s=e["received_s"], latency_s=delay, deadline_s=LIMITS[m],
                             met=int(delay <= LIMITS[m]), original_met=int(delay <= ORIGINAL[m]),
                             paused_cycles=reply["scheduling"]["paused_cycles"],
                             top1=actual, reference=expected, max_error=error))
        with (out / f"{policy}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        assert all(r["top1"] == r["reference"] for r in rows)
        print(out, policy, mean(r["latency_s"] for r in rows), sum(r["met"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
