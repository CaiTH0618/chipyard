"""Replay matched open-loop workloads on the resident four-core service."""
import asyncio
import csv
import json
import random
import sys
from statistics import mean

from .coverage import chat, check, output, LLAMA, SOCKET, replay, admin
from .multistream import VIT, RES, MOB, PN, event


def workload(name):
    if name == "vision-poisson":
        rng = random.Random(20261222)
        models = [VIT]*2 + [MOB]*4 + [PN]*10
        t, times = 0, []
        for _ in models:
            t += rng.expovariate(1/5)
            times.append(round(t*1000))
        rng.shuffle(models)
        trace = [event(ms, m) for ms, m in zip(times, models)]
        return trace, {PN: 4, MOB: 12, VIT: 25}, "2560"
    if name == "compact-periodic":
        trace = [event(20000*i + ms, m) for i in range(3)
                 for ms, m in [(0, RES), (1100, PN), (6100, PN), (8500, MOB),
                               (11100, PN), (16100, PN)]]
        return trace, {PN: 4, MOB: 10, RES: 22}, "1280"
    assert name in ("mixed-chat", "mixed-capped")
    trace = [event(22000*i + ms, m) for i in range(3)
             for ms, m in [(0, MOB), (1500, PN), (7000, PN), (12500, PN), (18000, PN)]]
    trace.extend([event(24000, RES), event(47000, VIT)])
    rng = random.Random(2026)
    t = 0
    for session in range(2):
        t += rng.expovariate(1/45)
        trace.append(chat(round(t*1000), session))
    return sorted(trace, key=lambda e: e["at_ms"]), {PN: 4, MOB: 9, RES: 28, VIT: 28, LLAMA: 32}, ("4096" if name == "mixed-capped" else "off")


def run(name, shape, profiles):
    trace, limits, rate = workload(name)
    out = output(name, shape)
    for key, data in (("trace", trace), ("deadlines", limits)):
        (out / f"{key}.json").write_text(json.dumps(data, indent=2))
    for profile in profiles:
        admin("config", "set", "--sram-profile", profile, "--hbm-rate", rate)
        for policy, boundary in (("sjf", "subgraph"), ("fifo", "request")):
            case = out / f"{profile}-{policy}"
            case.mkdir()
            result = asyncio.run(replay(SOCKET, trace, policy, boundary, "serial", "2:2", "fixed"))
            (case / "config.json").write_text(json.dumps(result["configuration"], indent=2))
            rows = []
            for e in result["events"]:
                m, reply = e["model"], e["reply"]
                if "result" not in reply:
                    raise ValueError(reply)
                delay = e["received_s"] - e["arrival_s"]
                lease = reply.get("leases", {}).get("first", {})
                actual, expected, error = check(m, reply)
                rows.append(dict(model=m, arrival_s=e["arrival_s"], lag_s=e["send_lag_s"],
                                 finish_s=e["received_s"], latency_s=delay, deadline_s=limits[m],
                                 met=int(delay <= limits[m]), mask=lease.get("mask"),
                                 shared_bytes=lease.get("bytes"), paused=reply["scheduling"]["paused_cycles"],
                                 top1=actual, expected=expected, max_error=error))
            with (case / "requests.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            print(case, mean(r["latency_s"] for r in rows), sum(r["met"] for r in rows), flush=True)
            if any(r["top1"] != r["expected"] for r in rows):
                raise ValueError("prediction mismatch")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3:])
