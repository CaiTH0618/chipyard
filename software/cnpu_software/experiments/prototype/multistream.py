"""Five-model online scheduling and four-model equal-capacity replay."""
import asyncio
import csv
import json
from statistics import mean
import sys

from .coverage import chat, check, output, LLAMA, SOCKET, replay, admin
from .service_mix import event, measure

VIT, RES, MOB, PN = "vit_b_16", "resnet50", "mobilenet_v2", "pointnet"
DEADLINES = {LLAMA: 40, VIT: 18, RES: 9, MOB: 5, PN: 3}


def mixed(policy, profile="default", *, tuned=False):
    out = output("budget-scheduling" if tuned else "mixed-scheduling", policy)
    (out / "settings.json").write_text(json.dumps(dict(profile=profile, llama_cost=1 if tuned else 250)))
    trace = []
    for i in range(2):
        t = i * 23000
        trace.append(chat(t, i))
        trace.extend(event(t + offset, model) for offset, model in [
            (1100, VIT), (2700, PN), (5000, RES), (7600, MOB), (10000, PN),
            (13400, RES), (15700, PN), (18500, MOB), (20900, PN)])
    (out / "trace.json").write_text(json.dumps(trace, indent=2))
    admin("config", "set", "--sram-profile", profile, "--hbm-rate", "off")
    for scheduler, boundary in [("fifo", "request"), ("sjf", "subgraph")]:
        if tuned and scheduler == "fifo":
            continue
        result = asyncio.run(replay(SOCKET, trace, scheduler, boundary, "serial", "2:2", "fixed"))
        (out / f"{scheduler}.json").write_text(json.dumps(result["configuration"], indent=2))
        delays = []
        with (out / f"{scheduler}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("model,arrival_s,lag_s,finish_s,latency_s,deadline_s,met,paused_cycles,top1,reference,max_error".split(","))
            for e in result["events"]:
                m, r = e["model"], e["reply"]
                if "result" not in r:
                    raise ValueError(r)
                delay = e["received_s"] - e["arrival_s"]
                delays.append(delay)
                w.writerow([m, e["arrival_s"], e["send_lag_s"], e["received_s"], delay,
                            DEADLINES[m], int(delay <= DEADLINES[m]), r["scheduling"]["paused_cycles"], *check(m, r)])
        print(scheduler, result["duration_s"], mean(delays), flush=True)


def joint(policy):
    out = output("vision-joint", policy)
    trace = [event(i * 17000 + offset, model) for i in range(3)
             for offset, model in [(0, VIT), (1400, PN), (3200, RES), (5400, MOB),
                                   (8100, PN), (10500, MOB), (13300, PN)]]
    (out / "trace.json").write_text(json.dumps(trace, indent=2))
    for profile in ("private-384k", "default"):
        for scheduler in ("fifo", "sjf"):
            measure(out, trace, profile, "serial", scheduler, 2560, DEADLINES)


def storage():
    from .storage import run
    run(output("paired-storage", "fixed"), 1280, 8, [256, 512], False, (PN, RES))


if __name__ == "__main__":
    {"mixed": mixed, "joint": joint}[sys.argv[1]](sys.argv[2])
