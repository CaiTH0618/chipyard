"""Replay fixed arrivals on a preloaded storage-capable vision service."""
import argparse
import asyncio
import csv
import json
from datetime import datetime
from statistics import mean

import numpy as np

from .concurrency import ROOT, SOCKET, admin, replay
from .shape import DATA, MODELS, export

SHORT = "pointnet"
LONG = "mobilenet_v2"


def event(ms, model):
    return dict(at_ms=ms, op="infer", model=model, sample=0)


def measure(out, trace, profile, mode, policy, rate, deadlines):
    granularity = "subgraph" if policy == "sjf" else "request"
    admin("config", "set", "--sram-profile", profile, "--hbm-rate", str(rate))
    result = asyncio.run(replay(SOCKET, trace, policy, granularity, mode, "3:1", "fixed"))
    case = out / f"{profile}-{mode}-{policy}"
    case.mkdir()
    (case / "config.json").write_text(json.dumps(result["configuration"], indent=2))
    rows = []
    for e in result["events"]:
        model, reply = e["model"], e["reply"]
        if "error" in reply:
            raise RuntimeError(reply["error"])
        folder = DATA / model
        ref = np.frombuffer(export.read_sample(folder, MODELS[model].read_manifest(folder), "reference", 0), "<f2")
        logits = np.frombuffer(bytes.fromhex(reply["result"]["logits_fp16_hex"]), "<f2")
        lease = reply["leases"]["first"]
        latency = e["received_s"] - e["arrival_s"]
        timing = reply["scheduling"]
        rows.append(dict(model=model, arrival_s=e["arrival_s"], lag_s=e["send_lag_s"],
                         finish_s=e["received_s"], latency_s=latency, deadline_s=deadlines.get(model),
                         met=int(latency <= deadlines[model]) if deadlines else None,
                         mask=lease["mask"], shared_bytes=lease["bytes"], start=timing["dispatched_cycle"],
                         done=timing["done_cycle"], paused=timing["paused_cycles"],
                         top1=int(logits.argmax()), expected=int(ref.argmax()),
                         max_error=float(np.max(np.abs(logits.astype(float) - ref)))))
    with (case / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(case.name, result["duration_s"], mean(r["latency_s"] for r in rows),
          [round(r["latency_s"], 2) for r in rows], flush=True)
    if any(r["top1"] != r["expected"] or not np.isfinite(r["max_error"]) for r in rows):
        raise ValueError("classification mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shape", choices=["fixed", "adaptive"])
    parser.add_argument("--rate", type=int, default=1280)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--check-dual", action="store_true")
    args = parser.parse_args()
    out = ROOT / "results/pilot/service-mix" / datetime.now().strftime("%Y%m%d-%H%M%S") / args.shape
    out.mkdir(parents=True)
    if args.joint:
        trace = [event(i * 6500 + offset, model) for i in range(8)
                 for offset, model in [(0, LONG), (900, SHORT), (3400, SHORT)]]
        deadlines = {SHORT: 2.0, LONG: 14.0}
        (out / "trace.json").write_text(json.dumps(trace, indent=2))
        (out / "deadlines.json").write_text(json.dumps(deadlines))
        for profile in ("default", "private-384k"):
            for policy in ("sjf", "fifo"):
                measure(out, trace, profile, "serial", policy, args.rate, deadlines)
                if args.check_dual and profile == "default" and policy == "sjf":
                    measure(out, trace, profile, "dual", policy, args.rate, deadlines)
        return
    trace = [event(i * 50, [LONG, SHORT][i % 2]) for i in range(8)]
    (out / "trace.json").write_text(json.dumps(trace, indent=2))
    for mode in ("serial", "dual"):
        measure(out, trace, "default", mode, "fifo", args.rate, {})


if __name__ == "__main__":
    main()
