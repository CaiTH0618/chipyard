"""Run against an idle fixed-shape serve-vision-storage service on prototype.sock."""
import argparse
import asyncio
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from online.host.serve_replay import replay
from .shape import DATA, MODELS, ROOT, export

SOCKET = Path("prototype.sock")


def admin(*args):
    return json.loads(subprocess.check_output([sys.executable, "-B", "-m", "online.host.serve",
                                               "--socket", str(SOCKET), *args]))


def scheduling(out, profile="default", rate="off"):
    events = json.loads(Path("benchmarks/scheduling/vision.json").read_text())
    events = [e for e in events if e["op"] == "infer"]
    (out / "trace.json").write_text(json.dumps(events, indent=2))
    admin("config", "set", "--sram-profile", profile, "--hbm-rate", rate)
    with (out / "requests.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("policy,granularity,model,arrival_s,send_lag_s,latency_s,paused_cycles,mask,shared_bytes,top1,reference_top1,max_abs_error".split(","))
        for policy, granularity in [("fifo", "request"), ("sjf", "subgraph")]:
            result = asyncio.run(replay(SOCKET, events, policy, granularity, "dual", "2:2", "fixed"))
            (out / f"{policy}.json").write_text(json.dumps(result["configuration"], indent=2))
            for event in result["events"]:
                model, reply = event["model"], event["reply"]
                folder = DATA / model
                ref = np.frombuffer(export.read_sample(folder, MODELS[model].read_manifest(folder),
                                                       "reference", event["request"]["sample"]), "<f2")
                logits = np.frombuffer(bytes.fromhex(reply["result"]["logits_fp16_hex"]), "<f2")
                lease = reply["leases"]["first"]
                row = [policy, granularity, model, event["arrival_s"], event["send_lag_s"],
                       event["received_s"] - event["arrival_s"], reply["scheduling"]["paused_cycles"],
                       lease["mask"], lease["bytes"], logits.argmax(), ref.argmax(),
                       float(np.max(np.abs(logits.astype(float) - ref)))]
                writer.writerow(row)
                print(row, flush=True)
            stream.flush()


def storage(out):
    for profile, left, right in [("private-384k", 0, 0), ("default", 512, 512), ("default", 0, 1024)]:
        name = f"{profile}-{left}-{right}"
        test = admin("test", "--models", "resnet50", "vit_b_16", "--core-ratio", "2:2",
                     "--sram-profile", profile, "--quota-kib", str(left), str(right),
                     "--hbm-rate", "2560", "--warmup", "1", "--iterations", "2", "--case", "pair")
        report = admin("wait", str(test["test_id"]), "--output", str(out / name))
        print(name, report.get("error"), report.get("elapsed_seconds"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["scheduling", "storage"])
    name = parser.parse_args().experiment
    out = ROOT / "results/pilot" / name / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (scheduling if name == "scheduling" else storage)(out)
