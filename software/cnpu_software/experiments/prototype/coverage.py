"""Supplementary board measurements on a resident mixed service."""
import asyncio
import csv
import json
import sys
from datetime import datetime
from time import monotonic

import numpy as np

from .concurrency import SOCKET, admin, replay
from .shape import ROOT, DATA, MODELS, export, call

LLAMA = "llama_3_2_1b"


def chat(ms=0, session=0):
    ids = json.loads((DATA / LLAMA / "samples.json").read_text())[0]["token_ids"]
    assert ids[0] == 128000
    return dict(op="chat", at_ms=ms, tokens=ids[1:], session=session, max_tokens=1)


def check(model, reply):
    result = reply["result"]
    folder = DATA / model
    if model == LLAMA:
        assert result["prefix_before"] == 0
        expected = np.fromfile(folder / "reference.f16.bin", "<f2", count=128256)
        return result["tokens"][0], int(expected.argmax()), None
    ref = np.frombuffer(export.read_sample(folder, MODELS[model].read_manifest(folder), "reference", 0), "<f2")
    logits = np.frombuffer(bytes.fromhex(result["logits_fp16_hex"]), "<f2")
    return int(logits.argmax()), int(ref.argmax()), float(np.max(np.abs(logits.astype(float) - ref)))


def output(name, policy):
    path = ROOT / "results/coverage" / name / datetime.now().strftime("%Y%m%d-%H%M%S") / policy
    path.mkdir(parents=True)
    return path


async def shapes(policy, models):
    path = output("shape", policy)
    with (path / "models.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("model,profile,repeat,latency_ms,cycles,mask,shared_bytes,top1,reference,max_error".split(","))
        for model in models:
            profile = "default"
            admin("config", "set", "--vision-execution", "serial", "--hbm-rate", "off",
                  "--sram-profile", profile, "--policy", "fifo", "--granularity", "request")
            for repeat in range(4):
                if model == LLAMA:
                    await asyncio.sleep(0.5)
                    e = (await replay(SOCKET, [chat()], "fifo", "request", "serial", "2:2", "fixed"))["events"][0]
                    reply, elapsed = e["reply"], e["latency_s"]
                else:
                    times = {}
                    reply = await call(SOCKET, dict(op="infer", model=model, sample=0), timestamps=times)
                    elapsed = monotonic() - times["sent"]
                if "result" not in reply:
                    raise ValueError(reply)
                timing = reply["rocket_cycles"]
                lease = reply.get("leases", {}).get("first", {})
                row = [model, profile, repeat, round(elapsed*1000, 3),
                       timing.get("cnpu", timing.get("cnpu_dispatch_and_wait")),
                       lease.get("mask"), lease.get("bytes"), *check(model, reply)]
                writer.writerow(row)
                f.flush()
                print(row, flush=True)


if __name__ == "__main__":
    asyncio.run(shapes(sys.argv[1], sys.argv[2:] or ("pointnet", "mobilenet_v2", "resnet50", "vit_b_16", LLAMA)))
