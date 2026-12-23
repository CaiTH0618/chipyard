"""Compare complete FPGA inference decisions with exported CPU references."""
import asyncio
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .coverage import DATA, LLAMA, MODELS, SOCKET, admin, call, export, replay


async def measure(dest, policy):
    admin("config", "set", "--vision-execution", "serial", "--hbm-rate", "off",
          "--sram-profile", "default", "--policy", "fifo", "--granularity", "request")
    with (dest / f"{policy}.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("model,sample,cpu,fpga,match,label,scores,max_abs,mean_abs".split(","))
        for model in ("pointnet", "mobilenet_v2", "resnet50", "vit_b_16", LLAMA):
            folder = DATA / model
            if model == LLAMA:
                samples = json.loads((folder / "samples.json").read_text())
                refs = np.fromfile(folder / "reference.f16.bin", "<f2").reshape(8, 128256)
                indices = range(8)
            else:
                manifest = MODELS[model].read_manifest(folder)
                count = json.loads((folder / "manifest.json").read_text())["num_samples"]
                indices = np.linspace(0, count - 1, 8).round().astype(int).tolist()
            for i in indices:
                if model == LLAMA:
                    ids = samples[i]["token_ids"]
                    assert len(ids) == 32 and ids[0] == 128000
                    event = dict(op="chat", at_ms=0, session=0, tokens=ids[1:], max_tokens=1)
                    await asyncio.sleep(0.5)
                    run = await replay(SOCKET, [event], "fifo", "request", "serial", "2:2", "fixed")
                    result = run["events"][0]["reply"]["result"]
                    assert result["prefix_before"] == 0
                    actual, = result["tokens"]
                    expected = int(refs[i].argmax())
                    metrics = ["", "", ""]
                else:
                    reply = await call(SOCKET, dict(op="infer", model=model, sample=i))
                    ref = np.frombuffer(export.read_sample(folder, manifest, "reference", i), "<f2")
                    out = np.frombuffer(bytes.fromhex(reply["result"]["logits_fp16_hex"]), "<f2")
                    assert out.shape == ref.shape and np.isfinite(out).all() and np.isfinite(ref).all()
                    error = np.abs(out.astype(float) - ref)
                    expected, actual = int(ref.argmax()), int(out.argmax())
                    metrics = [len(out), error.max(), error.mean()]
                label = "" if model == LLAMA else int(np.fromfile(folder / "labels.i32.bin", "<i4", count=1, offset=4*i)[0])
                row = [model, i, expected, actual, int(actual == expected), label, *metrics]
                writer.writerow(row)
                stream.flush()
                print(policy, row, flush=True)


if __name__ == "__main__":
    asyncio.run(measure(Path(sys.argv[1]), sys.argv[2]))
