"""Run from software/cnpu_software using python -B -m experiments.prototype.shape."""
import asyncio
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np

from offline.models import MODELS, export
from online.host.serve import admin_socket, call

if sys.version_info < (3, 11):
    raise SystemExit("Host service requires Python 3.11 or newer")

DATA = Path.home() / "proj/SimpleNNs/for_npu"
BUILD = Path("../../build/cnpu_software/validation")
ROOT = Path(__file__).parent
MODELS_TO_TEST = ("pointnet", "resnet50")


async def measure(policy, socket, writer, stream):
    cli = [sys.executable, "-B", "-m", "online.host.serve", "--socket", str(socket)]
    server = subprocess.Popen(cli + ["start", "--build", str(BUILD / policy / "serve"),
                                     "--data", str(DATA), "--config", "configs/serve-vision.json"])
    while not admin_socket(socket).exists():
        if server.poll() is not None:
            raise RuntimeError(f"{policy} service failed to start")
        await asyncio.sleep(1)
    try:
        subprocess.run(cli + ["config", "set", "--vision-execution", "serial",
                              "--hbm-rate", "off", "--sram-profile", "private-256k"], check=True)
        for model in MODELS_TO_TEST:
            folder = DATA / model
            manifest = MODELS[model].read_manifest(folder)
            reference = np.frombuffer(export.read_sample(folder, manifest, "reference", 0), "<f2")
            for repeat in range(4):
                times = {}
                reply = await call(socket, {"op": "infer", "model": model, "sample": 0}, timestamps=times)
                elapsed = (monotonic() - times["sent"]) * 1000
                if "result" not in reply:
                    raise RuntimeError(reply)
                result = reply["result"]
                logits = np.frombuffer(bytes.fromhex(result["logits_fp16_hex"]), "<f2")
                lease = reply["leases"]["first"]
                row = [policy, model, 0, repeat, round(elapsed, 3), reply["rocket_cycles"]["cnpu"],
                       lease["mask"], lease["bytes"], logits.argmax(), reference.argmax(),
                       float(np.max(np.abs(logits.astype(float) - reference)))]
                writer.writerow(row)
                stream.flush()
                print(row, flush=True)
                if not np.isfinite(logits).all() or logits.argmax() != reference.argmax():
                    raise RuntimeError("reference classification mismatch")
    finally:
        subprocess.run(cli + ["stop"], check=True)
        server.wait(timeout=60)


async def main():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = ROOT / "results/pilot/shape" / stamp
    output.mkdir(parents=True)
    with (output / "models.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("policy,model,sample,repeat,latency_ms,cnpu_cycles,mask,shared_bytes,top1,reference_top1,max_abs_error".split(","))
        for policy in ("adaptive", "fixed"):
            await measure(policy, Path(f"shape-{stamp}.sock"), writer, stream)


if __name__ == "__main__":
    asyncio.run(main())
