"""Reuse classification MAE and request complete Llama scores on the fixed service."""
import asyncio
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .coverage import DATA, LLAMA, SOCKET, call
from online.host.serve import admin_socket


async def main(dest):
    samples = json.loads((DATA / LLAMA / "samples.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(DATA.parent / "checkpoints" / LLAMA, local_files_only=True)
    endpoint = admin_socket(SOCKET)
    with (dest / "fixed.csv").open() as source, (dest / "output_error.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("model,sample,scores,mean_abs_error,mean_abs_reference,relative_l1_pct,max_abs_error".split(","))
        for row in csv.DictReader(source):
            model, i = row["model"], int(row["sample"])
            n = int(row["scores"] or 128256)
            ref = np.fromfile(DATA / model / "reference.f16.bin", "<f2", count=n, offset=2*n*i).astype(float)
            assert len(ref) == n and ref.argmax() == int(row["cpu"])
            if model == LLAMA:
                sample = samples[i]
                prompt = tokenizer.decode(sample["token_ids"][1:], clean_up_tokenization_spaces=False)
                assert tokenizer.encode(prompt, add_special_tokens=False) == sample["token_ids"][1:]
                turn = dict(user=prompt, reset=True, logits=True, max_new_tokens=1)
                with tempfile.NamedTemporaryFile("w", dir=dest) as scenario:
                    json.dump(dict(turns=[turn]), scenario)
                    scenario.flush()
                    test = await call(endpoint, dict(op="test", kind="llama", scenario=scenario.name))
                    reply = await call(endpoint, dict(op="wait", id=test["test_id"]))
                if "result" not in reply:
                    raise RuntimeError(reply)
                result = reply["result"][1][0]
                out = np.frombuffer(bytes.fromhex(result["logits_fp16_hex"]), "<f2")
                assert out.shape == ref.shape and np.isfinite(out).all()
                assert out.argmax() == int(row["fpga"]) and result["prefix_before"] == 0 and result["tokens"] == [int(row["fpga"])]
                error = np.abs(out - ref)
                mae, maximum = error.mean(), error.max()
            else:
                mae, maximum = float(row["mean_abs"]), float(row["max_abs"])
            scale = np.abs(ref).mean()
            writer.writerow([model, i, n, mae, scale, 100*mae/scale, maximum])
            stream.flush()
            print(model, i, 100*mae/scale, flush=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
