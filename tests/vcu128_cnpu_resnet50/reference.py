#!/usr/bin/env python3
"""CPU checkpoint comparison, using the original folded FP16 export."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct

from build_assets import manifest
from compile_model import CHECKPOINTS, pair


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def mxu_dot(bias, a_rows, b_rows):
    """One MXU output lane across kernel rows, with the hardware K=4 reduction."""
    acc = fp32(bias)
    for a, b in zip(a_rows, b_rows, strict=True):
        products = [fp32(x * y) for x, y in zip(a, b, strict=True)]
        for start in range(0, len(products), 4):
            level = products[start:start + 4]
            while len(level) > 1:
                level = [fp32(level[i] + level[i + 1]) if i + 1 < len(level) else level[i]
                         for i in range(0, len(level), 2)]
            acc = fp32(acc + level[0])
    return struct.unpack("<e", struct.pack("<e", acc))[0]


def checkpoints(directory, sample):
    import torch
    import torch.nn.functional as f

    model = manifest(directory)
    if not 0 <= sample < model["num_samples"]:
        raise ValueError("invalid sample index")

    def tensor(data, shape):
        return torch.frombuffer(bytearray(data), dtype=torch.float16).reshape(shape)

    with (directory / model["files"]["inputs"]["file"]).open("rb") as file:
        size = 3 * 224 * 224 * 2
        file.seek(sample * size)
        x = tensor(file.read(size), (1, 3, 224, 224)).contiguous(memory_format=torch.channels_last)
    values = {model["graph_input"]: x}
    uses = {}
    for layer in model["layers"]:
        for key in layer["inputs"]:
            uses[key] = uses.get(key, 0) + 1
    with torch.inference_mode():
        for layer in model["layers"]:
            name, kind = layer["name"], layer["type"]
            inputs = [values[key] for key in layer["inputs"]]
            a = inputs[0]
            if kind in ("conv2d", "linear"):
                params = {key: tensor((directory / desc["file"]).read_bytes(), desc["shape"])
                          for key, desc in layer["parameters"].items()}
                if kind == "conv2d":
                    b = params["weight"].contiguous(memory_format=torch.channels_last)
                    value = f.conv2d(a, b, params["bias"], pair(layer["stride"]), pair(layer["padding"]))
                else:
                    value = f.linear(a, params["weight"], params["bias"])
            elif kind == "relu":
                value = a.relu()
            elif kind == "max_pool2d":
                value = f.max_pool2d(a, layer["kernel_size"], layer["stride"], layer["padding"])
            elif kind == "adaptive_avg_pool2d":
                value = f.adaptive_avg_pool2d(a, layer["output_size"])
            elif kind == "flatten":
                value = a.flatten(layer["start_dim"], layer["end_dim"])
            elif kind == "add":
                value = a + inputs[1]
            else:
                raise ValueError(kind)
            values[name] = value
            if name in CHECKPOINTS:
                yield name, value
            for key in layer["inputs"]:
                uses[key] -= 1
                if not uses[key]:
                    del values[key]


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("result", type=Path, help="single-sample checkpoint batch directory")
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    request = json.loads((args.result / "request.json").read_text())
    if len(request["ids"]) != 1 or not request["debug"]:
        parser.error("checkpoint mode must have been enabled for a single sample")
    for name, expected in checkpoints(args.dataset, request["ids"][0]):
        if expected.ndim == 4:
            expected = expected.permute(0, 2, 3, 1)
        raw = bytearray((args.result / f"{name}.f16.bin").read_bytes())
        actual = torch.frombuffer(raw, dtype=torch.float16).reshape(expected.shape)
        if not torch.isfinite(actual).all():
            raise ValueError(f"{name}: nonfinite output")
        errors = (actual.float() - expected.float()).abs()
        maximum = errors.amax()
        print(f"{name} {tuple(expected.shape)} MAE={errors.mean().item():.6g} "
              f"max={maximum.item():.6g} at {tuple(torch.unravel_index(errors.argmax(), errors.shape))}")


if __name__ == "__main__":
    main()
