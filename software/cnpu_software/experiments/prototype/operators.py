"""Reuse operator_trace lowering and interpreter, binding memory to CFOS buffers."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from .coverage import output, DATA, LLAMA

sys.path[:0] = ["../cfos", "../../tests/vcu128_cnpu_mxu_run"]
from elf_load import parse, allocate
from platform_layout import DEFAULT, Layout
import operator_trace as op

BUILD = Path("../../build/cnpu_software/operators")
ELF = BUILD / "measure.elf"
CASES = [("pointnet", "bmm_1"), ("pointnet", "amax_2"), ("pointnet", "relu_16"),
         ("mobilenet_v2", "features_2_conv_0_2"), ("mobilenet_v2", "features_2_conv_1_2"),
         ("resnet50", "layer1_0_conv2"), ("vit_b_16", "encoder_layers_encoder_layer_0_self_attention_attn"),
         ("vit_b_16", "encoder_layers_encoder_layer_0_mlp_linear_1"), (LLAMA, "layer_0_gate")]


def address(size):
    layout = Layout.read(DEFAULT)
    with ELF.open("rb") as f:
        return allocate(parse(f, layout), layout, harts=1, stack_size=16384,
                        input_size=size, output_size=32)[3]


BASE = address(1 << 20)


class BoardMemory(op.Interpreter):
    def __init__(self, target, regions):
        super().__init__(target, regions)
        self.bases = [a - target.hbm_base + BASE + 128 for a in self.bases]


def save(path, machine, group, shared, images, tensor, *args, **kwargs):
    assert shared is None and len(images) == 4
    start = machine.bases[-1] - BASE
    length = len(machine.regions[-1])
    packet = bytearray(start + length)
    for a, region in zip(machine.bases, machine.regions):
        packet[a-BASE:a-BASE+len(region)] = region
    words = [BASE, start, length]
    for core in range(4):
        packet.extend(bytes(-len(packet) % 64))
        words.extend([len(packet), len(images[core])])
        packet.extend(images[core])
    assert address(len(packet)) == BASE
    struct.pack_into("<11Q", packet, 0, *words)
    machine.execute_group(group)
    path.with_suffix(".ref").write_bytes(machine.regions[-1])
    path.write_bytes(packet)


def command(path):
    return [sys.executable, "../cfos/cfos.py", "--timeout", "120", "run", str(ELF),
            "--harts", "1", "--input", str(path), "--output-bytes", str(32+path.with_suffix(".ref").stat().st_size),
            "--output", str(path.with_suffix(".out"))]


def main():
    prepare = sys.argv[1] == "prepare"
    if not prepare:
        dest = output("operators", "quad")
        stream = (dest / "cycles.csv").open("w", newline="")
        w = csv.writer(stream)
        w.writerow("model,operator,rows,cols,policy,warmup,first,second,third,median_cycles,max_error,shape_0_runs,shape_1_runs,shape_2_runs,hbm_read".split(","))
    for model, name in CASES:
        if len(sys.argv) > 2 and name not in sys.argv[2:]:
            continue
        for policy in ("fixed", "adaptive"):
            path = BUILD / f"{model}-{name}-{policy}.bin"
            print(path, flush=True)
            if prepare:
                args = SimpleNamespace(model=model, data=DATA/model, operator=name, target=BUILD.parent/"target.json",
                                       rows=None, tokens=32, cores=4, private_kib=128, shared_kib=0,
                                       serial=False, shape_policy=policy, trace=path)
                with patch.object(op, "Interpreter", BoardMemory), patch.object(op, "write_trace", save):
                    op.make_operator(args)
                subprocess.run(command(path)+["--dry-run"], check=True)
                continue
            meta = json.loads(path.with_suffix(".json").read_text())
            subprocess.run(command(path), check=True)
            data = path.with_suffix(".out").read_bytes()
            cycles = struct.unpack_from("<4Q", data)
            def valid(buffer):
                return np.frombuffer(buffer, "<f2").reshape(meta["rows"], -1)[:, :meta["cols"]].astype(float)
            actual, ref = valid(data[32:]), valid(path.with_suffix(".ref").read_bytes())
            np.testing.assert_allclose(actual, ref, atol=0.0003, rtol=0.02, equal_nan=False)
            w.writerow([model, name, meta["rows"], meta["cols"], policy, *cycles,
                        sorted(cycles[1:])[1], np.max(np.abs(actual-ref)),
                        *(meta["instruction_metrics"].get(k, 0) for k in
                          ("shape_0_runs", "shape_1_runs", "shape_2_runs", "hbm_read"))])
            stream.flush()
    if not prepare:
        stream.close()


if __name__ == "__main__":
    main()
