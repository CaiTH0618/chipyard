"""Compile the TorchVision ViT-B/16 FP16 export for VCU128."""
import argparse
from dataclasses import replace
from pathlib import Path
import struct
import sys

from layout import PATCHES, PATCH_WIDTH

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/vcu128_cnpu_inference"))
sys.path.insert(0, str(ROOT / "generators/cnpu/software/tools"))
from pack_gelu_lut import gelu_table
from bundle import Bundle
from kernels import LD, SPAD, ST, VPU, WEIGHTS, Buffer, Program, align, parameters, pointwise
from compile_model import VADD, VLD, VST, transfer, vector, vpu_word
from attention import VFLUT, VFLUT_LOAD, attention, exp_table

TOKENS, HIDDEN, HEADS, HEAD = 197, 768, 12, 64
VNORM = 0x80


def append_weights(bundle, data):
    offset = bundle.weights.tell()
    if offset % 16:
        raise ValueError("unaligned weights")
    bundle.weights.write(data)
    bundle.weights.write(bytes(-len(data) % 16))
    return offset


def weights_buffer(bundle, layer, role, rows, width):
    data = (bundle.directory / layer["parameters"][role]["file"]).read_bytes()
    buf = Buffer(rows, width, WEIGHTS, append_weights(bundle, data))
    if len(data) != buf.size:
        raise ValueError(f"{layer['name']}: incorrect {role} shape")
    return buf


def row_norm(p, b, layer, src, dst):
    gamma = weights_buffer(b, layer, "weight", 1, src.channels)
    beta = weights_buffer(b, layer, "bias", 1, src.channels)
    x = 32 + gamma.pitch + beta.pitch
    chunk = (SPAD - x) // src.pitch
    for first in range(0, src.rows, chunk):
        rows = min(chunk, src.rows - first)
        desc = append_weights(b, struct.pack("<IIIIHHIfHH", x, x, 32, 32 + gamma.pitch,
                                             src.channels, rows, src.pitch, layer["eps"], 3, 0))
        p.begin()
        if first == 0:
            p.dma(LD, WEIGHTS, gamma.offset, 32, gamma.pitch + beta.pitch)
        p.dma(LD, WEIGHTS, desc, 0, 32)
        p.dma(LD, src.region, src.offset + first * src.pitch, x, rows * src.pitch)
        p.compute(VPU).append(vpu_word(VNORM, 0, 0, 0))
        p.store(VPU)
        p.dma(ST, dst.region, dst.offset + first * dst.pitch, x, rows * src.pitch)
        p.end()


def vector_rows(p, dst, source_ranges, *, lut=None):
    """Apply add or GELU to contiguous 16-byte aligned tensor spans."""
    for first_row, rows, left, right in source_ranges:
        if left.pitch != dst.pitch or right is not None and right.pitch != dst.pitch:
            raise ValueError("inconsistent vector row pitches")
        chunk = (SPAD - 1040) // (2 * dst.pitch)
        for first in range(0, rows, chunk):
            size = min(chunk, rows - first) * dst.pitch
            p.begin()
            if lut is not None and p.tiles == 0:
                p.dma(LD, WEIGHTS, lut, SPAD - 1040, 1040)
            p.dma(LD, left.region, left.offset + first * left.pitch, 0, size)
            if right is not None:
                p.dma(LD, right.region, right.offset + first * right.pitch, size, size)
            ops = p.compute(VPU)
            if lut is not None and p.tiles == 0:
                ops.append(vpu_word(VFLUT_LOAD, 0, 0, SPAD - 1040))
            for offset in range(0, size, 128):
                vl = min(64, (size - offset) // 2)
                ops.append(transfer(VLD, 0, vl, offset))
                if right is not None:
                    ops.extend((transfer(VLD, 1, vl, size + offset),
                                vector(VADD, 0, 0, 1, vl)))
                else:
                    ops.append(vpu_word(VFLUT, 0, vl, 0))
                ops.append(transfer(VST, 0, vl, offset))
            p.store(VPU)
            p.dma(ST, dst.region, dst.offset + (first_row + first) * dst.pitch, 0, size)
            p.end()


def compile_model(directory, output):
    with Bundle(directory, output, "vit_b_16", "torchvision_vit_b_16",
                [3, 224, 224], 1000, input_geometry=(PATCHES, PATCH_WIDTH)) as b:
        spec = b.model["vit"]
        if (b.model["weights"] != "IMAGENET1K_V1" or b.model["input_layout"] != "NCHW" or
                [spec[k] for k in ("num_tokens", "hidden_dim", "num_heads", "head_dim",
                                  "num_layers", "mlp_dim", "attention_scale")] !=
                [TOKENS, HIDDEN, HEADS, HEAD, 12, 3072, 0.125]):
            raise ValueError("unexpected ViT export")
        exp = append_weights(b, exp_table())
        gelu = append_weights(b, gelu_table())
        tensors = {b.model["graph_input"]: b.input}
        class_token = None
        for layer in b.layers:
            name, kind = layer["name"], layer["type"]
            inputs = [tensors[key] for key in layer["inputs"]]
            src = inputs[0]
            p = Program()
            if kind in ("flatten", "transpose"):
                # The patch projection already emits [patch, channel].
                tensors[name] = src
                continue
            if kind == "prepend_cls_token":
                class_token = weights_buffer(b, layer, "class_token", 1, HIDDEN)
                tensors[name] = src
                continue
            if kind == "select_token":
                if layer["index"] != 0:
                    raise ValueError("unexpected CLS selection")
                tensors[name] = replace(src, rows=1)
                continue
            if kind in ("linear", "conv2d"):
                if kind == "conv2d":
                    if (layer["kernel_size"], layer["stride"], layer["padding"],
                            layer["dilation"], layer["groups"]) != ([16, 16], [16, 16], [0, 0], [1, 1], 1):
                        raise ValueError("unexpected patch projection geometry")
                    oc = layer["out_channels"]
                else:
                    oc = layer["out_features"]
                weights, biases = parameters(directory, layer)
                if len(weights) != src.channels * oc or len(biases) != oc:
                    raise ValueError(f"{name}: incorrect weight or bias shape")
                dst = b.logits if name == b.model["graph_output"] else b.buffer(src.rows, oc)
                tile = dict(panel_limit=8, row_tile=12) if src.channels == 3072 else {}
                pointwise(p, b.weights, src, dst, weights, biases, **tile)
            elif kind == "add_pos_embedding":
                pos = weights_buffer(b, layer, "pos_embedding", TOKENS, HIDDEN)
                dst = b.buffer(TOKENS, HIDDEN)
                vector_rows(p, dst, [(0, 1, class_token, pos),
                                      (1, PATCHES, src, replace(pos, offset=pos.offset + pos.pitch))])
            elif kind == "layer_norm":
                # After the final norm only the CLS output is observable.
                if all(follow["type"] == "select_token" for follow in b.layers if name in follow["inputs"]):
                    src = replace(src, rows=1)
                dst = b.buffer(src.rows, src.channels)
                row_norm(p, b, layer, src, dst)
            elif kind == "scaled_dot_product_attention":
                dst = b.buffer(src.rows, src.channels)
                attention(p, *inputs, dst, exp)
            elif kind in ("add", "gelu"):
                dst = b.buffer(src.rows, src.channels)
                vector_rows(p, dst, [(0, src.rows, src, inputs[1] if kind == "add" else None)],
                            lut=gelu if kind == "gelu" else None)
            else:
                raise ValueError(f"{name}: unsupported {kind}")
            tensors[name] = dst
            b.add(name, kind, p, dst, checkpoint=(
                name in ("conv_proj", "encoder_pos_embedding", "encoder_ln") or
                "encoder_layer_0" in name or name in ("add", "add_1")))
        b.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compile_model(args.directory, args.output)
