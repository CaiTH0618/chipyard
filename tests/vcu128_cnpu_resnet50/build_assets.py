"""Read the SimpleNNs export and preserve FP16 bit patterns during packing."""
from array import array
import json
from math import prod
from pathlib import Path
import sys


def align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def manifest(directory):
    model = json.loads((directory / "manifest.json").read_text())
    if (
        model["format_version"] != 2
        or model["architecture"] != "torchvision_resnet50_v1.5"
        or model["input_layout"] != "NCHW"
        or model["input_shape"] != [3, 224, 224]
        or model["output_dim"] != 1000
        or model["binary_format"]["endianness"] != "little"
        or model["parameter_layouts"]["conv2d_weight"] !=
        "[out_channels, in_channels/groups, kernel_h, kernel_w]"
        or model["parameter_layouts"]["linear_weight"] != "[out_features, in_features]"
    ):
        raise ValueError("unsupported ResNet50 export")
    count = model["num_samples"]
    if not 0 < count <= 0xffffffff:
        raise ValueError("invalid sample count")
    expected = {"inputs": ([count, 3, 224, 224], "float16"),
                "labels": ([count], "int32"), "reference": ([count, 1000], "float16")}
    for name, (shape, dtype) in expected.items():
        field = model["files"][name]
        if field["shape"] != shape or field["dtype"] != dtype:
            raise ValueError(f"unexpected {name} shape or dtype")
    if model["files"]["labels"]["label_base"] != 0:
        raise ValueError("labels must be zero-based")
    records = list(model["files"].values())
    for layer in model["layers"]:
        records.extend(layer.get("parameters", {}).values())
    for record in records:
        width = {"float16": 2, "int32": 4}[record["dtype"]]
        path = directory / record["file"]
        if path.stat().st_size != record["bytes"] or record["bytes"] != width * prod(record["shape"]):
            raise ValueError(f"{path}: byte size does not match manifest")
    return model


def halfwords(data):
    values = array("H")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def little_endian(values):
    if sys.byteorder == "little":
        return values.tobytes()
    copy = array("H", values)
    copy.byteswap()
    return copy.tobytes()


def pack_input(raw, pixels):
    if len(raw) != pixels * 6:
        raise ValueError("truncated NCHW image")
    source = halfwords(raw)
    packed = array("H", [0]) * (pixels * 8)
    for channel in range(3):
        packed[channel::8] = source[channel * pixels:(channel + 1) * pixels]
    return little_endian(packed)


def packed_parameters(directory, layer, r, s, ic, oc, block=8):
    """Yield one HWIO weight block and its padded bias, for each OC block."""
    params = layer["parameters"]
    shape = [oc, ic] if layer["type"] == "linear" else [oc, ic, r, s]
    if params["weight"]["shape"] != shape or params["bias"]["shape"] != [oc]:
        raise ValueError(f"{layer['name']}: inconsistent parameter shapes")
    if any(p["dtype"] != "float16" for p in params.values()):
        raise ValueError(f"{layer['name']}: expected FP16 parameters")
    src = halfwords((directory / params["weight"]["file"]).read_bytes())
    biases = halfwords((directory / params["bias"]["file"]).read_bytes())
    n_ic = align(ic, 8)
    for o in range(0, oc, block):
        packed = array("H", [0]) * (r * s * n_ic * block)
        for lane in range(min(block, oc - o)):
            start = (o + lane) * ic * r * s
            for tap in range(r * s):
                base = tap * n_ic * block + lane
                packed[base:base + ic * block:block] = src[start + tap:start + ic * r * s:r * s]
        bias = biases[o:o + block]
        bias.extend([0] * (block - len(bias)))
        yield little_endian(packed), little_endian(bias)
