"""Input and weight handling for folded SimpleNNs FP16 exports."""
import json
import math
import struct


def read_manifest(directory, architecture, layout, input_shape, output_dim):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest["format_version"] != 2 or manifest["architecture"] != architecture
            or manifest["input_layout"] != layout or manifest["input_shape"] != input_shape
            or manifest["output_dim"] != output_dim
            or manifest["binary_format"] != {"endianness": "little", "header": False,
                                             "padding": False, "memory_order": "C_row_major"}):
        raise ValueError(f"unsupported {architecture} export")
    for key, shape in (("inputs", [manifest["num_samples"], *input_shape]),
                       ("reference", [manifest["num_samples"], output_dim])):
        record = manifest["files"][key]
        if record["shape"] != shape or record["dtype"] != "float16" or record["bytes"] != 2 * math.prod(shape):
            raise ValueError(f"invalid {key} metadata")
    return manifest


def read_weights(directory, layer, name, shape):
    record = layer["parameters"][name]
    if record["dtype"] != "float16" or record["shape"] != shape:
        raise ValueError(f"{layer['name']}: invalid {name} metadata")
    data = (directory / record["file"]).read_bytes()
    if len(data) != record["bytes"] or len(data) != math.prod(shape) * 2:
        raise ValueError(f"{layer['name']}: invalid {name} size")
    return data


def ordered_layers(manifest):
    layers = manifest["layers"]
    names = [layer["name"] for layer in layers]
    known = {manifest["graph_input"]}
    if names != manifest["forward_order"] or manifest["graph_output"] not in names:
        raise ValueError("invalid model graph order")
    for layer in layers:
        name = layer["name"]
        if name in known or not layer["inputs"] or not set(layer["inputs"]) <= known:
            raise ValueError(f"{name}: invalid graph inputs or duplicate name")
        known.add(name)
    return layers


def read_sample(directory, manifest, key, sample):
    if not 0 <= sample < manifest["num_samples"]:
        raise ValueError(f"sample {sample} out of range")
    record = manifest["files"][key]
    sample_bytes = math.prod(record["shape"][1:]) * 2
    with (directory / record["file"]).open("rb") as stream:
        stream.seek(sample * sample_bytes)
        data = stream.read(sample_bytes)
    if len(data) != sample_bytes:
        raise ValueError(f"truncated {key} at sample {sample}")
    return data


def pack_sample(raw, tensor):
    rows = tensor["rows"]
    cols = tensor["cols"]
    pitch = tensor["pitch"]
    packed = bytearray(rows * pitch)
    for i in range(rows):
        for c in range(cols):
            src = 2 * (c * rows + i)
            dst = i * pitch + 2 * c
            packed[dst:dst + 2] = raw[src:src + 2]
    return packed


def pack_input(adapter, raw, tensor):
    return getattr(adapter, "pack_sample", pack_sample)(raw, tensor)


def reference(raw):
    return tuple(value for value, in struct.iter_unpack("<e", raw))
