"""Lower the folded TorchVision ResNet50 v1.5 export."""
from collections import Counter
from dataclasses import dataclass
import math

from ..backend.kernels import matmul, pooling, tensor_ops, wide_convolution
from ..backend.tiling import partition
from . import export

SEGMENT_CUTS = ("maxpool", "layer1_2_relu_2", "layer2_3_relu_2", "layer3_5_relu_2", "layer4_2_relu_2")
SERVE_CUTS = ("layer1_2_relu_2", "layer2_1_relu_2", "layer2_3_relu_2",
              "layer3_2_relu_2", "layer3_5_relu_2")
CHECKPOINTS = {"relu", "maxpool", "avgpool"}


@dataclass
class Stage:
    name: str
    nodes: list
    inputs: list
    rows: int
    cols: int
    kind: str
    hw: tuple
    kernel: int = 1
    stride: int = 1
    padding: int = 0
    weight: bytes | None = None
    bias: bytes | None = None
    postprocess: str | None = None

    @property
    def src(self):
        return self.inputs[0]

    @property
    def reduction(self):
        return "avg" if self.kind == "avgpool" else None

    def tiles(self, target, cores):
        spatial = self.kind in ("spatial", "rgb_stem", "downsample", "maxpool")
        width = (self.hw[1] + 2 * self.padding - self.kernel) // self.stride + 1
        return partition(self.rows, self.cols, cores, row_grain=width if spatial else matmul.ROW_TILE,
                         col_grain=target.dma_beat // 2)

    def emit(self, program, weights, tensors, dst, tile, *, partial=False):
        src = tensors[self.src]
        if self.kind in ("spatial", "rgb_stem"):
            wide_convolution.emit(program, weights, src, dst, hw=self.hw, kernel=self.kernel,
                                  stride=self.stride, padding=self.padding, weight=self.weight,
                                  bias=self.bias, relu=self.postprocess == "relu", tile=tile,
                                  rgb=self.kind == "rgb_stem")
        elif self.kind == "downsample":
            wide_convolution.downsample(program, weights, src, dst, hw=self.hw, stride=self.stride,
                                        weight=self.weight, bias=self.bias, tile=tile)
        elif self.kind == "maxpool":
            tensor_ops.maxpool(program, src, dst, self.hw, tile)
        elif self.kind == "avgpool":
            pooling.emit(program, src, dst, tile=tile, partial=partial)
        elif self.kind == "matmul":
            matmul.emit(program, weights, src, dst, weight=self.weight, bias=self.bias,
                        postprocess=self.postprocess, tile=tile)
        else:
            right = tensors[self.inputs[1]] if self.kind == "add" else None
            tensor_ops.rows(program, src, dst, tile, right=right, relu=self.postprocess == "relu")


def read_manifest(directory):
    return export.read_manifest(directory, "torchvision_resnet50_v1.5", "NCHW", [3, 224, 224], 1000)


def input_geometry(manifest):
    _, height, width = manifest["input_shape"]
    return height, width * 4


def pack_sample(raw, tensor):
    import numpy as np

    if tensor["cols"] == 3:
        return export.pack_sample(raw, tensor)
    image = np.frombuffer(raw, "<f2").reshape(3, -1).T
    packed = bytearray(tensor["rows"] * tensor["pitch"])
    rows, width = tensor["rows"], tensor["cols"] // 4
    words = np.ndarray((rows, width, 4), "<f2", packed, strides=(tensor["pitch"], 8, 2))
    words[:, :, :3] = image.reshape(rows, width, 3)
    return packed


def weight_shape(node):
    if node["type"] == "linear":
        return [node["out_features"], node["in_features"]]
    return [node["out_channels"], node["in_channels"], *node["kernel_size"]]


def lower(directory, manifest, *, fuse=True):
    layers = export.ordered_layers(manifest)
    consumers = Counter(key for layer in layers for key in layer["inputs"])
    graph_input = manifest["graph_input"]
    values = {graph_input: (graph_input, (224, 224), 3)}
    stages = []
    i = 0
    while i < len(layers):
        node = layers[i]
        i += 1
        name, op = node["name"], node["type"]
        sources = [values[key] for key in node["inputs"]]
        _, hw, channels = sources[0]
        kind = op
        kernel, stride, padding = 1, 1, 0
        cols, out_hw = channels, hw
        weight = bias = postprocess = None
        if op == "flatten" and hw == (1, 1) and (node["start_dim"], node["end_dim"]) == (1, -1):
            values[name] = sources[0]
            continue
        if op in ("conv2d", "linear"):
            shape = weight_shape(node)
            cols = shape[0]
            if channels != shape[1] or (op == "linear" and hw != (1, 1)):
                raise ValueError(f"{name}: incompatible affine input")
            if op == "conv2d":
                kernel, stride, padding = (node[field][0] for field in ("kernel_size", "stride", "padding"))
                if (node["kernel_size"], node["stride"], node["padding"], node["dilation"],
                        node["groups"], node["padding_mode"]) != (
                        [kernel] * 2, [stride] * 2, [padding] * 2, [1, 1], 1, "zeros"):
                    raise ValueError(f"{name}: unsupported convolution geometry")
                out_hw = tuple((dim + 2 * padding - kernel) // stride + 1 for dim in hw)
            if (kernel, stride, padding) == (1, 1, 0):
                kind = "matmul"
            elif (kernel, stride, padding) == (1, 2, 0) and consumers[name] == 1:
                kind = "downsample"
            elif kernel == 7 and channels == 3 and sources[0][0] == graph_input:
                kind = "rgb_stem"
            else:
                kind = "spatial"
            weight = export.read_weights(directory, node, "weight", shape)
            bias = export.read_weights(directory, node, "bias", [cols])
        elif op == "max_pool2d" and (node["kernel_size"], node["stride"], node["padding"],
                                     node["dilation"], node["ceil_mode"]) == (3, 2, 1, 1, False):
            kind, kernel, stride, padding = "maxpool", 3, 2, 1
            out_hw = tuple((dim + 1) // 2 for dim in hw)
        elif op == "adaptive_avg_pool2d" and node["output_size"] == [1, 1]:
            kind, out_hw = "avgpool", (1, 1)
        elif op == "relu":
            postprocess = "relu"
        elif op != "add" or len(sources) != 2 or sources[1][1:] != (hw, channels):
            raise ValueError(f"{name}: unsupported operation {op}")
        names = [name]
        if fuse and op in ("conv2d", "add") and consumers[name] == 1 and i < len(layers):
            following = layers[i]
            if following["type"] == "relu" and following["inputs"] == [name]:
                names.append(following["name"])
                postprocess = "relu"
                if kind == "downsample":
                    kind = "spatial"
                i += 1
        output = names[-1]
        stages.append(Stage(output, names, [src for src, _, _ in sources], math.prod(out_hw), cols,
                            kind, hw, kernel, stride, padding, weight, bias, postprocess))
        for alias in names:
            values[alias] = output, out_hw, cols
    return stages


def reference_checkpoints(directory, manifest, raw):
    import numpy as np

    values = {manifest["graph_input"]: np.frombuffer(raw, "<f2").reshape(3, 224, 224).transpose(1, 2, 0)}
    consumers = Counter(key for node in manifest["layers"] for key in node["inputs"])
    checkpoints = {}
    for node in manifest["layers"]:
        name, kind = node["name"], node["type"]
        operands = [values[key] for key in node["inputs"]]
        src = operands[0]
        if kind == "conv2d":
            shape = weight_shape(node)
            out, channels, kernel, _ = shape
            weight = np.frombuffer(export.read_weights(directory, node, "weight", shape), "<f2").astype(np.float32)
            bias = np.frombuffer(export.read_weights(directory, node, "bias", [out]), "<f2")
            pad, stride = node["padding"][0], node["stride"][0]
            if kernel == 1:
                windows = src[::stride, ::stride].astype(np.float32)
            else:
                padded = np.pad(src, ((pad, pad), (pad, pad), (0, 0)))
                windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel), axis=(0, 1))
                windows = windows[::stride, ::stride]
                windows = windows.reshape(*windows.shape[:2], -1).astype(np.float32)
            value = (windows @ weight.reshape(out, channels * kernel * kernel).T + bias).astype("<f2")
        elif kind == "max_pool2d":
            padded = np.pad(src, ((1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))[::2, ::2]
            value = windows.max(axis=(-2, -1))
        elif kind == "relu":
            value = np.maximum(src, np.float16(0))
        elif kind == "add":
            value = src + operands[1]
        elif kind == "adaptive_avg_pool2d":
            value = src.mean(axis=(0, 1), dtype=np.float32).astype("<f2")
        else:
            raise ValueError(f"{name}: unsupported reference operation {kind}")
        if name in CHECKPOINTS:
            checkpoints[name] = value.reshape(-1, value.shape[-1])
        if name == "avgpool":
            break
        values[name] = value
        for key in node["inputs"]:
            consumers[key] -= 1
            if not consumers[key]:
                del values[key]
    return checkpoints
