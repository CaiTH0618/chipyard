"""Adapter for the folded TorchVision MobileNetV2 1.0x224 export."""
from collections import Counter
from dataclasses import dataclass, replace

from ..backend.kernels import convolution, expand_depthwise, matmul, pooling
from ..backend.tiling import partition
from . import export

SEGMENT_CUTS = ("features_2_conv_2", "add_2", "add_7")
CHECKPOINTS = {"features_0_2", "features_1_conv_0_2", "features_2_conv_1_2", "add", "adaptive_avg_pool2d"}

# The first residual has a wider range and includes rounding differences from
# both branches of the independently evaluated prefix.
CHECKPOINT_MAX_ERRORS = {"add": 0.25}


@dataclass
class Stage:
    name: str
    nodes: list
    src: str
    rows: int
    cols: int
    kernel: str
    hw: tuple
    stride: int = 1
    weight: bytes | None = None
    bias: bytes | None = None
    postprocess: str | None = None
    residual: str | None = None
    expand: tuple | None = None

    @property
    def inputs(self):
        return [self.src] + ([self.residual] if self.residual is not None else [])

    @property
    def reduction(self):
        return "avg" if self.postprocess == "relu_avg" or self.kernel == "pool" else None

    def tiles(self, target, cores):
        spatial = self.kernel in ("spatial", "depthwise", "expand_depthwise")
        row_grain = (self.hw[1] + self.stride - 1) // self.stride if spatial else matmul.ROW_TILE
        return partition(self.rows, self.cols, cores, row_grain=row_grain,
                         col_grain=target.dma_beat // 2, prefer_columns=self.kernel in ("depthwise", "expand_depthwise", "pool"))

    def emit(self, program, append_weights, tensors, destination, tile, *, partial=False):
        src = tensors[self.src]
        if self.kernel == "pool":
            pooling.emit(program, src, destination, tile=tile, partial=partial)
        elif self.kernel == "expand_depthwise":
            expand_depthwise.emit(program, append_weights, src, destination, hw=self.hw, stride=self.stride,
                                  expand=self.expand, depthwise=(self.weight, self.bias), tile=tile)
        elif self.kernel in ("spatial", "depthwise"):
            convolution.emit(program, append_weights, src, destination, hw=self.hw, stride=self.stride,
                             depthwise=self.kernel == "depthwise", weight=self.weight, bias=self.bias,
                             postprocess=self.postprocess, tile=tile)
        else:
            matmul.emit(program, append_weights, src, destination, postprocess="relu_avg_partial" if partial else self.postprocess,
                        weight=self.weight, bias=self.bias, residual=tensors.get(self.residual), tile=tile)


def read_manifest(directory):
    return export.read_manifest(directory, "torchvision_mobilenet_v2", "NCHW", [3, 224, 224], 1000)


def input_geometry(manifest):
    channels, h, w = manifest["input_shape"]
    return h * w, channels


def weight_shape(node):
    if node["type"] == "linear":
        return [node["out_features"], node["in_features"]]
    return [node["out_channels"], node["in_channels"] // node["groups"], *node["kernel_size"]]


def lower(directory, manifest, *, fuse=True):
    layers = manifest["layers"]
    names = [node["name"] for node in layers]
    if (names != manifest["forward_order"] or len(set(names)) != len(names)
            or manifest["graph_input"] in names or manifest["graph_output"] not in names):
        raise ValueError("invalid MobileNetV2 graph order")
    consumers = Counter(src for node in layers for src in node["inputs"])
    consumers[manifest["graph_output"]] += 1
    state = {manifest["graph_input"]: (manifest["graph_input"], (224, 224), 3)}
    stages = []
    i = 0
    while i < len(layers):
        node = layers[i]
        i += 1
        name, kind = node["name"], node["type"]
        input_name, = node["inputs"]
        src, hw, channels = state[input_name]
        if kind == "flatten":
            if hw != (1, 1) or (node["start_dim"], node["end_dim"]) != (1, -1):
                raise ValueError(f"{name}: unsupported flatten")
            state[name] = state[input_name]
            continue
        original_hw = hw
        nodes = [name]
        stride = 1
        weight = bias = postprocess = residual = None
        if kind == "adaptive_avg_pool2d" and node["output_size"] == [1, 1]:
            kernel, hw, cols = "pool", (1, 1), channels
        elif kind == "linear" or kind == "conv2d":
            if kind == "linear":
                if hw != (1, 1) or channels != node["in_features"]:
                    raise ValueError(f"{name}: incompatible linear input")
                cols, kernel = node["out_features"], "matmul"
            else:
                cols, groups = node["out_channels"], node["groups"]
                stride = node["stride"][0]
                if (node["in_channels"] != channels or node["padding_mode"] != "zeros"
                        or node["stride"] != [stride, stride] or node["dilation"] != [1, 1]):
                    raise ValueError(f"{name}: unsupported convolution geometry")
                if (node["kernel_size"], node["padding"], stride, groups) == ([1, 1], [0, 0], 1, 1):
                    kernel = "matmul"
                elif node["kernel_size"] == [3, 3] and node["padding"] == [1, 1] and stride in (1, 2):
                    if groups == channels == cols:
                        kernel = "depthwise"
                    elif groups == 1 and input_name == manifest["graph_input"]:
                        kernel = "spatial"
                    else:
                        raise ValueError(f"{name}: unsupported convolution groups")
                    hw = tuple((dim + stride - 1) // stride for dim in hw)
                else:
                    raise ValueError(f"{name}: unsupported convolution geometry")
            weight = export.read_weights(directory, node, "weight", weight_shape(node))
            bias = export.read_weights(directory, node, "bias", [cols])
            if i < len(layers) and consumers[name] == 1:
                follow = layers[i]
                if follow["type"] == "relu6" and follow["inputs"] == [name]:
                    if (follow["min_value"], follow["max_value"]) != (0, 6):
                        raise ValueError(f"{follow['name']}: unsupported clamp")
                    postprocess = "relu6"
                elif follow["type"] == "add" and name in follow["inputs"] and kernel == "matmul":
                    skip, = (key for key in follow["inputs"] if key != name)
                    residual, skip_hw, skip_cols = state[skip]
                    if (skip_hw, skip_cols) != (hw, cols):
                        raise ValueError(f"{follow['name']}: incompatible residual")
                    postprocess = "add"
                if postprocess:
                    name = follow["name"]
                    nodes.append(name)
                    i += 1
        else:
            raise ValueError(f"{name}: unsupported operation {kind}")
        state[name] = (name, hw, cols)
        stages.append(Stage(name, nodes, src, hw[0] * hw[1], cols, kernel, original_hw, stride,
                            weight, bias, postprocess, residual))
    if state[manifest["graph_output"]][1:] != ((1, 1), 1000):
        raise ValueError("unexpected MobileNetV2 output")
    return fuse_neighbors(stages, consumers) if fuse else stages


def fuse_neighbors(stages, consumers):
    fused = []
    for stage in stages:
        prior = fused[-1] if fused else None
        if (prior is not None and stage.src == prior.name and consumers[prior.name] == 1
                and prior.kernel == "matmul" and prior.postprocess == "relu6"):
            if stage.kernel == "pool":
                fused[-1] = replace(prior, name=stage.name, nodes=prior.nodes + stage.nodes,
                                    rows=1, postprocess="relu_avg")
                continue
            # The narrow source and large expansion make the first strided
            # inverted residual block a good on-chip halo candidate.
            if (stage.kernel == "depthwise" and stage.postprocess == "relu6"
                    and stage.stride == 2 and prior.cols == 96 and prior.hw == (112, 112)):
                fused[-1] = replace(stage, src=prior.src, nodes=prior.nodes + stage.nodes,
                                    kernel="expand_depthwise", expand=(prior.weight, prior.bias))
                continue
        fused.append(stage)
    return fused


def reference_checkpoints(directory, manifest, raw):
    """Evaluate the source graph independently of compiled layouts and fusion."""
    import numpy as np

    x = np.frombuffer(raw, dtype="<f2").reshape(3, 224, 224).transpose(1, 2, 0)
    values = {manifest["graph_input"]: x}
    checkpoints = {}
    for node in manifest["layers"]:
        name, kind = node["name"], node["type"]
        operands = [values[key] for key in node["inputs"]]
        src = operands[0]
        if kind in ("conv2d", "linear"):
            shape = weight_shape(node)
            weight = np.frombuffer(export.read_weights(directory, node, "weight", shape),
                                   dtype="<f2").reshape(shape).astype(np.float32)
            bias = np.frombuffer(export.read_weights(directory, node, "bias", [shape[0]]), dtype="<f2")
            if kind == "linear" or node["kernel_size"] == [1, 1]:
                acc = src.astype(np.float32) @ weight.reshape(shape[0], shape[1]).T
            else:
                padded = np.pad(src.astype(np.float32), ((1, 1), (1, 1), (0, 0)))
                stride = node["stride"][0]
                windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))[::stride, ::stride]
                if node["groups"] > 1:
                    acc = np.einsum("hwcij,cij->hwc", windows, weight[:, 0])
                else:
                    acc = windows.reshape(*windows.shape[:2], -1) @ weight.reshape(shape[0], -1).T
            value = (acc + bias).astype("<f2")
        elif kind == "relu6":
            value = np.clip(src, np.float16(0), np.float16(6))
        elif kind == "add":
            value = src + operands[1]
        elif kind == "adaptive_avg_pool2d":
            value = src.mean(axis=(0, 1), dtype=np.float32, keepdims=True).astype("<f2")
        elif kind == "flatten":
            value = src.reshape(1, -1)
        else:
            raise ValueError(f"{name}: unsupported reference operation {kind}")
        if name in CHECKPOINTS:
            checkpoints[name] = value.reshape(-1, value.shape[-1])
        values[name] = value
    return checkpoints
