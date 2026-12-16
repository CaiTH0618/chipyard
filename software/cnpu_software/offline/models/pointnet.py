"""Adapter for the folded FP16 two-T-Net PointNet export."""
from collections import Counter
from dataclasses import dataclass

from ..backend.kernels import matmul
from ..backend.tiling import partition
from . import export

SEGMENT_CUTS = ("bmm", "bmm_1", "amax_2")
SERVE_CUTS = SEGMENT_CUTS[:2]
CHECKPOINTS = {"bmm", "bmm_1", "amax", "amax_1", "amax_2"}


@dataclass
class Stage:
    name: str
    nodes: list
    src: str
    rows: int
    cols: int
    postprocess: str | None = None
    weight: bytes | None = None
    bias: bytes | None = None
    transform: str | None = None

    @property
    def inputs(self):
        return [self.src] + ([self.transform] if self.transform else [])

    @property
    def reduction(self):
        return "max" if self.postprocess == "relu_max" else None

    def tiles(self, target, cores):
        return partition(self.rows, self.cols, cores, row_grain=matmul.ROW_TILE,
                         col_grain=target.dma_beat // 2, prefer_columns=self.rows == 1)

    def emit(self, program, append_weights, tensors, destination, tile):
        matmul.emit(program, append_weights, tensors[self.src], destination, postprocess=self.postprocess,
                    weight=self.weight, bias=self.bias, transform=tensors.get(self.transform), tile=tile)


def input_geometry(manifest):
    channels, rows = manifest["input_shape"]
    return rows, channels


def read_manifest(directory):
    return export.read_manifest(directory, "pointnet_cls_two_tnets", "BCN", [3, 1024], 40)


def lower(directory, model, *, fuse=True):
    graph = model["layers"]
    names = [node["name"] for node in graph]
    if (names != model["forward_order"] or len(set(names)) != len(names)
            or model["graph_input"] in names or model["graph_output"] not in names):
        raise ValueError("invalid PointNet graph order")
    consumers = Counter(src for node in graph for src in node["inputs"])
    consumers[model["graph_output"]] += 1
    tensors = {model["graph_input"]: (1024, 3)}
    views = {}
    stages = []

    def fuse(src, index, kind):
        return (index < len(graph) and consumers[src] == 1
                and graph[index]["inputs"] == [src] and graph[index]["type"] == kind)

    i = 0
    while i < len(graph):
        node = graph[i]
        i += 1
        name, kind, inputs = node["name"], node["type"], node["inputs"]
        if kind == "unflatten":
            src, = inputs
            size = node["sizes"][0]
            if (size not in (3, 64) or node["sizes"] != [size, size] or node["dim"] != 1
                    or tensors[src] != (1, size * size)):
                raise ValueError(f"{name}: invalid transform shape")
            views[name] = src, size
            continue
        if kind == "bmm":
            view, src = inputs
            transform, size = views[view]
            rows, cols = tensors[src]
            if cols != size:
                raise ValueError(f"{name}: incompatible transform")
            stage = Stage(name, [name], src, rows, cols, transform=transform)
        elif kind in ("linear", "conv1d"):
            src, = inputs
            rows, k = tensors[src]
            if kind == "linear":
                if rows != 1 or node["in_features"] != k:
                    raise ValueError(f"{name}: invalid Linear shape")
                cols = node["out_features"]
                shape = [cols, k]
            else:
                geometry = tuple(node[field] for field in ("kernel_size", "stride", "padding", "dilation", "groups"))
                if node["in_channels"] != k or geometry != ([1], [1], [0], [1], 1):
                    raise ValueError(f"{name}: unsupported Conv1d")
                cols = node["out_channels"]
                shape = [cols, k, 1]
            nodes = [name]
            postprocess = None
            if fuse(name, i, "relu"):
                name = graph[i]["name"]
                nodes.append(name)
                i += 1
                postprocess = "relu"
                if fuse(name, i, "reduce_max"):
                    pool = graph[i]
                    if pool["dim"] != 2 or pool["keepdim"]:
                        raise ValueError(f"{pool['name']}: unsupported reduction")
                    name = pool["name"]
                    nodes.append(name)
                    i += 1
                    rows = 1
                    postprocess = "relu_max"
            stage = Stage(name, nodes, src, rows, cols, postprocess,
                          export.read_weights(directory, node, "weight", shape),
                          export.read_weights(directory, node, "bias", [cols]))
        else:
            raise ValueError(f"{name}: unsupported operation {kind}")
        tensors[name] = stage.rows, stage.cols
        stages.append(stage)
    if tensors[model["graph_output"]] != (1, 40) or len(stages) != 22:
        raise ValueError("unexpected PointNet topology")
    return stages


def reference_checkpoints(directory, manifest, raw):
    """Evaluate selected tensors independently of compiler layout and fusion."""
    import numpy as np

    values = {manifest["graph_input"]: np.frombuffer(raw, dtype="<f2").reshape(3, 1024).T}
    checkpoints = {}
    for node in manifest["layers"]:
        name, kind = node["name"], node["type"]
        operands = [values[src] for src in node["inputs"]]
        if kind in ("conv1d", "linear"):
            src, = operands
            out = node.get("out_channels", node.get("out_features"))
            shape = [out, src.shape[1]]
            if kind == "conv1d":
                shape.append(1)
            w = np.frombuffer(export.read_weights(directory, node, "weight", shape), dtype="<f2").reshape(out, -1)
            b = np.frombuffer(export.read_weights(directory, node, "bias", [out]), dtype="<f2")
            value = (src.astype(np.float32) @ w.astype(np.float32).T + b).astype("<f2")
        elif kind == "relu":
            value = np.maximum(operands[0], np.float16(0))
        elif kind == "reduce_max":
            value = operands[0].max(axis=0, keepdims=True)
        elif kind == "unflatten":
            value = operands[0].reshape(node["sizes"])
        elif kind == "bmm":
            transform, src = operands
            value = (src.astype(np.float32) @ transform.astype(np.float32).T).astype("<f2")
        else:
            raise ValueError(f"{name}: unsupported reference operation {kind}")
        if kind in ("bmm", "reduce_max"):
            checkpoints[name] = value
        values[name] = value
    return checkpoints
