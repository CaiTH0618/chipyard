"""Lower the TorchVision ViT-B/16 export to Quad CNPU segments."""
from collections import Counter
from dataclasses import dataclass, replace
import math

from ..backend.kernels import attention, feed_forward, matmul, tensor_ops
from ..backend.program import WEIGHTS
from ..backend.tiling import partition
from . import export

TOKENS, HIDDEN, HEADS, HEAD_DIM = 197, 768, 12, 64
SEGMENT_CUTS = tuple(f"add_{2 * layer + 1}" for layer in range(12))
SERVE_CUTS = ("add", *(f"add_{i}" for i in range(1, 23)))
FIRST_ATTENTION = "encoder_layers_encoder_layer_0_self_attention_attn"
CHECKPOINTS = {"conv_proj", "encoder_pos_embedding", FIRST_ATTENTION, "add_1", "encoder_ln"}


@dataclass
class Stage:
    name: str
    nodes: list
    inputs: list
    rows: int
    cols: int
    kind: str
    parameters: tuple = ()
    postprocess = None
    reduction = None

    @property
    def temporary_cols(self):
        return self.cols * 2 if self.kind == "mlp" else 0

    def tiles(self, target, cores):
        grain = target.dma_beat // 2
        if self.kind in ("positions", "layer_norm", "mlp"):
            grain = self.cols
        elif self.kind == "scaled_dot_product_attention":
            grain = HEAD_DIM
        return partition(self.rows, self.cols, cores, row_grain=matmul.ROW_TILE,
                         col_grain=grain, prefer_columns=self.kind == "scaled_dot_product_attention")

    def emit(self, program, weights, tensors, dst, tile):
        src = tensors[self.inputs[0]]
        if self.kind in ("linear", "conv2d"):
            weight, bias = self.parameters
            matmul.emit(program, weights, src, dst, weight=weight, bias=bias, tile=tile)
        elif self.kind == "mlp":
            up, down = self.parameters
            feed_forward.emit(program, weights, src, dst, tensors[self.name + ".partial"], tile, up=up, down=down)
        elif self.kind == "positions":
            self.positions(program, weights, src, dst, tile)
        elif self.kind == "layer_norm":
            tensor_ops.normalize(program, weights, src, dst, tile, *self.parameters)
        elif self.kind == "scaled_dot_product_attention":
            attention.emit(program, weights, *(tensors[name] for name in self.inputs), dst, tile, head_dim=HEAD_DIM)
        elif self.kind == "gelu":
            table = feed_forward.gelu_table(program.target.dma_beat)
            tensor_ops.rows(program, src, dst, tile, lut=(weights(table), table))
        else:
            tensor_ops.rows(program, src, dst, tile, right=tensors[self.inputs[1]])

    def positions(self, program, weights, src, dst, tile):
        cls, pos = self.parameters
        pitch = dst.pitch(program.target)
        offset = weights(pos)
        ticket = 0
        if tile.row_start == 0:
            token = matmul.Tensor(1, HIDDEN, WEIGHTS, weights(cls))
            cls_pos = matmul.Tensor(1, HIDDEN, WEIGHTS, offset)
            ticket = tensor_ops.rows(program, token, dst, replace(tile, row_stop=1), right=cls_pos)
        if tile.row_stop > 1:
            patches = replace(tile, row_start=max(0, tile.row_start - 1), row_stop=tile.row_stop - 1)
            patch_pos = matmul.Tensor(TOKENS - 1, HIDDEN, WEIGHTS, offset + pitch)
            tensor_ops.rows(program, src, replace(dst, offset=dst.offset + pitch), patches,
                            right=patch_pos, previous=ticket)


def read_manifest(directory):
    manifest = export.read_manifest(directory, "torchvision_vit_b_16", "NCHW", [3, 224, 224], 1000)
    spec = manifest["vit"]
    fields = ("num_tokens", "hidden_dim", "num_heads", "head_dim", "num_layers", "mlp_dim", "attention_scale")
    if tuple(spec[key] for key in fields) != (TOKENS, HIDDEN, HEADS, HEAD_DIM, 12, 3072, 0.125):
        raise ValueError("unsupported ViT-B/16 geometry")
    return manifest


def input_geometry(manifest):
    return 196, 768


def patch_rows(raw):
    import numpy as np

    return np.frombuffer(raw, "<f2").reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768)


def pack_sample(raw, tensor):
    import numpy as np

    packed = bytearray(tensor["rows"] * tensor["pitch"])
    words = np.ndarray((tensor["rows"], tensor["cols"]), "<f2", packed, strides=(tensor["pitch"], 2))
    words[:] = patch_rows(raw)
    return packed


def weight_shape(node):
    return [HIDDEN, 3, 16, 16] if node["type"] == "conv2d" else [node["out_features"], node["in_features"]]


def lower(directory, manifest, *, fuse=True):
    graph_input = manifest["graph_input"]
    values = {graph_input: (graph_input, *input_geometry(manifest))}
    layers = export.ordered_layers(manifest)
    consumers = Counter(key for node in layers for key in node["inputs"])
    cls_norms = {node["inputs"][0] for node in layers if node["type"] == "select_token"
                 and (node["dim"], node["index"]) == (1, 0) and consumers[node["inputs"][0]] == 1}
    cls = None
    stages = []
    for node in layers:
        name, kind = node["name"], node["type"]
        inputs = [values[key] for key in node["inputs"]]
        _, rows, cols = inputs[0]
        params = ()
        if kind in ("flatten", "transpose", "prepend_cls_token", "select_token"):
            if kind == "prepend_cls_token":
                if node["cls_token_index"] != 0:
                    raise ValueError(f"{name}: expected CLS token at the first position")
                cls = export.read_weights(directory, node, "class_token", [1, 1, HIDDEN])
            elif kind == "select_token":
                if (node["dim"], node["index"]) != (1, 0):
                    raise ValueError(f"{name}: expected CLS token")
                rows = 1
            values[name] = inputs[0][0], rows, cols
            continue
        if kind in ("conv2d", "linear"):
            shape = weight_shape(node)
            if math.prod(shape[1:]) != cols:
                raise ValueError(f"{name}: incompatible projection")
            if kind == "conv2d" and (node["kernel_size"], node["stride"], node["padding"], node["dilation"],
                                     node["groups"], node["in_channels"], node["out_channels"]) != (
                                        [16, 16], [16, 16], [0, 0], [1, 1], 1, 3, HIDDEN):
                raise ValueError(f"{name}: unsupported patch projection")
            cols = shape[0]
            params = tuple(export.read_weights(directory, node, key, dims)
                           for key, dims in (("weight", shape), ("bias", [cols])))
        elif kind == "add_pos_embedding":
            if cls is None:
                raise ValueError(f"{name}: missing class token")
            kind, rows = "positions", TOKENS
            params = cls, export.read_weights(directory, node, "pos_embedding", [1, TOKENS, HIDDEN])
        elif kind == "layer_norm":
            if node["normalized_shape"] != [cols]:
                raise ValueError(f"{name}: incompatible normalization")
            params = (*(export.read_weights(directory, node, key, [cols]) for key in ("weight", "bias")), node["eps"])
            if name in cls_norms:
                # The following CLS selection only consumes the first row.
                rows = 1
        elif kind == "scaled_dot_product_attention":
            if (len(inputs) != 3 or any(spec[1:] != (TOKENS, HIDDEN) for spec in inputs)
                    or (node["num_heads"], node["head_dim"], node["scale"], node["causal"]) != (HEADS, HEAD_DIM, 0.125, False)):
                raise ValueError(f"{name}: unsupported attention geometry")
        elif kind == "gelu" and node["approximate"] == "none":
            pass
        elif kind != "add" or len(inputs) != 2 or inputs[1][1:] != (rows, cols):
            raise ValueError(f"{name}: unsupported operation {kind}")
        stage = Stage(name, [name], [key for key, _, _ in inputs], rows, cols, kind, params)
        if fuse and kind == "linear" and len(stages) >= 2:
            up, gelu = stages[-2:]
            if (up.kind == "linear" and gelu.kind == "gelu" and gelu.inputs == [up.name]
                    and stage.inputs == [gelu.name] and consumers[up.name] == consumers[gelu.name] == 1
                    and up.name not in CHECKPOINTS and gelu.name not in CHECKPOINTS
                    and cols == HIDDEN and up.cols == 3072):
                stage = replace(stage, nodes=up.nodes + gelu.nodes + stage.nodes, inputs=up.inputs,
                                kind="mlp", parameters=(up.parameters, params))
                del stages[-2:]
        stages.append(stage)
        values[name] = name, rows, cols
    return stages


def reference_checkpoints(directory, manifest, raw):
    import numpy as np

    def parameters(layer, key):
        record = layer["parameters"][key]
        return np.frombuffer(export.read_weights(directory, layer, key, record["shape"]),
                             "<f2").reshape(record["shape"])

    # This path evaluates the exported graph with NumPy and a direct softmax.
    image = np.frombuffer(raw, "<f2").reshape(3, 224, 224)
    patches = np.stack([image[:, y:y + 16, x:x + 16].ravel()
                        for y in range(0, 224, 16) for x in range(0, 224, 16)])
    values = {manifest["graph_input"]: patches}
    consumers = Counter(key for node in manifest["layers"] for key in node["inputs"])
    checkpoints = {}
    for node in manifest["layers"]:
        name, kind = node["name"], node["type"]
        operands = [values[key] for key in node["inputs"]]
        src = operands[0]
        if kind in ("conv2d", "linear"):
            bias = parameters(node, "bias")
            value = (src.astype(np.float32) @ parameters(node, "weight").reshape(bias.size, -1).astype(np.float32).T
                     + bias).astype("<f2")
        elif kind in ("flatten", "transpose"):
            value = src
        elif kind == "prepend_cls_token":
            value = np.concatenate((parameters(node, "class_token").reshape(1, HIDDEN), src))
        elif kind == "select_token":
            value = src[:1]
        elif kind == "add_pos_embedding":
            value = src + parameters(node, "pos_embedding").reshape(TOKENS, HIDDEN)
        elif kind == "layer_norm":
            f32 = src.astype(np.float32)
            centered = f32 - f32.mean(axis=1, keepdims=True)
            scale = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True) + node["eps"])
            value = (centered / scale * parameters(node, "weight") + parameters(node, "bias")).astype("<f2")
        elif kind == "scaled_dot_product_attention":
            q, k, v = [tensor.reshape(TOKENS, HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
                       for tensor in operands]
            scores = (q @ k.transpose(0, 2, 1)) * node["scale"]
            prob = np.exp(scores - scores.max(axis=2, keepdims=True))
            prob /= prob.sum(axis=2, keepdims=True)
            value = (prob @ v).transpose(1, 0, 2).reshape(TOKENS, HIDDEN).astype("<f2")
        elif kind == "gelu":
            lookup = np.fromiter((0.5 * x * math.erfc(-x / math.sqrt(2)) for x in src.flat),
                                 dtype="<f2", count=src.size)
            value = lookup.reshape(src.shape)
        elif kind == "add":
            value = src + operands[1]
        else:
            raise ValueError(f"{name}: unsupported reference operation {kind}")
        if name in CHECKPOINTS:
            checkpoints[name] = value[:1] if name == "encoder_ln" else value
        values[name] = value
        for key in node["inputs"]:
            consumers[key] -= 1
            if not consumers[key]:
                del values[key]
    return checkpoints
