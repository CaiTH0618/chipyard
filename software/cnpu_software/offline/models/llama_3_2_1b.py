"""Llama 3.2 1B Base prefill on the Quad CNPU."""

from dataclasses import dataclass, replace
import hashlib
import math

import numpy as np

from ..backend.kernels import attention, feed_forward, rotary, streamed_matmul, tensor_ops
from ..backend.tiling import partition
from . import export

TOKENS, HIDDEN, HEAD_DIM, HEADS, KV_HEADS = 32, 2048, 64, 32, 8
LAYERS, INTERMEDIATE, VOCAB = 16, 8192, 128256
SEGMENT_CUTS = tuple(f"layer_{index}_feed_forward_residual" for index in range(LAYERS))
ATTENTION_CUTS = tuple(f"layer_{index}_attention_residual" for index in range(LAYERS))
CACHE_TOKENS = 2048
CACHE_PITCH = 2 * KV_HEADS * HEAD_DIM
CHECKPOINTS = {"layer_0_attention_output", "layer_0_feed_forward_output", "final_norm"}


@dataclass(frozen=True)
class Window:
    prefix: int
    rows: int
    emit_logits: bool = True

    def __post_init__(self):
        if self.prefix < 0 or not 0 < self.rows <= TOKENS or self.prefix + self.rows > CACHE_TOKENS:
            raise ValueError("Llama window exceeds its context or prefill tile limit")

    def cache(self, layers):
        span = CACHE_TOKENS * CACHE_PITCH
        return {f"layer_{i}_{name}": (2 * i + j) * span
                for i in range(layers) for j, name in enumerate(("k_rotary", "v"))}


@dataclass
class Stage:
    name: str
    nodes: list
    inputs: list
    rows: int
    cols: int
    kind: str
    params: tuple = ()

    @property
    def reuse_input_storage(self):
        return self.kind == "swiglu"

    @property
    def reuse_output_rows(self):
        return self.kind in ("rms_norm", "swiglu")

    def tiles(self, target, cores):
        grain = {"rms_norm": self.cols, "rotary_embedding": HEAD_DIM,
                 "scaled_dot_product_attention": HEAD_DIM * (HEADS // KV_HEADS)}.get(self.kind, target.dma_beat // 2)
        panel = streamed_matmul.SHAPED_WEIGHT_PANEL
        if target.shaped and self.kind == "linear" and self.cols % panel == 0:
            grain = panel
        return partition(self.rows, self.cols, cores, row_grain=(1 if self.kind == "rms_norm" else 32),
                         col_grain=grain, prefer_columns=self.kind == "scaled_dot_product_attention")

    def emit(self, program, weights, tensors, dst, tile):
        src, *other = (tensors[name] for name in self.inputs)
        if self.kind == "linear":
            streamed_matmul.emit(program, weights, src, dst, tile, self.params[0])
        elif self.kind == "rms_norm":
            gamma, epsilon, last = self.params
            if last:
                src = replace(src, rows=1, offset=src.offset + (src.rows - 1) * src.pitch(program.target))
            tensor_ops.normalize(program, weights, src, dst, tile, gamma, None, epsilon, center=False)
        elif self.kind == "rotary_embedding":
            rotary.emit(program, weights, src, dst, tile, head_dim=HEAD_DIM, coefficients=self.params[0])
        elif self.kind == "scaled_dot_product_attention":
            prefix, = self.params
            keys, values = [replace(tensor, rows=tensor.rows + prefix, offset=tensor.offset - prefix * CACHE_PITCH)
                            for tensor in other]
            attention.causal_grouped(program, weights, src, keys, values, dst, tile, head_dim=HEAD_DIM,
                                     group_size=HEADS // KV_HEADS, prefix=prefix)
        elif self.kind == "swiglu":
            feed_forward.swiglu(program, weights, src, other[0], dst, tile)
        else:
            tensor_ops.rows(program, src, dst, tile, right=other[0])


def read_manifest(directory):
    manifest = export.read_manifest(directory, "meta_llama_3_2_1b", "SH", [TOKENS, HIDDEN], VOCAB)
    meta = manifest["llama"]
    expected = {"num_tokens": TOKENS, "hidden_dim": HIDDEN, "num_layers": LAYERS,
                "num_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
                "mlp_dim": INTERMEDIATE, "tie_word_embeddings": True, "rotary_layout": "split_half",
                "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
                "rope_scaling": {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                 "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}
    if any(meta.get(name) != value for name, value in expected.items()):
        raise ValueError("unsupported Llama geometry")
    return manifest


def input_geometry(manifest):
    return TOKENS, HIDDEN


def pack_sample(raw, tensor):
    src = np.frombuffer(raw, "<u2").reshape(tensor["rows"], tensor["cols"])
    packed = np.zeros((tensor["rows"], tensor["pitch"] // 2), dtype="<u2")
    packed[:, :tensor["cols"]] = src
    return packed.tobytes()


def weight(directory, node, shape):
    item = node["parameters"]["weight"]
    filename = item["file"]
    if (item["shape"] != list(shape) or item["dtype"] != "float16" or item["bytes"] != 2 * math.prod(shape)
            or "/" in filename or "\\" in filename or filename in (".", "..")):
        raise ValueError(f"{node['name']}: invalid weight metadata")
    path = directory / filename
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"{node['name']}: invalid weight bytes")
    values = np.memmap(path, "<f2", "r", shape=shape)
    if hashlib.sha256(values).hexdigest() != item["sha256"]:
        raise ValueError(f"{node['name']}: weight checksum mismatch")
    return values


def lower(directory, manifest, *, fuse=True, validation_layers=None, window=None):
    if validation_layers not in (None, 1):
        raise ValueError("Llama Validator supports exactly one Transformer layer")
    layers = export.ordered_layers(manifest)
    config = manifest["llama"]
    prefix, tokens = (window.prefix, window.rows) if window else (0, TOKENS)
    coefficients = rotary.tables(HEAD_DIM, range(prefix, prefix + tokens), config["rope_theta"], config["rope_scaling"])
    output = manifest["graph_output"]
    dims = {manifest["graph_input"]: (tokens, HIDDEN)}
    stages = []
    for node in layers:
        name, kind = node["name"], node["type"]
        if validation_layers == 1 and name.startswith("layer_") and not name.startswith("layer_0_"):
            continue
        inputs = list(node["inputs"])
        if validation_layers == 1 and name == "last_token":
            inputs = [SEGMENT_CUTS[0]]
        if kind == "select_token":
            if name != "last_token" or node["index"] != TOKENS - 1:
                raise ValueError("unsupported Llama position selection")
            continue
        last = inputs == ["last_token"]
        if window and not window.emit_logits and (last or name == output):
            continue
        if last:
            inputs = [SEGMENT_CUTS[0 if validation_layers == 1 else -1]]
        rows, cols = dims[inputs[0]]
        params = ()
        if kind == "linear":
            if node["in_features"] != cols or node["bias"] or len(inputs) != 1:
                raise ValueError(f"{name}: invalid projection")
            out = node["out_features"]
            params = (streamed_matmul.PackedWeight(weight(directory, node, (out, cols))),)
            cols = out
        elif kind == "rms_norm":
            if node["normalized_shape"] != [HIDDEN] or cols != HIDDEN or len(inputs) != 1:
                raise ValueError(f"{name}: invalid RMSNorm")
            params = weight(directory, node, (cols,)).tobytes(), node["eps"], last
            if last:
                rows = 1
        elif kind == "rotary_embedding":
            if node["head_dim"] != HEAD_DIM or cols != node["num_heads"] * HEAD_DIM:
                raise ValueError(f"{name}: invalid rotary geometry")
            params = (coefficients,)
        elif kind == "scaled_dot_product_attention":
            if (cols != HIDDEN or [dims[key] for key in inputs[1:]] != [(rows, KV_HEADS * HEAD_DIM)] * 2
                    or not node["causal"] or node["num_heads"] != HEADS or node["num_key_value_heads"] != KV_HEADS):
                raise ValueError(f"{name}: invalid grouped attention")
            params = (prefix,)
        elif kind not in ("add", "swiglu") or len(inputs) != 2 or dims[inputs[1]] != (rows, cols):
            raise ValueError(f"{name}: unsupported Llama stage")
        stages.append(Stage(name, [name], inputs, rows, cols, kind, params))
        dims[name] = rows, cols
    if (window is None or window.emit_logits) and dims.get(output) != (1, VOCAB):
        raise ValueError("Llama must produce one full vocabulary row")
    return stages


def sample_checkpoints(directory, manifest, sample):
    checks = {}
    for name, record in manifest["reference_checkpoints"].items():
        shape = record["shape"][1:]
        size = 2 * math.prod(shape)
        with (directory / record["file"]).open("rb") as stream:
            stream.seek(sample * size)
            data = stream.read(size)
        checks[name] = np.frombuffer(data, "<f2").reshape(shape)
    return checks


def validator_reference(directory, manifest, raw):
    """Independent NumPy evaluation of layer 0, final RMSNorm and vocabulary head."""
    nodes = {node["name"]: node for node in manifest["layers"]}
    spec = manifest["llama"]

    def linear(name, source):
        node = nodes[name]
        matrix = weight(directory, node, (node["out_features"], node["in_features"]))
        return np.concatenate([(source.astype(np.float32) @ matrix[i:i + 4096].astype(np.float32).T)
                               .astype("<f2") for i in range(0, len(matrix), 4096)], axis=-1)

    def norm(name, source):
        square = source.astype(np.float32)
        node = nodes[name]
        gamma = weight(directory, node, (HIDDEN,))
        return (square / np.sqrt((square * square).mean(-1, keepdims=True) + node["eps"]) * gamma).astype("<f2")

    x = np.frombuffer(raw, "<f2").reshape(-1, HIDDEN)
    tokens = len(x)
    a = norm("layer_0_attention_norm", x)
    q = linear("layer_0_q", a).reshape(tokens, HEADS, HEAD_DIM)
    k = linear("layer_0_k", a).reshape(tokens, KV_HEADS, HEAD_DIM)
    v = linear("layer_0_v", a).reshape(tokens, KV_HEADS, HEAD_DIM)
    data = rotary.tables(HEAD_DIM, range(tokens), spec["rope_theta"], spec["rope_scaling"])
    cosine, sine = np.split(np.frombuffer(data, "<f4").reshape(tokens, 1, HEAD_DIM), 2, axis=-1)

    def rotate(rows):
        left, right = np.split(rows.astype(np.float32), 2, axis=-1)
        return np.concatenate((left * cosine - right * sine, right * cosine + left * sine), -1).astype("<f2")

    q = rotate(q).transpose(1, 0, 2).astype(np.float32)
    k = rotate(k).transpose(1, 0, 2).repeat(HEADS // KV_HEADS, axis=0).astype(np.float32)
    v = v.transpose(1, 0, 2).repeat(HEADS // KV_HEADS, axis=0).astype(np.float32)
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(HEAD_DIM)
    upper = np.triu_indices(tokens, 1)
    scores[:, upper[0], upper[1]] = -np.inf
    probabilities = np.exp(scores - scores.max(-1, keepdims=True))
    context = ((probabilities / probabilities.sum(-1, keepdims=True)) @ v).transpose(1, 0, 2)
    attn = linear("layer_0_attention_output", context.reshape(tokens, HIDDEN).astype("<f2"))
    x = (x.astype(np.float32) + attn).astype("<f2")
    a = norm("layer_0_feed_forward_norm", x)
    gate = linear("layer_0_gate", a).astype(np.float32)
    up = linear("layer_0_up", a)
    ff = linear("layer_0_feed_forward_output", (gate / (1 + np.exp(-gate)) * up).astype("<f2"))
    final = norm("final_norm", (x[-1:].astype(np.float32) + ff[-1:]).astype("<f2"))
    return {"layer_0_attention_output": attn, "layer_0_feed_forward_output": ff,
            "final_norm": final}, linear("logits", final)[0]
