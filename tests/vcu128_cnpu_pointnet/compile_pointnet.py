"""Compile the two-T-Net PointNet classification export."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vcu128_cnpu_inference"))
from bundle import Bundle
from kernels import Program, parameters, pointwise


def compile_model(directory, output):
    with Bundle(directory, output, "pointnet", "pointnet_cls_two_tnets", [3, 1024], 40) as b:
        tensors = {b.model["graph_input"]: b.input}
        i = 0
        while i < len(b.layers):
            layer = b.layers[i]
            name, kind = layer["name"], layer["type"]
            args = [tensors[key] for key in layer["inputs"]]
            if kind == "unflatten":
                if layer["sizes"] not in ([3, 3], [64, 64]) or args[0].channels != layer["sizes"][0] ** 2:
                    raise ValueError(f"{name}: unsupported transform")
                tensors[name] = args[0]
                i += 1
                continue
            p = Program()
            if kind == "bmm":
                transform, src = args
                if src.channels not in (3, 64) or transform.channels != src.channels ** 2:
                    raise ValueError(f"{name}: inconsistent BMM dimensions")
                dst = b.buffer(src.rows, src.channels, packed=True)
                pointwise(p, b.weights, src, dst, None, None, transform=transform)
                checkpoint = True
            elif kind in ("conv1d", "linear"):
                src, = args
                if kind == "conv1d" and (
                    (layer["kernel_size"], layer["stride"], layer["padding"], layer["dilation"],
                     layer["groups"]) != ([1], [1], [0], [1], 1)
                    or layer["in_channels"] != src.channels
                ):
                    raise ValueError(f"{name}: unsupported Conv1d")
                if kind == "linear" and (src.rows != 1 or layer["in_features"] != src.channels):
                    raise ValueError(f"{name}: invalid linear input")
                oc = layer["out_channels"] if kind == "conv1d" else layer["out_features"]
                weights, biases = parameters(directory, layer)
                if (len(weights), len(biases)) != (src.channels * oc, oc):
                    raise ValueError(f"{name}: invalid parameters")
                relu = i + 1 < len(b.layers) and b.layers[i + 1]["type"] == "relu"
                if relu:
                    i += 1
                    assert b.layers[i]["inputs"] == [name]
                pooled = relu and i + 1 < len(b.layers) and b.layers[i + 1]["type"] == "reduce_max"
                if pooled:
                    next_layer = b.layers[i + 1]
                    assert next_layer["inputs"] == [b.layers[i]["name"]] and next_layer["dim"] == 2
                    i += 1
                checkpoint = pooled or name in ("input_transform_fc3", "feature_transform_fc3")
                dst = (b.logits if name == b.model["graph_output"] else
                       b.buffer(1 if pooled else src.rows, oc, packed=kind == "conv1d" and not pooled))
                pointwise(p, b.weights, src, dst, weights, biases, relu=relu, pool=pooled)
                if pooled:
                    kind = "pointwise_max"
            else:
                raise ValueError(f"{name}: unsupported {kind}")
            stage = b.layers[i]["name"]
            tensors[stage] = dst
            b.add(stage, kind, p, dst, checkpoint)
            i += 1
        b.finish()


if __name__ == "__main__":
    compile_model(Path(sys.argv[1]), Path(sys.argv[2]))
