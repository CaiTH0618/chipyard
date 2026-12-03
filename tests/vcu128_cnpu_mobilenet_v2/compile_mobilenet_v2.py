"""Compile the MobileNetV2 1.0x224 inference export."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vcu128_cnpu_inference"))
from bundle import Bundle
from kernels import Program, parameters, pointwise, spatial_conv
from compile_model import Tensor, avgpool


def compile_model(directory, output):
    with Bundle(directory, output, "mobilenet_v2", "torchvision_mobilenet_v2", [3, 224, 224], 1000) as b:
        tensors = {b.model["graph_input"]: (b.input, (224, 224))}
        i = 0
        while i < len(b.layers):
            layer = b.layers[i]
            name, kind = layer["name"], layer["type"]
            src, hw = tensors[layer["inputs"][0]]
            p = Program()
            if kind in ("conv2d", "linear"):
                weights, biases = parameters(directory, layer)
                oc = layer.get("out_channels", layer.get("out_features"))
                clamp = residual = False
                if i + 1 < len(b.layers):
                    follow = b.layers[i + 1]
                    clamp = follow["type"] == "relu6" and follow["inputs"] == [name]
                    residual = follow["type"] == "add" and name in follow["inputs"]
                skip = None
                if residual:
                    skip, skip_hw = tensors[next(key for key in follow["inputs"] if key != name)]
                    if skip_hw != hw or skip.channels != oc:
                        raise ValueError(f"{name}: invalid residual")
                if clamp or residual:
                    i += 1
                if kind == "linear" or layer["kernel_size"] == [1, 1]:
                    if kind == "conv2d" and (layer["groups"] != 1 or layer["stride"] != [1, 1] or
                                             layer["padding"] != [0, 0] or layer["dilation"] != [1, 1]):
                        raise ValueError(f"{name}: unsupported pointwise convolution")
                    if (len(weights), len(biases)) != (src.channels * oc, oc):
                        raise ValueError(f"{name}: invalid parameters")
                    dst = b.logits if name == b.model["graph_output"] else b.buffer(src.rows, oc)
                    pointwise(p, b.weights, src, dst, weights, biases,
                              relu=clamp, clamp=clamp, residual=skip)
                    kind = "pointwise" if kind == "conv2d" else kind
                else:
                    stride = layer["stride"][0]
                    depthwise = layer["groups"] == src.channels == oc
                    if (layer["kernel_size"] != [3, 3] or layer["stride"] != [stride] * 2 or
                            stride not in (1, 2) or layer["padding"] != [1, 1] or
                            layer["dilation"] != [1, 1] or layer["padding_mode"] != "zeros" or
                            (not depthwise and (src != b.input or layer["groups"] != 1)) or
                            not clamp or residual or oc % 8 or
                            len(weights) != 9 * oc * (1 if depthwise else 3) or len(biases) != oc):
                        raise ValueError(f"{name}: unsupported 3x3 convolution")
                    out_hw = tuple((n + stride - 1) // stride for n in hw)
                    dst = b.buffer(out_hw[0] * out_hw[1], oc)
                    spatial_conv(p, b.weights, src, dst, hw, out_hw, stride, weights, biases, depthwise)
                    hw = out_hw
                    kind = "depthwise" if depthwise else "stem"
            elif kind == "adaptive_avg_pool2d" and layer["output_size"] == [1, 1]:
                dst = b.buffer(1, src.channels)
                avgpool(p, Tensor(*hw, src.channels, src.region, src.offset),
                        Tensor(1, 1, dst.channels, dst.region, dst.offset))
                hw = (1, 1)
            elif kind == "flatten" and hw == (1, 1):
                tensors[name] = (src, hw)
                i += 1
                continue
            else:
                raise ValueError(f"{name}: unsupported {kind}")
            stage = b.layers[i]["name"]
            tensors[stage] = dst, hw
            b.add(stage, kind, p, dst, checkpoint=name in (
                "features_0_0", "features_1_conv_0_0", "features_18_0", "adaptive_avg_pool2d"))
            i += 1
        b.finish()


if __name__ == "__main__":
    compile_model(Path(sys.argv[1]), Path(sys.argv[2]))
