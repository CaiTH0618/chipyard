"""Generate or compare TorchVision FP16 checkpoints for one exported image."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.models import vit_b_16

from layout import IMAGE_BYTES


@torch.inference_mode()
def checkpoints(dataset, checkpoint, index):
    manifest = json.loads((dataset / "manifest.json").read_text())
    if not 0 <= index < manifest["num_samples"]:
        raise ValueError("sample outside export")
    with (dataset / manifest["files"]["inputs"]["file"]).open("rb") as stream:
        stream.seek(index * IMAGE_BYTES)
        image = torch.frombuffer(bytearray(stream.read(IMAGE_BYTES)), dtype=torch.float16)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = vit_b_16().eval()
    net.load_state_dict(state)
    net.half()

    saved = {}
    prefix = "encoder_layers_encoder_layer_0_"

    def save(name, value):
        saved[name] = value.squeeze(0).contiguous()
        return value

    block = net.encoder.layers[0]
    patches = save("conv_proj", net._process_input(image.reshape(1, 3, 224, 224)))
    tokens = save("encoder_pos_embedding",
                  torch.cat((net.class_token, patches), dim=1) + net.encoder.pos_embedding)
    norm = save(prefix + "ln_1", block.ln_1(tokens))
    attn = block.self_attention
    qkv = []
    for name, weight, bias in zip("qkv", attn.in_proj_weight.chunk(3),
                                  attn.in_proj_bias.chunk(3), strict=True):
        projected = save(prefix + f"self_attention_{name}_proj", F.linear(norm, weight, bias))
        qkv.append(projected.reshape(1, 197, 12, 64).transpose(1, 2))
    context = F.scaled_dot_product_attention(*qkv).transpose(1, 2).reshape(1, 197, 768)
    save(prefix + "self_attention_attn", context)
    save(prefix + "self_attention_out_proj", attn.out_proj(context))
    # Use the same TorchVision attention call as the export for subsequent checkpoints.
    mixed, _ = attn(norm, norm, norm, need_weights=False)
    residual = save("add", mixed + tokens)
    norm = save(prefix + "ln_2", block.ln_2(residual))
    hidden = save(prefix + "mlp_linear_1", block.mlp[0](norm))
    activated = save(prefix + "mlp_gelu", block.mlp[1](hidden))
    projected = save(prefix + "mlp_linear_2", block.mlp[3](activated))
    save("add_1", residual + projected)
    # Reuse the model forward for final CLS normalization and classifier logits.
    def final_norm_hook(_module, _inputs, output):
        save("encoder_ln", output[:, :1])

    with net.encoder.ln.register_forward_hook(final_norm_hook):
        save("fc", net(image.reshape(1, 3, 224, 224)))
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sample", type=int)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = checkpoints(args.dataset, args.checkpoint, args.sample)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
    for name, expected in saved.items():
        file = f"{name}.f16.bin"
        if args.write:
            (args.write / file).write_bytes(expected.numpy().astype("<f2").tobytes())
        if args.compare:
            actual = torch.frombuffer(bytearray((args.compare / file).read_bytes()), dtype=torch.float16)
            expected = expected.flatten()
            if actual.shape != expected.shape or not actual.isfinite().all():
                raise ValueError(f"{file}: invalid checkpoint shape or nonfinite value")
            error = (actual.float() - expected.float()).abs()
            print(f"{name}: MAE {error.mean():.6g} max {error.max():.6g}")
    ref = args.dataset / json.loads((args.dataset / "manifest.json").read_text())["files"]["reference"]["file"]
    with ref.open("rb") as stream:
        stream.seek(args.sample * 2000)
        logits = torch.frombuffer(bytearray(stream.read(2000)), dtype=torch.float16)
    error = (saved["fc"].float() - logits.float()).abs()
    print(f"CPU checkpoint vs exported logits: MAE {error.mean():.6g} max {error.max():.6g}")


if __name__ == "__main__":
    main()
