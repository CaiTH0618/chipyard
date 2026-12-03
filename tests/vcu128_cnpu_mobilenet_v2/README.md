# MobileNetV2 1.0x224 on VCU128 CNPU

Uses the SimpleNNs TorchVision IMAGENET1K_V2 export and the existing
dual-core CNPU CFOS configuration. The compiler keeps NHWC8 activations,
reuses up to 32 output channels' weights and biases across spatial tiles,
and runs ReLU6 or residual add in local SPM before storing. Depthwise
uses per-tap diagonal weights with a clipped, zero-padded spatial tile.

From this directory, build and validate the ELF without accessing the board.

```sh
make build
make check
python3 -B host_mobilenet_v2.py run build --ids 0 --checkpoints --dry-run
```

With CFOS running on the board, omit `--dry-run` to submit. Test an odd batch
with `--ids 0 16 8067`. The board acceptance run uses the first 224 entries
from the ResNet50 ImageNetV2 list, with one image per class. From this directory in Bash:

```bash
mapfile -t ids < ../vcu128_cnpu_resnet50/imagenetv2-3h.ids
python3 -B host_mobilenet_v2.py run build --ids "${ids[@]:0:224}" --batch 16 \
  --output build/board-224 --resume
python3 -B host_mobilenet_v2.py check build build/board-224/*
```

The checker reports top-1/top-5 accuracy, agreement with exported FP16
reference logits, logit error, and per-stage group cycles. Checkpoints use
the padded NHWC layout described in `build/model.json`.


## VCU128 acceptance result

All 224 images completed across 14 dual-core batches. CNPU and the CPU FP16
reference both reached 58.93% Top-1 (132/224) and 83.93% Top-5 (188/224).
Top-1 predictions and Top-5 class sets matched on every image. Logit mean
and maximum absolute errors were 0.000699 and 0.0078125.

At a 50 MHz Rocket clock, board execution took 25 min 56 s. Host wall
time was 29 min 1 s (7.72 images/min). Depthwise stages accounted for
58.1% of CNPU task-group wait cycles, including data movement and compute.
