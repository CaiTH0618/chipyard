# ResNet50 on CNPU

This CFOS experiment targets the dual-core
`VCU128DualRocketCNPUSharedSPMConfig` with the 8 GiB HBM profile. One Rocket
hart submits a pair of independent images as a task group, with one CNPU core
per image. Each core stages from HBM into its local 128 KiB scratchpad. Each
group executes one graph operation and commits its output to HBM. A final odd
sample uses core 0 only.

The default source bundle is `~/proj/SimpleNNs/for_npu/resnet50`. Keep the
exported FP16 NCHW inputs, folded OIHW weights, labels, and pre-softmax reference
logits. The compiler packs weights by OC block and the Host packs each selected
image to NHWC8. The ten thousand packed images never have to coexist on disk or
in HBM. Convolution padding and right-edge MXU lanes are handled in local
scratchpad, and DMA stores only the live output pixels. The convolution
generator reduces over one kernel row at a time by using `KW * physical_IC`
as K. MaxPool skips positions outside the tensor, and GAP accumulates in FP32.

## Build and check offline

In the normal Chipyard environment, from the repository root:

```sh
make -C tests/vcu128_cnpu_resnet50
make -C tests/vcu128_cnpu_resnet50 check

cd tests/vcu128_cnpu_resnet50
python3 -B host_resnet50.py run build --ids 0 --checkpoints \
  --dry-run --output build/dry-single
python3 -B host_resnet50.py run build --ids 0 1000 9999 --batch 2 \
  --dry-run --output build/dry-odd
```

Use `make DATA_DIR=/path/to/resnet50` for another export location. The Host
defaults to the data path recorded at build time and accepts `--data-dir` if
that bundle has moved. The build and Host use Python 3.10+ with the standard
library. For CFOS itself the Host uses `software/cfos/.venv/bin/python`; set
`--cfos-python` to override. The offline tests exercise emitted instructions
in a small software model and audit the complete generated DMA image. CFOS
dry-run checks the ELF and allocation without opening a device.

## Run and verify

With the matching bitstream and an active CFOS session, run a single image with
checkpoints, followed by a dual-core test with an odd tail. Use explicit IDs
for a smoke run because the dataset is ordered by class.

```sh
python3 -B host_resnet50.py run build --ids 0 --checkpoints --output build/one
python3 -B host_resnet50.py run build --ids 0 1000 9999 --batch 3 --output build/odd
```

The checkpoint run exports MaxPool, all four stage outputs, GAP and FC as raw
little-endian FP16. Use a Python environment with PyTorch to compare them
against the same folded graph on CPU:

```sh
python3 -B reference.py ~/proj/SimpleNNs/for_npu/resnet50 build/one/00000
```

The layer-level PyTorch reference can differ from CNPU in rounding order.
The `mxu_dot` helper models NHWC tap/IC ordering, four-wide FP32 pairwise
reduction, FP32 accumulation, and final FP16 rounding for selected outputs.

The board acceptance run uses a fixed ImageNetV2 subset with one image from
each of 240 classes. `GROUP_TIMEOUT_CYCLES` is the per-group Rocket-cycle
budget baked into the ELF. `--timeout` is the CFOS wait in seconds per batch.
Run these commands from this directory in Bash:

```sh
mapfile -t ids < imagenetv2-3h.ids
python3 -B host_resnet50.py run build --ids "${ids[@]}" --batch 16 \
  --output build/subset-3h --timeout 1200 --resume
python3 -B host_resnet50.py check build build/subset-3h/*
```

The checker validates the result ABI, sample coverage, finite logits and
timing counters. It reports Top-1/Top-5 against labels, agreement against
reference predictions, and logit MAE, RMSE and maximum error. Complete
batches can be validated and reused with `--resume` and the same selection
and batch size.

If CFOS times out with a request still pending, obtain its run and session
IDs with `cfos.py status`. Use `cfos.py collect RUN_ID --session SESSION_ID
--output BATCH_DIR/result.bin` to recover the completed result, then resume.
A fault returned by CFOS keeps the diagnostic response in
`BATCH_DIR/pending.bin`. The Host prints the failing layer, tile and PC when
available. Move the failed batch directory aside before explicitly retrying it.

## VCU128 acceptance result

On 2026-12-03 the dual-core run completed all 240 images across 15 batches and
14,520 CNPU task groups. CNPU and the PyTorch FP16 reference both reached
70.83% Top-1 (170/240) and 90.42% Top-5 (217/240). Top-1 predictions matched
on all 240 images, and the Top-5 class sets matched on 238. Logit mean
absolute error was 0.000316 and maximum absolute error was 0.00977.

At a 50 MHz Rocket clock, the measured board execution time was 2 h 51 min
16 s, or 1.40 images/min across both cores. Task-group waits accounted for
96.4% of board execution cycles. Convolutions accounted for 89.6% of those
wait cycles, including data movement and compute.
