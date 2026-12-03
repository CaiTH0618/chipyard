# PointNet on VCU128 CNPU

Uses the SimpleNNs folded FP16 PointNet export, including both T-Nets, and
the existing dual-core CNPU CFOS configuration. One Rocket hart schedules
up to two point clouds per group. A Dense MXU output tile is directly usable
as the next pointwise input tile. Each terminal pointwise stage reduces the
global max in the VPU and writes the pooled vector to HBM.

From this directory, build and validate the ELF without accessing the board.

```sh
make build
make check
python3 -B host_pointnet.py run build --ids 0 --checkpoints --dry-run
```

With CFOS running on the board, omit `--dry-run` to submit. Test an odd batch
with `--ids 0 1 2`. Select samples with `--ids` or `--start` and `--samples`.
Use `--output` for a separate result directory and `--resume` to reuse complete
batches of the same ELF and sample selection. Verify saved results with
`python3 -B host_pointnet.py check build build/results/*`.

Checkpoint tensors use the layout recorded in `build/model.json`. When
`packed` is true, the layout is `[point/4][channel/4][point%4][channel%4]`
with channel capacity rounded to eight. Logits have 40 FP16 values per sample.

## VCU128 acceptance result

The fixed subset contains 256 ModelNet40 test samples, with six or seven
samples from each of the 40 classes. From this directory in Bash:

```bash
mapfile -t ids < modelnet40-256.ids
python3 -B host_pointnet.py run build --ids "${ids[@]}" --batch 16 \
  --output build/board-256 --resume
```

At 50 MHz, both CNPU cores processed all 256 point clouds in 8 min 12 s
of board execution time and 9 min 10 s of host wall time. CNPU and the CPU
FP16 reference both reached 73.05% Top-1 (187/256) and 93.36% Top-5 (239/256).
Top-1 predictions and Top-5 class sets matched on every sample. Logit mean
and maximum absolute errors were 0.00101 and 0.03125.
