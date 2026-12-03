# CNPU SharedSPM MLP on VCU128

This test runs the exported MNIST and CIFAR-10 MLPs on a CFOS-enabled
`VCU128DualRocketCNPUSharedSPMConfig`. Each run uses one Rocket hart to drive
both CNPU cores. Each CNPU group processes up to eight samples. The experiment
ELF contains the weights and CNPU programs, CFOS uploads the tiled inputs
separately, and the Host checks the returned FP16 logits against the exports.

## Build and check offline

From the Chipyard root, in the normal Chipyard build environment:

```bash
test_dir=/home/caitianhao/proj/chipyard/tests/vcu128_cnpu_mlp
cfos=/home/caitianhao/proj/chipyard/software/cfos
python="$cfos/.venv/bin/python"

make -C "$test_dir" MODEL=mnist SAMPLES=128
make -C "$test_dir" MODEL=cifar10 SAMPLES=4
make -C "$test_dir" MODEL=mnist
make -C "$test_dir" MODEL=cifar10

"$python" "$test_dir/host_mlp.py" run "$test_dir/build/mnist-all" --dry-run
"$python" "$test_dir/host_mlp.py" run "$test_dir/build/cifar10-all" --dry-run
```

`SAMPLES=all` is the default and uses the count in the model manifest. Use an
integer to run that many samples from the start of the export. By default
`DATA_DIR` is `~/proj/SimpleNNs/for_npu`. It must contain `mnist_mlp` and/or
`cifar10_mlp`. The build reuses the CNPU submodule's SharedSPM packer. Each
bundle contains its own model metadata, ELF, tiled inputs, labels and reference.

## Run on an already prepared board

Boot CFOS once if the current bitstream session has just started. Use the
same session for both smoke tests and the repeated MNIST test:

```bash
"$python" "$cfos/cfos.py" boot
"$python" "$cfos/cfos.py" status

"$python" "$test_dir/host_mlp.py" run "$test_dir/build/mnist-128"
"$python" "$test_dir/host_mlp.py" run "$test_dir/build/cifar10-4"
"$python" "$test_dir/host_mlp.py" run "$test_dir/build/mnist-128" \
  --output "$test_dir/build/mnist-128/result-again.bin"
```

Then run `build/mnist-all` and `build/cifar10-all` with the same `run`
subcommand. Each should report 10,000 completed samples, 1,250 groups, and
100,000 checked logits. The Host prints accuracy, top-1 agreement, logit
errors, and CNPU wait cycles separately from elapsed Rocket cycles. The
bitstream's CNPU clock settings and measured group time determine the
practical experiment timeout. The CIFAR-10 schedule restages the weights each
group. A larger prefix such as `SAMPLES=128` can help size the full-run
`--timeout` before submission. The per-group accelerator wait defaults to 20,000,000 Rocket cycles for
MNIST and 100,000,000 for CIFAR-10. Set `GROUP_TIMEOUT_CYCLES` when building
to override it. The separate Host wait defaults to 600 seconds.
Use a longer Host wait for the full CIFAR-10 dataset:

```bash
"$python" "$test_dir/host_mlp.py" run "$test_dir/build/cifar10-all" --timeout 3600
```

The default output is the bundle's `result.bin`. To check it again without
accessing the FPGA, use:

```bash
"$python" "$test_dir/host_mlp.py" check "$test_dir/build/mnist-all" \
  "$test_dir/build/mnist-all/result.bin"
```

If CFOS stops waiting while the run is pending, keep the current session and
run `cfos.py --timeout SECONDS collect RUN_ID --output RESULT` with the same
Python executable. Then check RESULT with the matching bundle. A CNPU group
timeout asks the device to abort, wait for drain, then acknowledge. An
unrecoverable group marks the CFOS session dirty. CFOS reports this as a
quarantine and its current collect command suppresses the result payload
for a quarantined run.
