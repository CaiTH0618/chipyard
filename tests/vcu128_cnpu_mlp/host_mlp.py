"""Run a SharedSPM MLP using CFOS or check logits from a completed run."""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

CFOS = Path(__file__).resolve().parents[2] / "software/cfos/cfos.py"
REPORT = struct.Struct("<8s3Q12I")
MAGIC = b"CNPUMLP1"
NO_GROUP = 0xFFFFFFFF
ERRORS = {
    1: "invalid CFOS arguments", 2: "incompatible CNPU or SharedSPM",
    3: "CNPU was not idle", 4: "CNPU group fault",
    5: "CNPU group timeout", 6: "CNPU group ACK timeout",
}
FLOAT32 = struct.Struct("<f")


def f32(value):
    return FLOAT32.unpack(FLOAT32.pack(value))[0]


def tolerance(reference):
    return f32(0.00390625 + f32(f32(0.001) * abs(reference)))


def output_size(model):
    return REPORT.size + model["samples"] * model["classes"] * 2


def checked_bytes(path, size):
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"{path}: expected {size} bytes, found {len(data)}")
    return data


def compare(actual, reference, labels, classes):
    """Preserve the tolerances and first-maximum tie break of mlp_test_check.h."""
    row = struct.Struct(f"<{classes}e")
    raw_row = struct.Struct(f"<{classes}H")
    total = len(actual) // 2
    correct = reference_correct = agreement = exact = failures = significant = 0
    worst = total_error = 0.0
    first_logit = first_top1 = None

    for sample, (label,) in enumerate(struct.iter_unpack("<i", labels)):
        if not 0 <= label < classes:
            raise ValueError(f"invalid label at sample {sample}: {label}")
        offset = sample * row.size
        got = row.unpack_from(actual, offset)
        ref = row.unpack_from(reference, offset)
        got_bits = raw_row.unpack_from(actual, offset)
        ref_bits = raw_row.unpack_from(reference, offset)
        finite = True
        for col, (value, expected) in enumerate(zip(got, ref)):
            if not math.isfinite(value) or not math.isfinite(expected):
                finite = False
                failed = True
            else:
                error = abs(f32(value - expected))
                failed = error > tolerance(expected)
                exact += got_bits[col] == ref_bits[col]
                total_error += error
                worst = max(worst, error)
            if failed:
                if first_logit is None:
                    first_logit = (sample, col, got_bits[col], ref_bits[col])
                failures += 1

        # The C checker ignores nonfinite values when selecting the reference top-1.
        ref_top = max(range(classes), key=lambda i: ref[i] if math.isfinite(ref[i]) else -math.inf)
        reference_correct += ref_top == label
        if not finite:
            continue
        got_top = max(range(classes), key=got.__getitem__)
        correct += got_top == label
        agreement += got_top == ref_top
        if got_top != ref_top:
            gap = f32(ref[ref_top] - ref[got_top])
            if gap > f32(tolerance(ref[ref_top]) + tolerance(ref[got_top])):
                if first_top1 is None:
                    first_top1 = (sample, got_top, ref_top)
                significant += 1

    samples = len(labels) // 4
    print(f"accuracy={correct}/{samples} reference_accuracy={reference_correct}/{samples} "
          f"top1_agreement={agreement}/{samples}")
    print(f"logits_exact={exact}/{total} logit_failures={failures} "
          f"significant_top1_failures={significant}")
    print(f"max_abs_error={worst:.8g} mean_abs_error={total_error / total:.8g}")
    if first_logit:
        sample, col, got, expected = first_logit
        print(f"first logit failure: sample={sample} class={col} got={got:#06x} ref={expected:#06x}")
    if first_top1:
        sample, got, expected = first_top1
        print(f"first top-1 failure: sample={sample} got={got} ref={expected}")
    return not (failures or significant)


def check(bundle, model, result):
    data = checked_bytes(result, output_size(model))
    (magic, run_id, group_cycles, elapsed_cycles, samples, classes, completed, groups,
     error, status, cause, member, subprogram, pc, failed_group, _) = REPORT.unpack_from(data)
    if magic != MAGIC or not run_id or (samples, classes) != (model["samples"], model["classes"]):
        raise ValueError("result header doesn't match the requested model bundle")
    print(f"{model['name']}: run={run_id} samples={completed}/{samples} groups={groups} "
          f"cnpu_wait_cycles={group_cycles} elapsed_rocket_cycles={elapsed_cycles}")
    if error:
        group = "before launch" if failed_group == NO_GROUP else str(failed_group)
        print(f"FAIL: {ERRORS.get(error, f'error {error}')}; group={group} status={status} "
              f"cause={cause} member={member:#x} subprogram={subprogram:#x} pc={pc:#x}")
        return 1
    if completed != samples or groups != (samples + 7) // 8 or failed_group != NO_GROUP:
        raise ValueError("result did not cover every requested sample and group")

    labels = checked_bytes(bundle / "mlp_labels.bin", samples * 4)
    reference = checked_bytes(bundle / "mlp_reference.bin", samples * classes * 2)
    passed = compare(memoryview(data)[REPORT.size:], reference, labels, classes)
    print("PASS" if passed else "FAIL")
    return int(not passed)


def run(args, model):
    command = [sys.executable, str(CFOS), "--timeout", str(args.timeout), "--device", args.device,
               "run", str(args.bundle / "mlp.elf"), "--harts", "1",
               "--input", str(args.bundle / "mlp_inputs.bin"),
               "--output-bytes", str(output_size(model))]
    if args.dry_run:
        return subprocess.call(command + ["--dry-run"])

    result = args.output or args.bundle / "result.bin"
    with tempfile.TemporaryDirectory(dir=result.parent) as temp:
        pending = Path(temp) / "result.bin"
        code = subprocess.call(command + ["--output", str(pending)])
        if not pending.is_file():
            if not code:
                raise ValueError("CFOS finished without a result file")
            return code
        pending.replace(result)
    return max(code, check(args.bundle, model, result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    run_parser = sub.add_parser("run", help="run with CFOS and validate the result")
    run_parser.add_argument("bundle", type=Path)
    run_parser.add_argument("--timeout", type=float, default=600, help="CFOS wait in seconds")
    run_parser.add_argument("--device", default="/dev/xdma0")
    run_parser.add_argument("--output", type=Path)
    run_parser.add_argument("--dry-run", action="store_true")
    check_parser = sub.add_parser("check", help="validate a result file offline")
    check_parser.add_argument("bundle", type=Path)
    check_parser.add_argument("result", type=Path)
    args = parser.parse_args()
    try:
        model = json.loads((args.bundle / "model.json").read_text())
        if not 0 < model["samples"] <= model["dataset_samples"] or model["classes"] < 2:
            raise ValueError("invalid bundle metadata")
        if args.operation == "check":
            return check(args.bundle, model, args.result)
        return run(args, model)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
