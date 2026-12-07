#!/usr/bin/env python3
"""Stage selected ImageNetV2 samples, run CFOS, or check saved ResNet50 results."""
from argparse import ArgumentParser
from bisect import bisect_right
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from build_assets import align, pack_input

HERE = Path(__file__).resolve().parent
CFOS = HERE.parents[1] / "software" / "cfos"
REPORT = struct.Struct("<8s3Q12I")
def logits_format(model):
    return struct.Struct(f"<{model.get('logits_bytes', 2000) // 2}e")


def elf_path(bundle, model):
    return bundle / model.get("elf", "resnet50.elf")
REQUEST = struct.Struct("<8sII")


def header_size(model):
    return align(REPORT.size + 8 * len(model["operations"]), 16)


def dataset_file(model, name, dataset=None):
    return (dataset or Path(model["dataset"])) / model["files"][name]["file"]


def input_file(path, model, ids, debug, dataset=None, pack_sample=None):
    pixels = model["input_bytes"] // 16
    native_bytes = model["input_bytes"] if pack_sample else pixels * 6
    with path.open("wb") as stream, dataset_file(model, "inputs", dataset).open("rb") as source:
        stream.write(REQUEST.pack(b"CNPUIN01", len(ids), debug))
        for index in ids:
            source.seek(index * native_bytes)
            raw = source.read(native_bytes)
            if pack_sample:
                stream.write(pack_sample(raw))
            elif model.get("packed_points"):
                from build_assets import halfwords, little_endian
                from array import array
                values = halfwords(raw)
                if len(values) != 3 * pixels:
                    raise ValueError("truncated point cloud")
                packed = array("H", [0]) * (pixels * 8)
                for i in range(pixels):
                    base = (i // 4) * 32 + (i % 4) * 4
                    for c in range(3):
                        packed[base + c] = values[c * pixels + i]
                stream.write(little_endian(packed))
            else:
                stream.write(pack_input(raw, pixels))


def output_size(model, count, debug):
    logits = logits_format(model)
    return header_size(model) + count * logits.size + (model["debug_bytes"] if debug else 0)


def location(bundle, op, subprogram, pc):
    if not 0 <= subprogram < 4:
        return "unknown tile"
    with (bundle / "tile_pc.bin").open("rb") as stream:
        stream.seek(op["pc_map"] + subprogram * op["tiles"] * 4)
        markers = struct.unpack(f'<{op["tiles"]}I', stream.read(op["tiles"] * 4))
    tile = bisect_right(markers, pc) - 1
    return f"tile={tile}" if tile >= 0 else "layer setup"


def checked_result(bundle, model, plan, path):
    logits = logits_format(model)
    ids, debug = plan["ids"], plan["debug"]
    data = path.read_bytes()
    if len(data) != output_size(model, len(ids), debug):
        raise ValueError(f"{path}: invalid result size")
    (magic, run_id, wait, elapsed, samples, complete, groups, error, status,
     cause, member, subprogram, pc, failed_sample, failed_op, reported_debug) = REPORT.unpack_from(data)
    if (magic, samples, reported_debug) != (model.get("report_magic", "CNPUR501").encode(), len(ids), debug) or not run_id:
        raise ValueError(f"{path}: invalid result header")
    if error:
        sample = ids[failed_sample] if failed_sample < len(ids) else "unknown"
        detail = "before launch"
        if failed_op < len(model["operations"]):
            op = model["operations"][failed_op]
            detail = f'{op["name"]} {location(bundle, op, subprogram, pc)}'
        raise ValueError(f"{path}: run={run_id} sample={sample} {detail} error={error} "
                         f"status={status} cause={cause} member={member:#x} "
                         f"subprogram={subprogram:#x} pc={pc:#x}")
    if complete != samples or groups != (samples + 1) // 2 * len(model["operations"]):
        raise ValueError(f"{path}: incomplete result")
    if failed_sample != 0xffffffff or failed_op != 0xffffffff or status != 2:
        raise ValueError(f"{path}: inconsistent completion status")
    cycles = struct.unpack_from(f'<{len(model["operations"])}Q', data, REPORT.size)
    if sum(cycles) != wait or wait > elapsed:
        raise ValueError(f"{path}: inconsistent timing counters")
    print(f"{path.parent.name}: run={run_id} samples={complete} groups={groups} "
          f"cnpu_wait_cycles={wait} elapsed_rocket_cycles={elapsed}")
    if debug:
        offset = header_size(model) + logits.size
        for stage in model["checkpoints"]:
            if stage["name"] == "fc":
                continue
            end = offset + stage["bytes"]
            (path.parent / f'{stage["name"]}.f16.bin').write_bytes(data[offset:end])
            offset = end
    scores = memoryview(data)[header_size(model):header_size(model) + samples * logits.size]
    if debug:
        (path.parent / "fc.f16.bin").write_bytes(scores)
    return run_id, cycles, logits.iter_unpack(scores)


def top5(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:5]


def check(bundle, model, result_dirs, dataset, expected_ids=None):
    logits = logits_format(model)
    classes = logits.size // 2
    seen = set()
    actual_top1 = actual_top5 = ref_top1 = ref_top5 = first_agree = set_agree = 0
    worst = abs_sum = square_sum = 0.0
    worst_location = None
    totals = [0] * len(model["operations"])
    with ExitStack() as stack:
        refs = stack.enter_context(dataset_file(model, "reference", dataset).open("rb"))
        labels = stack.enter_context(dataset_file(model, "labels", dataset).open("rb"))
        for directory in result_dirs:
            plan = json.loads((directory / "request.json").read_text())
            ids = plan["ids"]
            if (not ids or any(not 0 <= i < model["dataset_samples"] for i in ids)
                    or len(set(ids)) != len(ids) or seen.intersection(ids)):
                raise ValueError(f"{directory}: invalid or duplicate sample IDs")
            if plan["bundle_sha256"] != model["bundle_sha256"]:
                raise ValueError(f"{directory}: result belongs to another bundle")
            _, cycles, rows = checked_result(bundle, model, plan, directory / "result.bin")
            totals = [a + b for a, b in zip(totals, cycles)]
            for index, actual in zip(ids, rows, strict=True):
                refs.seek(index * logits.size)
                ref = logits.unpack(refs.read(logits.size))
                labels.seek(index * 4)
                label, = struct.unpack("<i", labels.read(4))
                if not 0 <= label < classes:
                    raise ValueError(f"sample {index}: invalid label")
                if not all(map(math.isfinite, actual)) or not all(map(math.isfinite, ref)):
                    raise ValueError(f"sample {index}: nonfinite logit")
                pred, expected = top5(actual), top5(ref)
                actual_top1 += pred[0] == label
                actual_top5 += label in pred
                ref_top1 += expected[0] == label
                ref_top5 += label in expected
                first_agree += pred[0] == expected[0]
                set_agree += set(pred) == set(expected)
                for col, (a, b) in enumerate(zip(actual, ref)):
                    error = abs(a - b)
                    abs_sum += error
                    square_sum += error * error
                    if error > worst:
                        worst, worst_location = error, (index, col)
            seen.update(ids)
    if not seen or expected_ids is not None and seen != set(expected_ids):
        raise ValueError("results do not cover the requested samples")
    n = len(seen)
    print(f"{n} samples | CNPU top-1/top-5 {actual_top1/n:.2%}/{actual_top5/n:.2%} | "
          f"reference {ref_top1/n:.2%}/{ref_top5/n:.2%}")
    print(f"top-1 agreement {first_agree/n:.2%} | top-5 set agreement {set_agree/n:.2%} | "
          f"logit MAE {abs_sum/(n*classes):.6g} RMSE {math.sqrt(square_sum/(n*classes)):.6g} "
          f"max {worst:.6g} at {worst_location}")
    for i in sorted(range(len(totals)), key=totals.__getitem__, reverse=True)[:5]:
        print(f'{model["operations"][i]["name"]}: {totals[i]} accumulated wait cycles')


def run(args, model, pack_sample=None):
    ids = args.ids if args.ids is not None else list(range(args.start, model["dataset_samples"]
                                                           if args.samples == "all"
                                                           else args.start + int(args.samples)))
    if not ids or min(ids) < 0 or max(ids) >= model["dataset_samples"] or len(set(ids)) != len(ids):
        raise ValueError("invalid sample selection")
    if args.batch <= 0 or args.checkpoints and len(ids) != 1:
        raise ValueError("batch must be positive and checkpoint mode requires one sample")
    base = args.output or args.bundle / "results"
    command_base = [args.cfos_python, "-B", str(CFOS / "cfos.py"), "--device", args.device,
                    "--timeout", str(args.timeout), "run", str(elf_path(args.bundle, model)), "--harts", "1"]
    results = []
    for first in range(0, len(ids), args.batch):
        selected = ids[first:first + args.batch]
        output_bytes = str(output_size(model, len(selected), args.checkpoints))
        if args.dry_run:
            with tempfile.TemporaryDirectory() as temp:
                inputs = Path(temp) / "input.bin"
                input_file(inputs, model, selected, args.checkpoints, args.data_dir, pack_sample)
                subprocess.run(command_base + ["--input", str(inputs), "--output-bytes", output_bytes,
                                               "--dry-run"], check=True)
            continue
        directory = base / f'{first:05d}'
        directory.mkdir(parents=True, exist_ok=True)
        results.append(directory)
        plan = {"ids": selected, "debug": int(args.checkpoints), "bundle_sha256": model["bundle_sha256"]}
        request = directory / "request.json"
        result = directory / "result.bin"
        if request.exists() and json.loads(request.read_text()) != plan:
            raise ValueError(f"{directory}: existing request differs; choose another --output")
        if result.exists():
            if not args.resume or not request.is_file():
                raise ValueError(f"{result}: exists; use --resume to verify and reuse it")
            checked_result(args.bundle, model, plan, result)
            continue
        request.write_text(json.dumps(plan) + "\n")
        inputs = directory / "input.bin"
        pending = directory / "pending.bin"
        if pending.exists() or (directory / "submitted").exists():
            raise ValueError(f"{directory}: inspect or collect the previous run before retrying")
        input_file(inputs, model, selected, args.checkpoints, args.data_dir, pack_sample)
        marker = directory / "submitted"
        marker.touch(exist_ok=False)
        completed = subprocess.run(command_base + ["--input", str(inputs), "--output-bytes", output_bytes,
                                                   "--output", str(pending)], check=False)
        if pending.is_file():
            checked_result(args.bundle, model, plan, pending)
        completed.check_returncode()
        pending.replace(result)
        inputs.unlink()
        marker.unlink()
    if not args.dry_run:
        check(args.bundle, model, results, args.data_dir, ids)


def main(pack_sample=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    launch = sub.add_parser("run")
    verify = sub.add_parser("check")
    for command in (launch, verify):
        command.add_argument("bundle", type=Path)
        command.add_argument("--data-dir", type=Path)
    verify.add_argument("results", type=Path, nargs="+", help="batch directories with request.json and result.bin")
    verify.add_argument("--all", action="store_true", help="require all exported sample IDs")
    launch.add_argument("--samples", default="1", help="count or all")
    launch.add_argument("--start", type=int, default=0)
    launch.add_argument("--ids", type=int, nargs="+")
    launch.add_argument("--batch", type=int, default=16)
    launch.add_argument("--checkpoints", action="store_true")
    launch.add_argument("--resume", action="store_true")
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--output", type=Path)
    launch.add_argument("--timeout", type=float, default=1200)
    launch.add_argument("--device", default="/dev/xdma0")
    launch.add_argument("--cfos-python", default=str(CFOS / ".venv/bin/python"))
    args = parser.parse_args()
    try:
        model = json.loads((args.bundle / "model.json").read_text())
        with elf_path(args.bundle, model).open("rb") as elf:
            digest = hashlib.sha256()
            for block in iter(lambda: elf.read(1 << 20), b""):
                digest.update(block)
        model["bundle_sha256"] = digest.hexdigest()
        if args.mode == "run":
            run(args, model, pack_sample)
        else:
            expected = range(model["dataset_samples"]) if args.all else None
            check(args.bundle, model, args.results, args.data_dir, expected)
    except (OSError, KeyError, ValueError, struct.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
