"""Build and run the steady-state CFOS experiment with compiled v3 model bundles."""
import argparse

import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
from time import monotonic
from uuid import uuid4

from offline.backend.binder import ImageBinder, Lease, RELOCATION, physical_cores
from offline.backend.program import DMA_BASE, DMA_DIM, ENTRY, EVENT, HEADER, SHARED_BUS, SHARED_LOCAL
from offline.backend.target import Target, align
from offline.check import choose_variant
from offline.models import MODELS, export

ROOT = Path(__file__).resolve().parents[4]
CFOS = ROOT / "software/cfos"
DEFAULT_BUILD = ROOT / "build/cnpu_software"
NAMES = ("pointnet", "mobilenet_v2")
MIB = 1 << 20
NONE = (1 << 32) - 1
MAGIC = 0x32454E494C4E4F43
REPORT = struct.Struct("<4Q10I")
WINDOW = struct.Struct("<18Q")
SWITCH = struct.Struct("<6Q")
CASE_BYTES = 3 * WINDOW.size + SWITCH.size
METRICS = ("window_cycles", "device_cycles", "bind_cycles", "merge_cycles", "submit_cycles",
           "ack_cycles", "window_groups", "patch_writes")
STREAM_METRICS = ("completed_iters", "completed_segs", "first_done_cycle", "last_done_cycle", "hash_mismatches")
SWITCH_METRICS = ("bind_cycles", "merge_cycles", "submit_cycles", "ack_cycles", "patch_writes", "group")


def default_cases():
    # Resource tuples contain the physical mask, lease offset, lease MiB and event base.
    def resources(mask, mib=0, offset=0, event=0):
        return mask, offset, mib, event

    cases = {}
    for model in NAMES:
        for count, size in ((1, 0), (4, 0), (4, 2)):
            cases[f"{model}_{count}_{size}"] = [{model: resources((1 << count) - 1, size)}]
    cases["pointnet_2_2"] = [{NAMES[0]: resources(5, 2)}]
    cases["mobilenet_v2_2_2"] = [{NAMES[1]: resources(10, 2, 2 * MIB, 16)}]
    cases.update(
        pair_2_2=[dict(zip(NAMES, (resources(5, 2), resources(10, 2, 2 * MIB, 16))))],
        pair_1_3=[dict(zip(NAMES, (resources(5, 1), resources(10, 3, MIB, 16))))],
        pair_3_1=[dict(zip(NAMES, (resources(5, 3), resources(10, 1, 3 * MIB, 16))))],
        pair_hbm=[dict(zip(NAMES, (resources(5), resources(10))))],
        pair_mixed=[dict(zip(NAMES, (resources(5, 2), resources(10))))],
        pair_switch=[
            dict(zip(NAMES, (resources(5, 1), resources(10, 3, MIB, 16)))),
            dict(zip(NAMES, (resources(11, 2, 2 * MIB, 8), resources(4, 1, 0, 20)))),
        ],
    )
    # Compare each pair member against a solo with the same physical mask, lease and events.
    solo = {(model, resource) for phases in cases.values() if len(phases[0]) == 1
            for model, resource in phases[0].items()}
    for phases in list(cases.values()):
        for phase in phases:
            for model, resource in phase.items():
                if (model, resource) in solo:
                    continue
                mask, offset, size, event = resource
                label = f"{model}_{mask.bit_count()}_{size}_m{mask:x}_o{offset // MIB}_e{event}"
                cases[label] = [{model: resource}]
                solo.add((model, resource))
    cases = dict(sorted(cases.items(), key=lambda item: len(item[1][0])))
    return cases


def read_bundle(path, name, source):
    manifest = (path / "bundle.json").read_bytes()
    bundle = json.loads(manifest)
    if (bundle["model"] != name or bundle["format_version"] != 3 or bundle["program_format_version"] != 2
            or bundle["source_manifest_sha256"] != hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()):
        raise ValueError(f"{name}: incompatible model or source export")
    payloads = {}
    for file in ("weights.bin", "programs.bin", "relocations.bin"):
        data = (path / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != bundle["sha256"][file]:
            raise ValueError(f"{name}: bad checksum for {file}")
        payloads[file] = data
    return bundle, payloads, hashlib.sha256(manifest).hexdigest()


def append_aligned(blob, data=b""):
    offset = align(len(blob), 64)
    blob.extend(bytes(offset - len(blob)))
    blob.extend(data)
    return offset


def dynamic_limits(image, binder, beat):
    """Derive the largest byte and event touched under independently bound bases."""
    dynamic = {kind: dict(binder.groups[kind][0]) for kind in (SHARED_BUS, SHARED_LOCAL, EVENT)
               if kind in binder.groups}
    if not dynamic:
        return 0, 0
    _, _, count, directory, _ = HEADER.unpack_from(image)
    sites, event_sites = set(), set()
    shared_end = 0
    for i in range(count):
        _, _, code, length, _ = ENTRY.unpack_from(image, directory + i * ENTRY.size)
        for pc in range(code, code + length, 8):
            word, = struct.unpack_from("<Q", image, pc)
            op, offset = word & 255, word >> 8
            if op in (0x11, 0x19):
                event_sites.add(pc + 1)
            if not 0x20 <= op <= 0x24:
                continue
            for kind, field in ((SHARED_BUS, offset), (SHARED_LOCAL, offset + 8)):
                group = dynamic.get(kind, {})
                if field not in group:
                    continue
                sites.add((kind, field))
                _, _, size = DMA_BASE.unpack_from(image, offset)
                addend = group[field]
                if addend % beat or not size or size % beat:
                    raise ValueError("unaligned SharedSPM relocation")
                end = addend + size
                for dim in range(op - 0x20):
                    n, local, bus = DMA_DIM.unpack_from(image, offset + DMA_BASE.size + dim * DMA_DIM.size)
                    if not n:
                        raise ValueError("invalid SharedSPM DMA dimension")
                    end += (n - 1) * beat * (bus if kind == SHARED_BUS else local)
                shared_end = max(shared_end, end)
    events = dynamic.get(EVENT, {})
    if sites != {(kind, site) for kind in (SHARED_BUS, SHARED_LOCAL) for site in dynamic.get(kind, {})} \
            or event_sites != events.keys():
        raise ValueError("dynamic relocation does not match instruction fields")
    return shared_end, max(events.values(), default=-1) + 1


def pack_assets(build, model_root, data_root, samples, case_names=None, warmup_iters=1, min_iters=10):
    if not 0 <= warmup_iters <= NONE or not 1 <= min_iters <= NONE:
        raise ValueError("invalid warmup or minimum iteration count")
    directory = build / "online"
    directory.mkdir(parents=True, exist_ok=True)
    cases = default_cases()
    if case_names:
        selected = {name: cases[name] for name in case_names}
        required = {(name, resource) for phases in selected.values() if len(phases[0]) == 2
                    for phase in phases for name, resource in phase.items()}
        baselines = {label: phases for label, phases in cases.items()
                     if len(phases[0]) == 1 and next(iter(phases[0].items())) in required}
        cases = baselines | selected

    model_data, model_rows, model_info = {}, [], []
    weights, input_data, programs, relocs = bytearray(), bytearray(), bytearray(), bytearray()
    bindings, patch_groups, scenario_rows, scenarios = [], [], [], []
    segment_rows, config_rows, configs = [], [], {}
    work_bytes = 0
    target = None
    for name, sample in zip(NAMES, samples, strict=True):
        source = data_root / name
        bundle, payloads, digest = read_bundle(model_root / name, name, source)
        actual = Target.from_record(bundle["target"])
        if target is not None and target != actual:
            raise ValueError("model targets differ")
        target = actual
        manifest = MODELS[name].read_manifest(source)
        raw = export.read_sample(source, manifest, "inputs", sample)
        packed = export.pack_sample(raw, bundle["tensors"][bundle["input"]])
        reference = export.read_sample(source, manifest, "reference", sample)
        dst = bundle["tensors"][bundle["output"]]
        work = align(work_bytes, 64)
        weight = append_aligned(weights, payloads["weights.bin"])
        input_offset = append_aligned(input_data, packed)
        work_bytes = work + bundle["work_bytes"]
        model_rows.append((weight, work, input_offset, dst["pitch"] * dst["rows"], 2 * dst["cols"]))
        model_info.append({"name": name, "sample": sample, "bundle_sha256": digest,
                           "reference_hex": reference.hex(), "output_cols": dst["cols"]})
        model_data[name] = bundle, payloads

    cached = {}
    shared_sizes = dict.fromkeys(NAMES, 0)

    def register(name, index):
        key = name, index
        if key in cached:
            return cached[key]
        bundle, payloads = model_data[name]
        if not 0 <= index < len(bundle["bindings"]):
            raise ValueError("invalid binding index")
        binding = bundle["bindings"][index]
        image = bundle["images"][binding["image"]]
        source_image = payloads["programs.bin"][image["offset"]:image["offset"] + image["bytes"]]
        relocation = payloads["relocations.bin"]
        # Keep the checked Python ABI as the materializer's input contract.
        binder = ImageBinder(bytearray(source_image), relocation, binding["relocations"])
        shared_end, event_need = dynamic_limits(source_image, binder, target.shared_spm_beat)
        start = len(patch_groups)
        for group in binding["relocations"]:
            offset = group["offset"]
            raw = relocation[offset:offset + group["count"] * RELOCATION.size]
            max_addend = max(record[3] for record in RELOCATION.iter_unpack(raw))
            patch_groups.append((len(relocs), group["count"], group["kind"], 0, max_addend))
            relocs.extend(raw)
        cached[key] = len(bindings)
        bindings.append((append_aligned(programs, source_image), len(source_image), start,
                         len(patch_groups) - start, NAMES.index(name), shared_end, event_need))
        return cached[key]

    def configuration(name, count, mib):
        key = name, count, mib
        if key in configs:
            return configs[key]
        bundle, _ = model_data[name]
        start = len(segment_rows)
        lease_bytes, reserved_events = mib * MIB, 0
        for segment in bundle["segments"]:
            variant = choose_variant(segment, count, mib)
            roles = [register(name, role["binding"]) for role in variant["roles"]]
            if not 0 < len(roles) <= count:
                raise ValueError("invalid core roles")
            event_count = variant.get("event_count", 0)
            shared = NONE
            if variant["dma_required"]:
                if variant["dma_required"] != 1 or not lease_bytes or variant["shared_spm_bytes"] > lease_bytes:
                    raise ValueError("unsupported SharedSPM variant")
                shared = register(name, variant["shared_binding"])
                shared_sizes[name] = max(shared_sizes[name], bindings[shared][1])
            elif event_count or variant["shared_spm_bytes"] or "shared_binding" in variant:
                raise ValueError("HBM-only task has SharedSPM resources")
            for identifier in roles + ([shared] if shared != NONE else []):
                end, need = bindings[identifier][-2:]
                if end > variant["shared_spm_bytes"] or need > event_count:
                    raise ValueError(f"{segment['name']}: bound image exceeds its allocation")
            reserved_events = max(reserved_events, event_count)
            segment_rows.append((shared, *roles, *([NONE] * (4 - len(roles)))))
        config = len(config_rows)
        config_rows.append((NAMES.index(name), start, len(segment_rows) - start, count, lease_bytes, reserved_events))
        configs[key] = config
        return config

    for label, phases in cases.items():
        switch_after = max(1, min_iters // 2) if len(phases) == 2 else 0
        if switch_after >= min_iters:
            raise ValueError("a switching scenario requires --min-iters >= 2")
        phase_rows, phase_meta = [], []
        for requested in phases:
            streams, row = {}, []
            cores_in_use, leases, events = 0, [], []
            for name in NAMES:
                if name not in requested:
                    row.extend((NONE, 0, 0, 0))
                    continue
                mask, offset, mib, event = requested[name]
                count = len(physical_cores(mask, target.cores))
                if mask & cores_in_use:
                    raise ValueError("overlapping physical core masks")
                cores_in_use |= mask
                config = configuration(name, count, mib)
                _, _, segments, _, lease_bytes, event_count = config_rows[config]
                if lease_bytes:
                    Lease(target.shared_spm_base + offset, lease_bytes).values(target, event, event_count)
                    leases.append((offset, offset + lease_bytes))
                    if event_count:
                        events.append((event, event + event_count))
                elif offset or event:
                    raise ValueError("HBM-only stream has SharedSPM resources")
                row.extend((config, mask, offset, event))
                streams[name] = {"config_id": config, "segments": segments, "mask": mask,
                                 "lease_offset": offset, "lease_mib": mib, "event_base": event}
            for ranges in (leases, events):
                ranges.sort()
                if len(ranges) == 2 and ranges[0][1] > ranges[1][0]:
                    raise ValueError("overlapping stream resource partitions")
            phase_rows.extend(row)
            phase_meta.append(streams)
        if len(phases) == 1:
            phase_rows.extend((NONE, 0, 0, 0) * 2)
        elif set(phases[0]) != set(phases[1]):
            raise ValueError("the switch must keep the same active streams")
        scenarios.append({"name": label, "warmup_iters": warmup_iters, "min_iters": min_iters,
                          "switch_after": switch_after, "phases": phase_meta})
        scenario_rows.append((*phase_rows, warmup_iters, min_iters, switch_after))

    output_bytes = REPORT.size + CASE_BYTES * len(scenarios)
    for i, scenario in enumerate(scenarios):
        outputs = {}
        for name in scenario["phases"][0]:
            output_bytes = align(output_bytes, 64)
            outputs[name] = output_bytes
            output_bytes += model_rows[NAMES.index(name)][-1]
        scenario["outputs"] = outputs
        scenario_rows[i] += tuple(outputs.get(name, NONE) for name in NAMES)

    payloads = {
        "weights": (weights, False),
        "programs": (programs, True),
        "relocations": (relocs, False),
        "patch_groups": (b"".join(struct.pack("<4IQ", *row) for row in patch_groups), False),
        "bindings": (b"".join(struct.pack("<7I", *row) for row in bindings), False),
        "models": (b"".join(struct.pack("<5I", *row) for row in model_rows), False),
        "segments": (b"".join(struct.pack("<5I", *row) for row in segment_rows), False),
        "configurations": (b"".join(struct.pack("<6I", *row) for row in config_rows), False),
        "scenarios": (b"".join(struct.pack("<21I", *row) for row in scenario_rows), False),
    }
    lines = []
    for symbol, (payload, mutable) in payloads.items():
        filename = directory / (symbol + ".bin")
        filename.write_bytes(payload)
        section = '.data.cnpu,"aw"' if mutable else '.rodata.cnpu,"a"'
        lines.append(f".section {section},@progbits\n.balign 64\n.global {symbol}\n{symbol}:\n"
                     f".incbin {json.dumps(str(filename.resolve()))}\n")
    (directory / "assets.S").write_text("".join(lines))
    defines = {"WORK_BYTES": work_bytes, "MERGE_BYTES": max(64, sum(shared_sizes.values())),
               "LOGITS_STRIDE": align(max(row[3] for row in model_rows), 64),
               "CONFIG_COUNT": len(config_rows), "SEGMENT_COUNT": len(segment_rows),
               "BINDING_COUNT": len(bindings), "MODEL_COUNT": len(NAMES), "SCENARIO_COUNT": len(scenarios),
               "INPUT_BYTES": len(input_data), "OUTPUT_BYTES": output_bytes, "RELOCATION_BYTES": len(relocs),
               "SHARED_BYTES": target.shared_spm_bytes, "GLOBAL_EVENTS": target.global_events,
               "SHARED_BASE": target.shared_spm_base}
    (directory / "assets.h").write_text("".join(f"#define {key} {value}u\n" for key, value in defines.items()))
    (directory / "input.bin").write_bytes(input_data)
    metadata = {"models": model_info, "scenarios": scenarios, "output_bytes": output_bytes,
                "packed_bytes": {key: len(data) for key, (data, _) in payloads.items()}}
    (directory / "plan.json").write_text(json.dumps(metadata, indent=2) + "\n")


def read_window(result, offset, streams):
    values = WINDOW.unpack_from(result, offset)
    metrics = dict(zip(METRICS, values[:8], strict=True))
    metrics["streams"] = {}
    for i, name in enumerate(NAMES):
        fields = values[8 + i * 5:13 + i * 5]
        if name not in streams:
            if any(fields):
                raise ValueError("unexpected report for inactive stream")
            continue
        flow = dict(zip(STREAM_METRICS, fields, strict=True))
        count, first, last = flow["completed_iters"], flow["first_done_cycle"], flow["last_done_cycle"]
        if (flow["hash_mismatches"] or flow["completed_segs"] != metrics["window_groups"]
                or not 0 <= first <= last <= metrics["window_cycles"]
                or (count >= 2 and last == first)):
            raise ValueError(f"{name}: inconsistent window report {flow}")
        flow["avg_iter_cycles"] = (last - first) / (count - 1) if count >= 2 else None
        metrics["streams"][name] = flow
    window = metrics["window_cycles"]
    for key in ("device", "bind", "merge", "submit", "ack"):
        metrics[f"{key}_pct"] = 100 * metrics[f"{key}_cycles"] / window if window else None
    return metrics


def solo_key(name, resource):
    return name, resource["mask"], resource["lease_mib"], resource["lease_offset"], resource["event_base"]


def compare_solo(window, streams, solos):
    ratios = []
    for name, resource in streams.items():
        flow = window["streams"][name]
        solo = solos.get(solo_key(name, resource))
        avg = flow["avg_iter_cycles"]
        flow["solo_iter_cycles"] = solo
        flow["relative_throughput"] = solo / avg if solo is not None and avg is not None else None
        ratios.append(flow["relative_throughput"])
    window["weighted_speedup"] = sum(ratios) if all(ratio is not None for ratio in ratios) else None


def read_report(meta, result):
    if len(result) != meta["output_bytes"]:
        raise ValueError("incorrect CFOS report size")
    keys = ("magic", "run_id", "load_cycles", "total_cycles", "load_writes", "done", "error",
            "failed_case", "status", "cause", "member", "subprogram", "pc", "failed_phase")
    report = dict(zip(keys, REPORT.unpack_from(result), strict=True))
    if report["magic"] != MAGIC:
        raise ValueError("invalid CFOS report signature")
    if report["error"] or report["done"] != len(meta["scenarios"]):
        raise ValueError(f"incomplete board report {report}")
    references = {model["name"]: model for model in meta["models"]}
    baseline, cases = {}, []
    for case in meta["scenarios"]:
        if len(case["outputs"]) == 1:
            name, offset = next(iter(case["outputs"].items()))
            baseline.setdefault(name, result[offset:offset + 2 * references[name]["output_cols"]])
    for i, case in enumerate(meta["scenarios"]):
        offset = REPORT.size + i * CASE_BYTES
        resources = case["phases"]
        window = read_window(result, offset, resources[0])
        if any(flow["completed_iters"] < case["min_iters"] for flow in window["streams"].values()):
            raise ValueError(f"{case['name']}: minimum window iterations not met")
        phases = [read_window(result, offset + (k + 1) * WINDOW.size, streams)
                  for k, streams in enumerate(resources)]
        switch = None
        if len(phases) == 2:
            minimums = (case["switch_after"], case["min_iters"] - case["switch_after"])
            for phase, minimum in zip(phases, minimums, strict=True):
                if any(flow["completed_iters"] < minimum for flow in phase["streams"].values()):
                    raise ValueError(f"{case['name']}: minimum phase iterations not met")
            if any(sum(phase[key] for phase in phases) != window[key] for key in METRICS):
                raise ValueError(f"{case['name']}: inconsistent phase totals")
            switch = dict(zip(SWITCH_METRICS, SWITCH.unpack_from(result, offset + 3 * WINDOW.size), strict=True))
            if switch["group"] != phases[0]["window_groups"]:
                raise ValueError(f"{case['name']}: invalid switch boundary")
        scores, signatures = {}, {}
        for name, offset in case["outputs"].items():
            model = references[name]
            raw = result[offset:offset + 2 * model["output_cols"]]
            actual, expected = export.reference(raw), export.reference(bytes.fromhex(model["reference_hex"]))
            if not all(map(math.isfinite, actual)):
                raise ValueError(f"{case['name']}/{name}: non-finite logits")
            differences = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
            top1 = max(range(len(actual)), key=actual.__getitem__)
            reference = max(range(len(expected)), key=expected.__getitem__)
            mae, maximum = sum(differences) / len(actual), max(differences)
            if top1 != reference or mae > 0.01 or maximum > 0.05:
                raise ValueError(f"{case['name']}/{name}: Top-1 {top1}/{reference}, MAE {mae}, max {maximum}")
            scores[name] = {"top1": top1, "reference_top1": reference, "mae": mae, "max_error": maximum}
            signatures[name] = hashlib.sha256(raw).hexdigest()
            if name in baseline and raw != baseline[name]:
                raise ValueError(f"{case['name']}/{name}: logits differ from the solo baseline")
        cases.append({"name": case["name"], **window, "resources": resources,
                      "phases": phases if switch is not None else [], "switch_costs": switch,
                      "scores": scores, "logits_sha256": signatures})
    solos = {}
    for case in cases:
        if len(case["streams"]) == 1 and len(case["resources"]) == 1:
            name, resources = next(iter(case["resources"][0].items()))
            solos[solo_key(name, resources)] = case["streams"][name]["avg_iter_cycles"]
    for case in cases:
        if len(case["streams"]) != 2:
            continue
        if case["phases"]:
            for phase, resources in zip(case["phases"], case["resources"], strict=True):
                compare_solo(phase, resources, solos)
        else:
            compare_solo(case, case["resources"][0], solos)
    return report, cases


def run(build, timeout, dry_run=False, session=None):
    assets = build / "online"
    meta = json.loads((assets / "plan.json").read_text())
    app = assets / "app.elf"
    run_dir = build / "runs" / uuid4().hex[:12]
    cfos = [str(CFOS / ".venv/bin/python"), str(CFOS / "cfos.py")]
    command = [*cfos, "--timeout", str(timeout),
               "run", str(app), "--harts", "1", "--input", str(assets / "input.bin"),
               "--output-bytes", str(meta["output_bytes"])]
    if dry_run:
        subprocess.run([*command, "--dry-run"], cwd=CFOS, check=True)
        return
    status = subprocess.run([*cfos, "status"], cwd=CFOS, text=True, capture_output=True, check=True).stdout
    observed = re.search(r"session=(0x[0-9a-f]+)", status)
    if observed is None or "READY" not in status.splitlines():
        raise ValueError(f"CFOS session is unavailable: {status.strip()}")
    if session is not None and int(session, 0) != int(observed[1], 0):
        raise ValueError(f"expected CFOS session {session}, got {observed[1]}")
    session = observed[1]
    run_dir.mkdir(parents=True)
    (run_dir / "plan.json").write_text((assets / "plan.json").read_text())
    result = run_dir / "result.bin"
    print(f"Board run directory {run_dir}", flush=True)
    start = monotonic()
    with (run_dir / "cfos.log").open("w") as log:
        completed = subprocess.run([*command, "--output", str(result)], cwd=CFOS, stdout=log, stderr=subprocess.STDOUT)
    record = {"board_session": session, "elf_sha256": hashlib.sha256(app.read_bytes()).hexdigest(),
              "host_seconds": monotonic() - start, "cfos_exit": completed.returncode}
    try:
        if completed.returncode:
            raise ValueError((run_dir / "cfos.log").read_text().strip())
        report, cases = read_report(meta, result.read_bytes())
        record.update({"clock": "Rocket rdcycle", "report": report, "cases": cases})
        for case in cases:
            print(f"{case['name']} · {case['window_cycles']} cycles, {case['window_groups']} groups, "
                  f"{case['device_pct']:.2f}% device, {case['bind_pct']:.2f}% bind, {case['merge_pct']:.2f}% merge")
            for name, flow in case["streams"].items():
                avg = flow["avg_iter_cycles"]
                solo = flow.get("solo_iter_cycles")
                comparison = f", solo {solo:.1f}" if solo is not None else ""
                print(f"  {name} · {flow['completed_iters']} iters, "
                      + (f"{avg:.1f} cycles/iter{comparison}" if avg is not None else "cycles/iter unavailable"))
            for phase, entry in enumerate(case["phases"], 1):
                averages = ", ".join(f"{name} {flow['avg_iter_cycles']} co / {flow['solo_iter_cycles']} solo"
                                     for name, flow in entry["streams"].items())
                print(f"  phase {phase} · {entry['window_cycles']} cycles, {averages}")
                if entry["weighted_speedup"] is not None:
                    print(f"  phase {phase} Weighted Speedup {entry['weighted_speedup']:.4f}")
            if case.get("weighted_speedup") is not None:
                print(f"  Weighted Speedup {case['weighted_speedup']:.4f}")
            if case["switch_costs"] is not None:
                print(f"  switch {case['switch_costs']}")
    except ValueError as error:
        record["error"] = str(error)
        raise
    finally:
        (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=DEFAULT_BUILD)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("pack")
    make.add_argument("--models", type=Path)
    make.add_argument("--data", type=Path, default=Path.home() / "proj/SimpleNNs/for_npu")
    make.add_argument("--samples", type=int, nargs=2, default=[0, 0])
    make.add_argument("--cases", nargs="+", choices=default_cases())
    make.add_argument("--warmup-iters", type=int, default=1)
    make.add_argument("--min-iters", type=int, default=10)
    board = sub.add_parser("run")
    board.add_argument("--timeout", type=int, default=3600)
    board.add_argument("--session")
    board.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build = args.build.resolve()
    if args.command == "pack":
        pack_assets(build, args.models or build / "models", args.data, args.samples, args.cases,
                    args.warmup_iters, args.min_iters)
    else:
        run(build, args.timeout, args.dry_run, args.session)


if __name__ == "__main__":
    main()
