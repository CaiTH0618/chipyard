"""Audit and run a model package offline against its exported reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from .backend.binder import ImageBinder, Lease, RELOCATION, physical_cores
from .backend.program import WEIGHTS, WORK
from .backend.target import Target
from .models import MODELS, export
from .sim.interpreter import Interpreter


def load_bindings(machine, programs, relocations, image_records, binding_records):
    images = []
    pc = 0
    for record in image_records:
        end = pc + record["bytes"]
        if record["offset"] != pc or not pc < end <= len(programs):
            raise ValueError("invalid image range")
        images.append(memoryview(programs)[pc:end])
        pc = end
    if pc != len(programs):
        raise ValueError("unused program bytes")

    bindings = []
    relocation_offset = 0
    values = dict(enumerate(machine.bases))
    for record in binding_records:
        for group in record["relocations"]:
            if group["offset"] != relocation_offset:
                raise ValueError("invalid relocation slice offset")
            relocation_offset += group["count"] * RELOCATION.size
        image_id = record["image"]
        if not 0 <= image_id < len(images):
            raise ValueError("invalid binding image index")
        binder = ImageBinder(bytearray(images[image_id]), relocations, record["relocations"])
        binder.bind(values)
        bindings.append(binder)
    if relocation_offset != len(relocations):
        raise ValueError("unused relocation bytes")
    return bindings


def choose_variant(segment, cores, mib, spatial_reduction=False):
    matching = [variant for variant in segment["variants"]
                if variant["core_count"] == cores and mib in variant["shared_spm_mib"]]
    spatial = [variant for variant in matching if variant.get("reduction") == "spatial"]
    variant, = spatial if spatial_reduction and spatial else [
        entry for entry in matching if entry.get("reduction") != "spatial"]
    return variant


def bind_variant(machine, bindings, variant, selected, lease, event_base=0):
    def decode(binding_id, *, shared=False):
        if not 0 <= binding_id < len(bindings):
            raise ValueError("invalid binding index")
        binder = bindings[binding_id]
        if variant["dma_required"]:
            if lease is None:
                raise ValueError("SharedSPM program requires a lease")
            binder.bind_lease(machine.target, lease, event_base, variant["event_count"])
        return machine.decode(binder.image, binder.hbm_sites, lease=lease if variant["dma_required"] else None,
                              shared=shared, local_sites=binder.local_sites, event_sites=binder.event_sites)

    group = {core: decode(role["binding"]) for core, role in zip(selected, variant["roles"])}
    shared = decode(variant["shared_binding"], shared=True) if variant["dma_required"] else None
    return group, shared


def check_bundle(model_name, source, package, samples, *, counts=None, masks=None,
                 capacities=None, shared_base=None, resources=None, seed=0, spatial_reduction=False):
    adapter = MODELS[model_name]
    checkpoint_limits = getattr(adapter, "CHECKPOINT_MAX_ERRORS", {})
    manifest = adapter.read_manifest(source)
    bundle = json.loads((package / "bundle.json").read_text())
    if (bundle["model"] != model_name or bundle["format_version"] != 3
            or bundle["source_manifest_sha256"] != hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()):
        raise ValueError("model bundle and source export do not match")
    target = Target.from_record(bundle["target"])
    weights = (package / "weights.bin").read_bytes()
    programs = (package / "programs.bin").read_bytes()
    relocations = (package / "relocations.bin").read_bytes()
    for name, data in (("weights.bin", weights), ("programs.bin", programs),
                       ("relocations.bin", relocations)):
        if hashlib.sha256(data).hexdigest() != bundle["sha256"][name]:
            raise ValueError(f"{name}: package checksum mismatch")
    tensors = bundle["tensors"]
    src, dst = tensors[bundle["input"]], tensors[bundle["output"]]
    input_buffer = bytearray(src["rows"] * src["pitch"])
    work = bytearray(bundle["work_bytes"])
    output = bytearray(dst["rows"] * dst["pitch"])
    machine = Interpreter(target, (weights, input_buffer, work, output))
    bindings = load_bindings(machine, programs, relocations, bundle["images"], bundle["bindings"])
    base = target.shared_spm_base if shared_base is None else shared_base
    mask_sets = [masks] if masks else [[(1 << count) - 1] for count in counts or [1]]
    schedules = [[(mask, mib, base, 0) for mask in mask_set]
                 for mask_set in mask_sets for mib in capacities or [0]]
    if resources:
        schedules = [resources]
    for schedule in schedules:
        stages = []
        active_masks = set()
        for index, segment in enumerate(bundle["segments"]):
            name = segment["name"]
            mask, mib, base, event_base = schedule[index % len(schedule)]
            selected = physical_cores(mask, target.cores)
            try:
                variant = choose_variant(segment, len(selected), mib, spatial_reduction)
                dma_required = variant["dma_required"]
                if (dma_required not in (0, 1) or not 0 < len(variant["roles"]) <= len(selected)
                        or not 0 <= variant["shared_spm_bytes"] <= mib << 20):
                    raise ValueError("invalid resource variant")
                lease = Lease(base, mib << 20) if mib else None
                events = variant.get("event_count", 0)
                expected_events = len(variant["roles"]) * (2 if variant.get("reduction") == "spatial" else 1) + 1
                if variant.get("resident_bytes", 0):
                    expected_events += 1
                if dma_required:
                    if not variant["shared_spm_bytes"] or events != expected_events:
                        raise ValueError("invalid SharedSPM resources")
                elif events or variant["shared_spm_bytes"] or "shared_binding" in variant:
                    raise ValueError("direct task has SharedSPM resources")

                group, shared = bind_variant(machine, bindings, variant, selected, lease, event_base)
                tensor = tensors[segment["output"]]
                inputs = [(WEIGHTS, 0, len(weights))]
                for input_name in segment["inputs"]:
                    source_tensor = tensors[input_name]
                    offset = source_tensor["offset"]
                    inputs.append((source_tensor["region"], offset,
                                   offset + source_tensor["rows"] * source_tensor["pitch"]))
                machine.audit_group(group, tensor["region"], tensor["offset"],
                                    tensor["rows"] * tensor["pitch"], inputs=inputs, shared=shared)
                stages.append((name, segment["output"], group, shared))
                active_masks.add(sum(1 << core for core in group))
            except (ValueError, KeyError, IndexError, struct.error) as error:
                raise ValueError(f"{name}: {error}") from error
        requested = ",".join(f"{mask:#x}:{mib}MiB@{base:#x}/event{event}"
                             for mask, mib, base, event in schedule)
        active = ",".join(hex(mask) for mask in sorted(active_masks))
        print(f"{model_name} masks {requested}: audited {len(stages)} segments (active: {active})", flush=True)
        run_samples(machine, adapter, source, manifest, tensors, src, dst, stages, samples,
                    input_buffer, work, output, checkpoint_limits, seed)


def run_samples(machine, adapter, source, manifest, tensors, src, dst, stages, samples,
                input_buffer, work, output, checkpoint_limits, seed):
    for sample in samples:
        raw = export.read_sample(source, manifest, "inputs", sample)
        input_buffer[:] = export.pack_sample(raw, src)
        checkpoints = adapter.reference_checkpoints(source, manifest, raw)
        work[:] = b"\x00\x7e" * (len(work) // 2)
        output[:] = b"\x00\x7e" * (len(output) // 2)
        for index, (name, output_name, group, shared) in enumerate(stages):
            try:
                machine.execute_group(group, shared=shared, seed=seed + index)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{name}: {error}") from error
            tensor = tensors[output_name]
            data = work if tensor["region"] == WORK else output
            for row in range(tensor["rows"]):
                base = tensor["offset"] + row * tensor["pitch"]
                values = struct.unpack_from(f"<{tensor['cols']}e", data, base)
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"{name}: non-finite or unwritten output in row {row}")
            if name in checkpoints:
                actual = np.ndarray((tensor["rows"], tensor["cols"]), dtype="<f2",
                                    buffer=data, offset=tensor["offset"], strides=(tensor["pitch"], 2))
                expected = checkpoints.pop(name)
                if actual.shape != expected.shape:
                    raise ValueError(f"{name}: checkpoint shape mismatch")
                error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
                print(f"sample {sample} {name}: MAE {error.mean():.6g}, max {error.max():.6g}", flush=True)
                if error.mean() > 0.01 or error.max() > checkpoint_limits.get(name, 0.05):
                    raise ValueError(f"{name}: checkpoint comparison failed")
        if checkpoints:
            raise ValueError(f"missing checkpoints: {', '.join(checkpoints)}")
        logits = struct.unpack_from(f"<{dst['cols']}e", output)
        reference = export.reference(export.read_sample(source, manifest, "reference", sample))
        mae = sum(abs(a - b) for a, b in zip(logits, reference, strict=True)) / len(logits)
        max_error = max(abs(a - b) for a, b in zip(logits, reference, strict=True))
        top1 = max(range(len(logits)), key=logits.__getitem__)
        ref_top1 = max(range(len(reference)), key=reference.__getitem__)
        print(f"sample {sample}: top-1 {top1} (reference {ref_top1}), MAE {mae:.6g}, max {max_error:.6g}", flush=True)
        if top1 != ref_top1 or mae > 0.01 or max_error > 0.05:
            raise ValueError(f"sample {sample}: reference comparison failed")


def parse_resources(value):
    try:
        fields = tuple(int(field, 0) for field in value.split(":"))
        if len(fields) not in (3, 4) or fields[1] not in range(5):
            raise ValueError
        return fields if len(fields) == 4 else (*fields, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected MASK:MIB:BASE[:EVENT_BASE]") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--samples", type=int, nargs="+", default=[0])
    resources = parser.add_mutually_exclusive_group()
    resources.add_argument("--core-counts", type=int, choices=(1, 2, 3, 4), nargs="+")
    resources.add_argument("--core-masks", type=lambda value: int(value, 0), nargs="+")
    resources.add_argument("--resources", type=parse_resources, nargs="+")
    parser.add_argument("--shared-spm-mib", type=int, choices=range(5), nargs="+")
    parser.add_argument("--shared-spm-base", type=lambda value: int(value, 0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spatial-reduction", action="store_true")
    args = parser.parse_args()
    check_bundle(args.model, args.data, args.bundle, args.samples,
                 counts=args.core_counts, masks=args.core_masks, capacities=args.shared_spm_mib,
                 shared_base=args.shared_spm_base, resources=args.resources, seed=args.seed,
                 spatial_reduction=args.spatial_reduction)


if __name__ == "__main__":
    main()
