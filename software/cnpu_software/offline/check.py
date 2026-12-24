"""Audit and run a model package offline against its exported reference."""
import argparse
import math
from pathlib import Path
import struct

import numpy as np

from .backend.binder import ImageBinder, Lease, RELOCATION, physical_cores
from .backend.program import EVENT, WEIGHTS, WORK
from .backend.resources import Limits, MIB, mib_bytes
from .backend.target import Target
from .bundle import load_bundle, program_images
from .models import MODELS, export
from .sim.interpreter import Interpreter


def load_bindings(machine, programs, relocations, image_records, binding_records):
    images = program_images(programs, image_records)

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


def choose_variant(segment, cores, capacity, spatial_reduction=False):
    matching = [variant for variant in segment["variants"]
                if variant["core_count"] == cores and capacity in variant["shared_spm_lease_bytes"]]
    if not matching:
        raise ValueError(f"no variant for {cores} cores and {capacity} SharedSPM bytes")
    spatial = [variant for variant in matching if variant.get("reduction") == "spatial"]
    variant, = spatial if spatial_reduction and spatial else [
        entry for entry in matching if entry.get("reduction") != "spatial"]
    return variant


def bind_variant(machine, bindings, variant, selected, lease, event_base=0):
    def decode(binding_id, *, shared=False):
        if not 0 <= binding_id < len(bindings):
            raise ValueError("invalid binding index")
        binder = bindings[binding_id]
        event_count = variant.get("event_count", 0)
        needs_spm = variant["shared_spm_bytes"] != 0
        if needs_spm:
            if lease is None or lease.size < variant["shared_spm_bytes"]:
                raise ValueError("SharedSPM program requires a lease")
            binder.bind_lease(machine.target, lease, event_base, event_count)
        else:
            binder.bind({EVENT: event_base})
        return machine.decode(binder.image, binder.hbm_sites, lease=lease if needs_spm else None,
                              shared=shared, local_sites=binder.local_sites, event_sites=binder.event_sites,
                              event_range=(event_base, event_count))

    group = {core: decode(role["binding"]) for core, role in zip(selected, variant["roles"])}
    shared = decode(variant["shared_binding"], shared=True) if variant["dma_required"] else None
    return group, shared


def check_bundle(model_name, source, package, samples, *, expected_target, counts=None, masks=None,
                 capacities=None, shared_base=None, resources=None, seed=0, spatial_reduction=False, limits=None,
                 audit_only=False, resource_defaults=None):
    if counts and any(not 1 <= n <= expected_target.cores for n in counts):
        raise ValueError(f"core counts must be between 1 and {expected_target.cores}")
    adapter = MODELS[model_name]
    checkpoint_limits = getattr(adapter, "CHECKPOINT_MAX_ERRORS", {})
    manifest = adapter.read_manifest(source)
    bundle, payloads, physical, compiled_limits, _ = load_bundle(
        package, model=model_name, source=source, expected_target=expected_target)
    if limits is not None and limits != compiled_limits:
        raise ValueError("bundle SRAM limits differ from the selected profile")
    target = compiled_limits.effective_target(physical)
    weights, programs, relocations = (payloads[name] for name in ("weights.bin", "programs.bin", "relocations.bin"))
    cache = bundle.get("kv_cache")
    if cache and not audit_only and (cache["prefix"] or cache["append"] != manifest["input_shape"][0]
                                     or not cache.get("emit_logits", True)):
        raise ValueError("use the Llama sequence Validator for partial or cache-only windows")
    tensors = bundle["tensors"]
    src, dst = tensors[bundle["input"]], tensors[bundle["output"]]
    input_buffer = bytearray(src["rows"] * src["pitch"])
    work = bytearray(bundle["work_bytes"])
    output = bytearray(dst["rows"] * dst["pitch"])
    machine = Interpreter(target, (weights, input_buffer, work, output))
    bindings = load_bindings(machine, programs, relocations, bundle["images"], bundle["bindings"])
    base = target.shared_spm_base if shared_base is None else shared_base
    if resource_defaults and not (masks or resources):
        full = resource_defaults == "full"
        counts = counts or ([target.cores] if full else range(1, target.cores + 1))
        capacities = capacities or ([compiled_limits.shared_spm_pool_bytes] if full
                                    else compiled_limits.shared_spm_lease_sizes_bytes)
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
            mask, capacity, base, event_base = schedule[index % len(schedule)]
            selected = physical_cores(mask, target.cores)
            try:
                variant = choose_variant(segment, len(selected), capacity, spatial_reduction)
                dma_required = variant["dma_required"]
                if (dma_required not in (0, 1) or not 0 < len(variant["roles"]) <= len(selected)
                        or not 0 <= variant["shared_spm_bytes"] <= capacity):
                    raise ValueError("invalid resource variant")
                lease = Lease(base, capacity) if capacity else None
                if lease is not None:
                    lease.values(target, event_base, variant.get("event_count", 0))
                events = variant.get("event_count", 0)
                expected_events = len(variant["roles"]) * (2 if variant.get("reduction") == "spatial" else 1) + 1
                if variant.get("resident_bytes", 0):
                    expected_events += 1
                if not 0 <= events <= target.global_events:
                    raise ValueError("invalid event requirement")
                if dma_required:
                    if not variant["shared_spm_bytes"] or events != expected_events:
                        raise ValueError("invalid SharedSPM resources")
                elif "shared_binding" in variant:
                    raise ValueError("Core-only task has a SharedSPM DMA binding")

                group, shared = bind_variant(machine, bindings, variant, selected, lease, event_base)
                tensor = tensors[segment["output"]]
                inputs = [(WEIGHTS, 0, len(weights))]
                if cache and cache["prefix"]:
                    history_bytes = cache["prefix"] * cache["pitch"]
                    inputs.extend((WORK, offset, offset + history_bytes) for offset in cache["offsets"].values())
                resident = set(variant.get("resident_tensors", ()))
                prefixes = variant.get("resident_prefix_rows", {})
                names = [name for name in segment.get("stage_outputs", (segment["output"],)) if name not in resident]

                def extent(name):
                    t = tensors[name]
                    return (t["region"], t["offset"] + prefixes.get(name, 0) * t["pitch"],
                            t["offset"] + t["rows"] * t["pitch"])

                extra = [extent(name) for name in names if name != segment["output"]]
                scratch = [extent(name) for name in segment.get("temporaries", ()) if name not in resident]
                inputs.extend(map(extent, segment["inputs"]))
                inputs.extend(extra)
                inputs.extend(scratch)
                machine.audit_group(group, tensor["region"], tensor["offset"],
                                    tensor["rows"] * tensor["pitch"], inputs=inputs, shared=shared,
                                    extra_outputs=extra, temporaries=scratch)
                stages.append((name, names, group, shared, prefixes))
                active_masks.add(sum(1 << core for core in group))
            except (ValueError, KeyError, IndexError, struct.error) as error:
                raise ValueError(f"{name}: {error}") from error
        requested = ",".join(f"{mask:#x}:{capacity / MIB:g}MiB@{base:#x}/event{event}"
                             for mask, capacity, base, event in schedule)
        active = ",".join(hex(mask) for mask in sorted(active_masks))
        print(f"{model_name} masks {requested}: audited {len(stages)} segments (active: {active})", flush=True)
        if not audit_only:
            run_samples(machine, adapter, source, manifest, tensors, src, dst, stages, samples,
                        input_buffer, work, output, checkpoint_limits, seed,
                        validation_layers=bundle.get("validation_layers"))


def run_samples(machine, adapter, source, manifest, tensors, src, dst, stages, samples,
                input_buffer, work, output, checkpoint_limits, seed, *, validation_layers=None):
    for sample in samples:
        raw = export.read_sample(source, manifest, "inputs", sample)
        input_buffer[:] = export.pack_input(adapter, raw, src)
        if validation_layers is not None:
            checkpoints, reference = adapter.validator_reference(source, manifest, raw)
        else:
            checkpoints = (adapter.sample_checkpoints(source, manifest, sample)
                           if hasattr(adapter, "sample_checkpoints")
                           else adapter.reference_checkpoints(source, manifest, raw))
            reference = export.reference(export.read_sample(source, manifest, "reference", sample))
        work[:] = b"\x00\x7e" * (len(work) // 2)
        output[:] = b"\x00\x7e" * (len(output) // 2)
        for index, (name, outputs, group, shared, prefixes) in enumerate(stages):
            try:
                machine.execute_group(group, shared=shared, seed=seed + index)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{name}: {error}") from error
            for output_name in outputs:
                tensor = tensors[output_name]
                data = work if tensor["region"] == WORK else output
                for row in range(prefixes.get(output_name, 0), tensor["rows"]):
                    base = tensor["offset"] + row * tensor["pitch"]
                    values = struct.unpack_from(f"<{tensor['cols']}e", data, base)
                    if not all(map(math.isfinite, values)):
                        raise ValueError(f"{output_name}: non-finite or unwritten output in row {row}")
                if output_name in checkpoints:
                    actual = np.ndarray((tensor["rows"], tensor["cols"]), dtype="<f2",
                                        buffer=data, offset=tensor["offset"], strides=(tensor["pitch"], 2))
                    expected = checkpoints.pop(output_name)
                    if actual.shape != expected.shape:
                        raise ValueError(f"{output_name}: checkpoint shape mismatch")
                    error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
                    print(f"sample {sample} {output_name}: MAE {error.mean():.6g}, max {error.max():.6g}", flush=True)
                    if error.mean() > 0.01 or error.max() > checkpoint_limits.get(output_name, 0.05):
                        raise ValueError(f"{output_name}: checkpoint comparison failed")
        if checkpoints:
            raise ValueError(f"missing checkpoints: {', '.join(checkpoints)}")
        logits = struct.unpack_from(f"<{dst['cols']}e", output)
        mae = sum(abs(a - float(b)) for a, b in zip(logits, reference, strict=True)) / len(logits)
        max_error = max(abs(a - float(b)) for a, b in zip(logits, reference, strict=True))
        top1 = max(range(len(logits)), key=logits.__getitem__)
        ref_top1 = max(range(len(reference)), key=reference.__getitem__)
        print(f"sample {sample}: top-1 {top1} (reference {ref_top1}), MAE {mae:.6g}, max {max_error:.6g}", flush=True)
        if top1 != ref_top1 or mae > 0.01 or max_error > 0.05:
            raise ValueError(f"sample {sample}: reference comparison failed")


def parse_resources(value):
    try:
        fields = value.split(":")
        if len(fields) not in (3, 4):
            raise ValueError
        mask, capacity, base, *event = fields
        return int(mask, 0), mib_bytes(capacity), int(base, 0), int(event[0], 0) if event else 0
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected MASK:MIB:BASE[:EVENT_BASE]") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--samples", type=int, nargs="+", default=[0])
    resources = parser.add_mutually_exclusive_group()
    resources.add_argument("--core-counts", type=int, nargs="+")
    resources.add_argument("--core-masks", type=lambda value: int(value, 0), nargs="+")
    resources.add_argument("--resources", type=parse_resources, nargs="+")
    parser.add_argument("--shared-spm-mib", type=mib_bytes, nargs="+")
    parser.add_argument("--shared-spm-base", type=lambda value: int(value, 0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spatial-reduction", action="store_true")
    parser.add_argument("--limits", type=Path)
    parser.add_argument("--resource-defaults", choices=("all", "full"),
                        help="default to all core counts and leases, or the full core count and SRAM pool")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    profile = args.bundle.parent.parent / "resources.json"
    limits = args.limits or (profile if profile.is_file() else None)
    check_bundle(args.model, args.data, args.bundle, args.samples,
                 counts=args.core_counts, masks=args.core_masks, capacities=args.shared_spm_mib,
                 shared_base=args.shared_spm_base, resources=args.resources, seed=args.seed,
                 spatial_reduction=args.spatial_reduction, limits=Limits.load(limits) if limits else None,
                 expected_target=Target.load(args.target), audit_only=args.audit_only,
                 resource_defaults=args.resource_defaults)


if __name__ == "__main__":
    main()
