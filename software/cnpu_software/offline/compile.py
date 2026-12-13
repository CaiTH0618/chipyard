"""Compile a supported export into a relocatable CNPU model package."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .backend.audit import private_end
from .backend.kernels.matmul import Tensor
from .backend.kernels import reduction
from .backend.binder import write_relocations
from .backend.program import INPUT, OUTPUT, SHARED_BUS, WORK, Program
from .backend.resources import Limits
from .backend.schedule import prefer_shared, stage_inputs
from .backend.segments import compose, partition_stages, place_activations
from .backend.target import Target, align
from .backend.tiling import partition
from .bundle import BUNDLE_KIND, PAYLOADS
from .models import MODELS


def compile_bundle(model_name, source, target, output, *, fuse=True, layout="resident", limits=None):
    limits = limits if limits is not None else Limits()
    physical = target
    target = limits.effective_target(physical)
    capacities = limits.shared_spm_lease_sizes_bytes
    adapter = MODELS[model_name]
    manifest = adapter.read_manifest(source)
    stages = adapter.lower(source, manifest, fuse=fuse)
    rows, channels = adapter.input_geometry(manifest)
    input_name = manifest["graph_input"]
    output_name = manifest["graph_output"]
    tensors = {input_name: Tensor(rows, channels, INPUT)}
    weights_data = bytearray()
    weight_offsets = {}

    def weight(data):
        data = bytes(data)
        if data not in weight_offsets:
            offset = align(len(weights_data), max(target.dma_beat, target.mxu_beats[1]))
            weights_data.extend(bytes(offset - len(weights_data)))
            weights_data.extend(data)
            weight_offsets[data] = offset
        return weight_offsets[data]

    segments = []
    images = []
    image_ids = {}
    bindings = []
    binding_ids = {}
    work_bytes = 0
    temporaries = {stage.name + ".partial": Tensor(stage.rows, stage.temporary_cols, WORK)
                   for stage in stages if getattr(stage, "temporary_cols", 0)}
    # Each temporary is private to one stage, so all stages can reuse the same HBM span.
    tensors.update(temporaries)
    work_bytes = max((tensor.size(target) for tensor in temporaries.values()), default=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compile-", dir=output.parent) as tmp:
        staging = Path(tmp)
        with (staging / "programs.bin").open("wb") as programs, (staging / "relocations.bin").open("wb") as relocs:
            def store(program):
                image, relocations = program.seal()
                peak = private_end(image, target, shared=program.shared)
                digest = hashlib.sha256(image).digest()
                if digest not in image_ids:
                    image_ids[digest] = len(images)
                    images.append({"offset": programs.tell(), "bytes": len(image)})
                    programs.write(image)
                image_id = image_ids[digest]
                key = (image_id, tuple(relocations))
                if key not in binding_ids:
                    binding_ids[key] = len(bindings)
                    bindings.append({"image": image_id, "private_spad_end": peak,
                                     "relocations": write_relocations(relocs, relocations)})
                return binding_ids[key]

            if layout != "short":
                parts = partition_stages(stages, adapter.SEGMENT_CUTS)
                for stage in stages:
                    region = OUTPUT if stage.name == output_name else WORK
                    dst = Tensor(stage.rows, stage.cols, region, work_bytes if region == WORK else 0)
                    if region == WORK:
                        work_bytes += dst.size(target)
                    tensors[stage.name] = dst
                last_use = {name: i for i, part in enumerate(parts) for stage in part for name in stage.inputs}
                for i, part in enumerate(parts):
                    outputs = [stage.name for stage in part]
                    inside = set(outputs)
                    upstream = sorted({src for stage in part for src in stage.inputs if src not in inside})
                    live_out = [name for name in outputs if last_use.get(name, -1) > i or name == output_name]
                    external = set(live_out) | adapter.CHECKPOINTS
                    variants = []
                    for cores in range(1, target.cores + 1):
                        plans = {}
                        for capacity in capacities:
                            placed, peak = place_activations(part, tensors, target, external, capacity if layout == "resident" else 0)
                            key = tuple(placed.items())
                            if key not in plans:
                                composed = compose(part, target, weight, {**tensors, **placed}, cores)
                                variant = {
                                    "core_count": cores, "shared_spm_lease_bytes": [], "shared_spm_bytes": peak,
                                    "dma_required": 0, "event_count": cores if len(part) > 1 else 0,
                                    "roles": [{"binding": store(program)} for program in composed],
                                    "resident_tensors": [name for name, tensor in placed.items()
                                                         if not tensor.shared_rows or tensor.shared_rows == tensor.rows],
                                }
                                prefixes = {name: tensor.shared_rows for name, tensor in placed.items()
                                            if 0 < tensor.shared_rows < tensor.rows}
                                if prefixes:
                                    variant["resident_prefix_rows"] = prefixes
                                plans[key] = variant
                                variants.append(variant)
                            plans[key]["shared_spm_lease_bytes"].append(capacity)
                    segments.append({"name": part[-1].name, "nodes": [n for st in part for n in st.nodes],
                                     "inputs": upstream, "output": outputs[-1], "stage_outputs": outputs,
                                     "live_out": live_out, "variants": variants})
                    scratch = [name + ".partial" for name in outputs if name + ".partial" in temporaries]
                    if scratch:
                        segments[-1]["temporaries"] = scratch
            else:
                for stage in stages:
                    if stage.name == output_name:
                        dst = Tensor(stage.rows, stage.cols, OUTPUT)
                    else:
                        dst = Tensor(stage.rows, stage.cols, WORK, work_bytes)
                        work_bytes += dst.size(target)
                    variants = []
                    emitted = {}
                    for cores in range(1, target.cores + 1):
                        tiles = stage.tiles(target, cores)
                        direct = []
                        roles = []
                        for tile in tiles:
                            if tile not in emitted:
                                program = Program(target)
                                stage.emit(program, weight, tensors, dst, tile)
                                emitted[tile] = program, store(program)
                            program, binding = emitted[tile]
                            direct.append(program)
                            roles.append({"binding": binding, "tile": asdict(tile)})
                        direct_variant = {"core_count": cores, "shared_spm_lease_bytes": [0],
                                          "shared_spm_bytes": 0, "dma_required": 0, "roles": roles}
                        variants.append(direct_variant)
                        recipes = []
                        if target.shared_spm_bytes and prefer_shared(direct, dst, postprocess=stage.postprocess):
                            recipes.append(("channel", tiles, direct, 0))
                        else:
                            direct_variant["shared_spm_lease_bytes"].extend(capacities[1:])
                        if stage.reduction and cores > 1 and target.shared_spm_bytes:
                            src = tensors[stage.src]
                            row_tiles = partition(src.rows, dst.cols, cores, row_grain=target.mxu_shape[0],
                                                  col_grain=dst.pitch(target) // 2)
                            pitch, reserved = reduction.layout(target, dst, len(row_tiles), stage.reduction)
                            partial = []
                            for role, tile in enumerate(row_tiles):
                                program = Program(target)
                                result = Tensor(1, dst.cols, SHARED_BUS, role * pitch)
                                if stage.reduction == "avg":
                                    stage.emit(program, weight, tensors, result, tile, partial=True)
                                else:
                                    stage.emit(program, weight, tensors, result, tile)
                                partial.append(program)
                            reduction.merge(partial, dst, src.rows, stage.reduction)
                            recipes.append(("spatial", row_tiles, partial, reserved))
                        for kind, recipe_tiles, recipe, reserved in recipes:
                            distinct = {}
                            transfers = [size * rows for program in recipe
                                         for _, _, _, size, rows, _ in program.staged_loads.values()]
                            minimum = reserved + 2 * max(transfers)
                            for capacity in capacities[1:]:
                                if capacity < minimum:
                                    if kind == "channel":
                                        direct_variant["shared_spm_lease_bytes"].append(capacity)
                                    continue
                                staged = [deepcopy(program) for program in recipe]
                                events = len(staged) * (2 if reserved else 1) + 1
                                shared, peak = stage_inputs(staged, capacity, depth=2, reserved=reserved,
                                                            resident_event=events)
                                shared_binding = store(shared)
                                core_bindings = tuple(store(program) for program in staged)
                                key = (peak, shared_binding, core_bindings)
                                if key in distinct:
                                    distinct[key]["shared_spm_lease_bytes"].append(capacity)
                                    continue
                                variant = {"core_count": cores, "shared_spm_lease_bytes": [capacity],
                                           "shared_spm_bytes": peak, "dma_required": 1, "input_ring_depth": 2,
                                           "reduction": kind, "shared_binding": shared_binding,
                                           "event_count": events + bool(shared.resident_bytes),
                                           "resident_bytes": shared.resident_bytes,
                                           "roles": [{"binding": binding, "tile": asdict(tile)}
                                                     for binding, tile in zip(core_bindings, recipe_tiles, strict=True)]}
                                variants.append(variant)
                                distinct[key] = variant
                    segments.append({"name": stage.name, "nodes": stage.nodes, "inputs": stage.inputs,
                                     "output": stage.name, "variants": variants})
                    scratch = stage.name + ".partial"
                    if scratch in temporaries:
                        segments[-1]["temporaries"] = [scratch]
                    tensors[stage.name] = dst
        (staging / "weights.bin").write_bytes(weights_data)
        bundle = {
            "kind": BUNDLE_KIND, "model": model_name,
            "source_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
            "checkpoint_sha256": manifest.get("checkpoint_sha256"), "target": asdict(physical), "resources": limits.record(),
            "resources_sha256": limits.digest(),
            "work_bytes": work_bytes, "neighbor_fusion": fuse, "segment_layout": layout,
            "input": input_name, "output": output_name, "layout": "row_major_fp16",
            "sha256": {name: hashlib.sha256((staging / name).read_bytes()).hexdigest()
                        for name in PAYLOADS},
            "tensors": {name: {**asdict(tensor), "pitch": tensor.pitch(target)}
                        for name, tensor in tensors.items()},
            "segments": segments, "images": images, "bindings": bindings,
        }
        (staging / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
        output.mkdir(exist_ok=True)
        for name in (*PAYLOADS, "bundle.json"):
            (staging / name).replace(output / name)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-neighbor-fusion", action="store_true")
    parser.add_argument("--segment-layout", choices=("short", "hbm", "resident"), default="resident")
    parser.add_argument("--limits", type=Path)
    args = parser.parse_args()
    profile = args.output.parent.parent / "resources.json"
    limits = Limits.load(args.limits or (profile if profile.is_file() else None))
    bundle = compile_bundle(args.model, args.data, Target.load(args.target), args.output,
                            fuse=not args.no_neighbor_fusion, layout=args.segment_layout, limits=limits)
    print(f"{args.model}: {len(bundle['segments'])} segments, {len(bundle['images'])} unique images in {args.output}")


if __name__ == "__main__":
    main()
