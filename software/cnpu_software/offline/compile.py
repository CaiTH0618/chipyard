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
from .backend.program import INPUT, KV_APPEND, OUTPUT, SHARED_BUS, WORK, Program
from .backend.resources import Limits
from .backend.schedule import prefer_shared, stage_inputs
from .backend.segments import compose, partition_stages, place_activations
from .backend.target import Target, align
from .backend.tiling import partition
from .bundle import BUNDLE_KIND, PAYLOADS, file_digest
from .models import MODELS


class _BundleWriter:
    """Deduplicate weights, program images and relocation bindings within one bundle."""

    def __init__(self, target, programs, relocs, weights_data, resident_weights):
        self.target = target
        self.programs = programs
        self.relocs = relocs
        self.weights_data = weights_data
        self.resident_weights = resident_weights
        self.weight_base = resident_weights.bytes if resident_weights is not None else 0
        self.alignment = max(target.dma_beat, target.mxu_beats[1])
        self.weight_offsets = {}
        self.packed_weight_blocks = {}
        self.image_ids = {}
        self.images = []
        self.binding_ids = {}
        self.bindings = []

    def weight(self, data, *, packed=False):
        key = hashlib.sha256(data).digest()
        if self.resident_weights is not None:
            if key in self.resident_weights.offsets:
                return self.resident_weights.offsets[key]
            if packed:
                raise ValueError("missing packed model weight")
        if key not in self.weight_offsets:
            offset = align(self.weights_data.tell(), self.alignment)
            self.weights_data.write(bytes(offset - self.weights_data.tell()))
            self.weights_data.write(data)
            self.weight_offsets[key] = self.weight_base + offset
        offset = self.weight_offsets[key]
        if packed and offset not in self.packed_weight_blocks:
            self.packed_weight_blocks[offset] = {"offset": offset, "bytes": len(data), "sha256": key.hex()}
        return offset

    def store(self, program):
        image, relocations = program.seal()
        peak = private_end(image, self.target, shared=program.shared)
        digest = hashlib.sha256(image).digest()
        if digest not in self.image_ids:
            self.image_ids[digest] = len(self.images)
            self.images.append({"offset": self.programs.tell(), "bytes": len(image)})
            self.programs.write(image)
        image_id = self.image_ids[digest]
        key = (image_id, tuple(relocations))
        if key not in self.binding_ids:
            self.binding_ids[key] = len(self.bindings)
            self.bindings.append({"image": image_id, "private_spad_end": peak,
                                  "relocations": write_relocations(self.relocs, relocations)})
        return self.binding_ids[key]


def _lower_model(adapter, model_name, source, physical, limits, *, fuse, validation_layers,
                 window, resident_weights, runtime_context):
    if runtime_context and (resident_weights is None or window is None or model_name != "llama_3_2_1b"
                            or window.prefix or not window.rows <= runtime_context <= adapter.CACHE_TOKENS):
        raise ValueError("runtime context requires a resident Llama template at prefix zero")
    manifest = adapter.read_manifest(source)
    features = {}
    if validation_layers is not None:
        features["validation_layers"] = validation_layers
    if window is not None:
        features["window"] = window
    if resident_weights is None:
        # The fused vision kernels rely on legacy spatial and strided MXU modes.
        # Use their individual stages when generating shaped programs.
        fused = fuse and not (physical.shaped and model_name in ("vit_b_16", "mobilenet_v2"))
        stages = adapter.lower(source, manifest, fuse=fused, **features)
    else:
        if (model_name != "llama_3_2_1b" or window is None or validation_layers is not None
                or (source, physical, limits) != resident_weights.contract):
            raise ValueError("resident weights require a matching full-model Llama window")
        stages = list(resident_weights.lower(window, runtime_context=runtime_context))
    return manifest, stages


def _partition_model(adapter, stages, *, serve, runtime_context):
    cuts = {stage.name for stage in stages[:-1]}
    split = getattr(adapter, "SERVE_CUTS", adapter.SEGMENT_CUTS) if serve else adapter.SEGMENT_CUTS
    if serve and not set(split) <= cuts:
        raise ValueError("missing service subgraph boundary")
    if runtime_context:
        boundaries = set(split) | set(adapter.ATTENTION_CUTS)
        for i, stage in enumerate(stages):
            if stage.kind == "scaled_dot_product_attention":
                boundaries.update((stages[i - 1].name, stage.name))
        split = [stage.name for stage in stages if stage.name in boundaries]
    return partition_stages(stages, (name for name in split if name in cuts))


def _place_outputs(stages, target, tensors, work_bytes, output_name, cache, window, adapter, runtime_context):
    for stage in stages:
        region = OUTPUT if stage.name == output_name else WORK
        if stage.name in cache:
            dst = Tensor(stage.rows, stage.cols, KV_APPEND if runtime_context else WORK,
                         cache[stage.name] + window.prefix * adapter.CACHE_PITCH)
        else:
            dst = Tensor(stage.rows, stage.cols, region, work_bytes if region == WORK else 0)
        if region == WORK and stage.name not in cache:
            work_bytes += (Tensor(adapter.TOKENS, stage.cols, WORK).size(target)
                           if runtime_context else dst.size(target))
        tensors[stage.name] = dst
    return work_bytes


def _segment_variants(part, target, tensors, external, requested, layout, program_options, writer):
    """Leases with identical activation placement share one set of programs."""
    variants = []
    for cores, leases in requested.items():
        plans = {}
        for capacity in leases:
            placed, peak = place_activations(part, tensors, target, external, capacity if layout == "resident" else 0)
            key = tuple(placed.items())
            if key not in plans:
                composed = compose(part, target, writer.weight, {**tensors, **placed}, cores, **program_options)
                variant = {
                    "core_count": cores, "shared_spm_lease_bytes": [], "shared_spm_bytes": peak,
                    "dma_required": 0, "event_count": cores if len(part) > 1 else 0,
                    "roles": [{"binding": writer.store(program)} for program in composed],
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
    return variants


def _spatial_reduction(stage, cores, target, tensors, dst, writer, program_options):
    src = tensors[stage.src]
    row_tiles = partition(src.rows, dst.cols, cores, row_grain=target.mxu_shape[0],
                          col_grain=dst.pitch(target) // 2)
    pitch, reserved = reduction.layout(target, dst, len(row_tiles), stage.reduction)
    partial = []
    for role, tile in enumerate(row_tiles):
        program = Program(target, **program_options)
        result = Tensor(1, dst.cols, SHARED_BUS, role * pitch)
        if stage.reduction == "avg":
            stage.emit(program, writer.weight, tensors, result, tile, partial=True)
        else:
            stage.emit(program, writer.weight, tensors, result, tile)
        partial.append(program)
    reduction.merge(partial, dst, src.rows, stage.reduction)
    return "spatial", row_tiles, partial, reserved


def _short_variants(stage, target, tensors, dst, requested, program_options, writer):
    """Emit a standalone stage, including direct and staged DMA alternatives."""
    variants = []
    emitted = {}
    for cores, capacities in requested.items():
        tiles = stage.tiles(target, cores)
        direct = []
        roles = []
        for tile in tiles:
            if tile not in emitted:
                program = Program(target, **program_options)
                stage.emit(program, writer.weight, tensors, dst, tile)
                emitted[tile] = program, writer.store(program)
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
            recipes.append(_spatial_reduction(stage, cores, target, tensors, dst, writer, program_options))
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
                shared_binding = writer.store(shared)
                core_bindings = tuple(writer.store(program) for program in staged)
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
    return variants


def compile_bundle(model_name, source, target, output, *, fuse=True, layout="resident", limits=None,
                   configurations=None, validation_layers=None, window=None, resident_weights=None,
                   runtime_context=0, serve=False, shape_policy="fixed", shaped_pipeline=True):
    limits = limits if limits is not None else Limits()
    target.require_backend()
    physical = target
    target = limits.effective_target(physical)
    if shape_policy not in ("fixed", "adaptive") or shape_policy == "adaptive" and not target.shaped:
        raise ValueError("invalid MXU shape policy for this target")
    program_options = dict(shape_policy=shape_policy, shaped_pipeline=shaped_pipeline)
    capacities = limits.shared_spm_lease_sizes_bytes
    adapter = MODELS[model_name]
    manifest, stages = _lower_model(adapter, model_name, source, physical, limits, fuse=fuse,
                                    validation_layers=validation_layers, window=window,
                                    resident_weights=resident_weights, runtime_context=runtime_context)
    requested = configurations or {cores: capacities for cores in range(1, target.cores + 1)}
    if any(not 1 <= cores <= target.cores or not leases or not set(leases) <= set(capacities)
           for cores, leases in requested.items()):
        raise ValueError("unsupported compilation resource configuration")
    if (configurations is not None or window is not None) and layout == "short":
        raise ValueError("selected configurations and KV windows require resident or HBM layout")
    rows, channels = adapter.input_geometry(manifest)
    if window is not None:
        rows = window.rows
    input_name = manifest["graph_input"]
    cache_only = window is not None and not window.emit_logits
    output_name = stages[-1].name if cache_only else manifest["graph_output"]
    tensors = {input_name: Tensor(rows, channels, INPUT)}
    segments = []
    cache = window.cache(validation_layers or adapter.LAYERS) if window else {}
    cache_bytes = len(cache) * adapter.CACHE_TOKENS * adapter.CACHE_PITCH if window else 0
    temporaries = {stage.name + ".partial": Tensor(stage.rows, stage.temporary_cols, WORK)
                   for stage in stages if getattr(stage, "temporary_cols", 0)}
    # Each temporary is private to one stage, so all stages can reuse the same HBM span.
    tensors.update(temporaries)
    if cache and temporaries:
        raise ValueError("cache-enabled plans require explicit placement for stage temporaries")
    work_bytes = cache_bytes + max((tensor.size(target) for tensor in temporaries.values()), default=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compile-", dir=output.parent) as tmp:
        staging = Path(tmp)
        payload_names = PAYLOADS
        weight_name = "weights.bin"
        if resident_weights is not None:
            weight_name = "constants.bin"
            payload_names = (weight_name, *PAYLOADS[1:])
        with ((staging / "programs.bin").open("wb") as programs,
              (staging / "relocations.bin").open("wb") as relocs,
              (staging / weight_name).open("wb") as weights_data):
            writer = _BundleWriter(target, programs, relocs, weights_data, resident_weights)
            if layout != "short":
                parts = _partition_model(adapter, stages, serve=serve, runtime_context=runtime_context)
                work_bytes = _place_outputs(stages, target, tensors, work_bytes, None if cache_only else output_name,
                                            cache, window, adapter, runtime_context)
                last_use = {name: i for i, part in enumerate(parts) for stage in part for name in stage.inputs}
                if serve:
                    for i, part in enumerate(parts[:-1]):
                        crossing = [s.name for earlier in parts[:i + 1] for s in earlier
                                    if last_use.get(s.name, -1) > i]
                        if crossing != [part[-1].name] or tensors[crossing[0]].region != WORK:
                            raise ValueError(f"invalid HBM handoff at {part[-1].name}: {crossing}")
                for i, part in enumerate(parts):
                    outputs = [stage.name for stage in part]
                    inside = set(outputs)
                    upstream = sorted({src for stage in part for src in stage.inputs if src not in inside})
                    live_out = [name for name in outputs if last_use.get(name, -1) > i or name == output_name]
                    if runtime_context and part[0].kind == "scaled_dot_product_attention":
                        # Rocket builds this segment once per chunk and binds each layer's HBM addresses.
                        segments.append({"attention": [tensors[name].offset for name in (*part[0].inputs, outputs[0])]})
                        continue
                    external = set(live_out) | adapter.CHECKPOINTS | cache.keys()
                    variants = _segment_variants(part, target, tensors, external, requested, layout,
                                                 program_options, writer)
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
                    variants = _short_variants(stage, target, tensors, dst, requested, program_options, writer)
                    segments.append({"name": stage.name, "nodes": stage.nodes, "inputs": stage.inputs,
                                     "output": stage.name, "variants": variants})
                    scratch = stage.name + ".partial"
                    if scratch in temporaries:
                        segments[-1]["temporaries"] = [scratch]
                    tensors[stage.name] = dst
        bundle = {
            "kind": BUNDLE_KIND if resident_weights is None else "cnpu-llama-window", "model": model_name,
            "source_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
            "checkpoint_sha256": manifest.get("checkpoint_sha256"), "target": asdict(physical), "resources": limits.record(),
            "resources_sha256": limits.digest(),
            "work_bytes": work_bytes, "neighbor_fusion": fuse, "segment_layout": layout,
            "input": input_name, "output": output_name, "layout": "row_major_fp16",
            "sha256": {name: file_digest(staging / name)
                        for name in payload_names},
            "tensors": {name: {**asdict(tensor), "pitch": tensor.pitch(target)}
                        for name, tensor in tensors.items()},
            "segments": segments, "images": writer.images, "bindings": writer.bindings,
        }
        if target.shaped:
            bundle.update(shape_policy=shape_policy, shaped_pipeline=shaped_pipeline)
        if serve:
            bundle["service_subgraphs"] = True
        if validation_layers is not None:
            bundle["validation_layers"] = validation_layers
        if writer.packed_weight_blocks:
            blocks = writer.packed_weight_blocks
            bundle["weight_blocks"] = [blocks[offset] for offset in sorted(blocks)]
        if resident_weights is not None:
            if (staging / weight_name).stat().st_size > resident_weights.constant_capacity:
                raise ValueError("Llama window constants exceed their reserved HBM space")
            bundle["resident_weights"] = {"bytes": writer.weight_base, "sha256": resident_weights.sha256,
                                          "constant_capacity": resident_weights.constant_capacity}
        if window is not None:
            bundle["kv_cache"] = {"capacity": adapter.CACHE_TOKENS, "pitch": adapter.CACHE_PITCH,
                                  "bytes": cache_bytes, "offsets": cache, "prefix": window.prefix,
                                  "append": window.rows}
            if cache_only:
                bundle["kv_cache"]["emit_logits"] = False
        (staging / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
        output.mkdir(exist_ok=True)
        for name in (*payload_names, "bundle.json"):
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
    parser.add_argument("--shape-policy", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--no-shaped-pipeline", action="store_true")
    parser.add_argument("--full-resources-only", action="store_true")
    parser.add_argument("--validation-layer", action="store_true")
    parser.add_argument("--kv-window", nargs=2, type=int, metavar=("PREFIX", "TOKENS"))
    parser.add_argument("--kv-only", action="store_true", help="append KV without evaluating the vocabulary head")
    args = parser.parse_args()
    profile = args.output.parent.parent / "resources.json"
    limits = Limits.load(args.limits or (profile if profile.is_file() else None))
    target = Target.load(args.target)
    selected = {target.cores: (limits.shared_spm_pool_bytes,)} if args.full_resources_only else None
    window = None
    if args.kv_only and args.kv_window is None:
        parser.error("--kv-only requires --kv-window")
    if args.kv_window is not None:
        if args.model != "llama_3_2_1b" or args.segment_layout == "short":
            parser.error("--kv-window requires Llama and a segmented layout")
        window = MODELS[args.model].Window(*args.kv_window, emit_logits=not args.kv_only)
    bundle = compile_bundle(args.model, args.data, target, args.output,
                            fuse=not args.no_neighbor_fusion, layout=args.segment_layout, limits=limits, configurations=selected,
                            validation_layers=1 if args.validation_layer else None, window=window,
                            shape_policy=args.shape_policy, shaped_pipeline=not args.no_shaped_pipeline)
    print(f"{args.model}: {len(bundle['segments'])} segments, {len(bundle['images'])} unique images in {args.output}")


if __name__ == "__main__":
    main()
