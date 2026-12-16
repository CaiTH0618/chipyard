"""Build and run the steady-state CNPU context experiment."""
import argparse

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
from time import monotonic
from uuid import uuid4

from offline.analyze import COLUMNS, analyze
from offline.backend.audit import private_end
from offline.backend.contract import PROGRAM_TAG, VALUES, write_c_header
from offline.backend.resources import Limits, MIB
from offline.backend.binder import ImageBinder, Lease, RELOCATION, physical_cores
from offline.backend.program import DMA_BASE, DMA_DIM, ENTRY, EVENT, SHARED_BUS, SHARED_LOCAL, WEIGHTS, read_header
from offline.backend.target import Target, align
from offline.bundle import file_digest, load_bundle
from offline.check import choose_variant
from offline.models import MODELS, export
from .wire import LAYOUTS, MAGIC, WIRE, write_header

ROOT = Path(__file__).resolve().parents[4]
CFOS = ROOT / "software/cfos"
DEFAULT_BUILD = ROOT / "build/cnpu_software"
DEFAULT_PAIR = ("pointnet", "mobilenet_v2")
SERVE_MODELS = (*DEFAULT_PAIR, "resnet50", "vit_b_16")
RATIOS = {"1:3": (0x1, 0xe), "2:2": (0x5, 0xa), "3:1": (0xb, 0x4)}
NONE = (1 << 32) - 1
REPORT = WIRE["report"]
WINDOW = WIRE["window_report"]
SWITCH_FIELDS = LAYOUTS["scenario_report"][2:]
SWITCH = struct.Struct("<" + "".join(kind for kind, _ in SWITCH_FIELDS))
CASE_BYTES = WIRE["scenario_report"].size
METRICS = tuple(name for _, name in LAYOUTS["window_report"][:-1])
STREAM_METRICS = tuple(name for _, name in LAYOUTS["stream_report"])
SWITCH_METRICS = tuple(name.removeprefix("switch_") for _, name in SWITCH_FIELDS)


def resolve_pair(names):
    if len(names) != 2 or len(set(names)) != 2 or not set(names) <= MODELS.keys():
        raise ValueError(f"choose two distinct models from {', '.join(MODELS)}")
    return tuple(name for name in MODELS if name in names)


def pair_id(pair):
    return "__".join(pair)


def parse_samples(names, values):
    if all("=" not in value for value in values):
        return dict(zip(names, map(int, values), strict=True))
    samples = {}
    for value in values:
        name, separator, sample = value.partition("=")
        if not separator or name not in names or name in samples:
            raise ValueError("specify one MODEL=ID sample for each selected model")
        samples[name] = int(sample)
    return samples


def default_cases(limits=Limits(), core_ratio=None, repeat=0, *, pair=DEFAULT_PAIR):
    if core_ratio is not None and core_ratio not in RATIOS:
        raise ValueError(f"invalid core ratio {core_ratio}")
    if repeat not in range(3):
        raise ValueError("repeat must be 0, 1 or 2")
    pool = limits.shared_spm_pool_bytes
    quotas = ((0, 0), (0, pool), (pool // 4, 3 * pool // 4), (pool // 2, pool // 2),
              (3 * pool // 4, pool // 4), (pool, 0))
    if any(size not in limits.shared_spm_lease_sizes_bytes for quota in quotas for size in quota):
        raise ValueError("the static experiment requires 0, 0.25, 0.5, 0.75 and 1 MiB SharedSPM leases")
    cases = {}
    for ratio, masks in RATIOS.items():
        if core_ratio is not None and ratio != core_ratio:
            continue
        tag = ratio.replace(":", "_")
        pairs = []
        for first_size, second_size in quotas[2 * repeat:] + quotas[:2 * repeat]:
            resources = {
                pair[0]: (masks[0], 0, first_size, 0),
                pair[1]: (masks[1], first_size if second_size else 0, second_size, 16),
            }
            label = f"pair_{tag}_{first_size / MIB:g}_{second_size / MIB:g}"
            pairs.append((label, [resources]))
        solo = set()
        for _, phases in pairs:
            for model, resource in phases[0].items():
                if (model, resource) in solo:
                    continue
                mask, offset, size, event = resource
                label = (f"solo_{tag}_{model}_{size / MIB:g}_m{mask:x}_o{offset}_e{event}")
                cases[label] = [{model: resource}]
                solo.add((model, resource))
        cases.update(pairs)
    return cases


def app_marker(plan):
    return "CNPU-APP:" + hashlib.sha256(plan).hexdigest()


def append_aligned(blob, data=b""):
    offset = align(len(blob), 64)
    blob.extend(bytes(offset - len(blob)))
    blob.extend(data)
    return offset


def dynamic_limits(image, binder, beat, *, shared=False, weight_spans=None, hbm_limits=None):
    """Derive the largest byte and event touched under independently bound bases."""
    dynamic = {kind: dict(binder.groups[kind][0]) for kind in (SHARED_BUS, SHARED_LOCAL, EVENT)
               if kind in binder.groups}
    hbm_addends = ({kind: dict(group[0]) for kind, group in binder.groups.items() if kind in hbm_limits}
                   if hbm_limits is not None else {})
    count, directory = read_header(image)
    sites, event_sites = set(), set()
    shared_end = 0
    for i in range(count):
        _, _, code, length, _ = ENTRY.unpack_from(image, directory + i * ENTRY.size)
        for pc in range(code, code + length, 8):
            word, = struct.unpack_from("<Q", image, pc)
            op, offset = word & 255, word >> 8
            if op in (VALUES["WAIT_SHARED"], VALUES["POST_SHARED"]):
                event_sites.add(pc + 1)
            if not VALUES["DMA_COPY_FIRST"] <= op <= VALUES["DMA_COPY_LAST"]:
                continue
            region = binder.hbm_sites.get(offset)
            if region in hbm_addends or (weight_spans is not None and region == WEIGHTS):
                _, _, size = DMA_BASE.unpack_from(image, offset)
                span = size
                for dim in range(op - VALUES["DMA_COPY_FIRST"]):
                    n, _, bus = DMA_DIM.unpack_from(image, offset + DMA_BASE.size + dim * DMA_DIM.size)
                    if not n:
                        raise ValueError("invalid weight DMA dimension")
                    span += (n - 1) * beat * bus
                if region in hbm_addends:
                    addend = hbm_addends[region][offset]
                    if not size or size % beat or addend % beat or addend + span > hbm_limits[region]:
                        raise ValueError("DMA exceeds an interactive HBM allocation")
                if weight_spans is not None and region == WEIGHTS:
                    weight_spans[offset] = span
            if shared != (offset + 8 in dynamic.get(SHARED_LOCAL, {})):
                raise ValueError("DMA descriptor has an inconsistent SharedSPM local relocation")
            if shared and offset in dynamic.get(SHARED_BUS, {}):
                raise ValueError("SharedSPM DMA bus endpoint must be in HBM")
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
                for dim in range(op - VALUES["DMA_COPY_FIRST"]):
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


def pack_assets(build, model_root, data_root, samples, target, case_names=None, warmup_iters=1, min_iters=10, limits=None,
                core_ratio=None, repeat=0, *, pair=DEFAULT_PAIR, solo=None, serve=False):
    names = (solo,) if solo is not None else resolve_pair(pair)
    slots = names if solo is None else (*names, None)
    if solo is not None and (solo not in MODELS or core_ratio is not None or repeat):
        raise ValueError("invalid single-model experiment")
    samples = dict(zip(names if solo is not None else pair, samples, strict=True))
    if serve:
        names = (*names, *(name for name in SERVE_MODELS if name not in names))
    if not 0 <= warmup_iters <= NONE or not 1 <= min_iters <= NONE:
        raise ValueError("invalid warmup or minimum iteration count")
    directory = build / "online"
    directory.mkdir(parents=True, exist_ok=True)
    profile = build / "resources.json"
    limits = Limits.load(limits or (profile if profile.is_file() else None))
    if serve:
        half = limits.shared_spm_pool_bytes // 2
        masks = RATIOS["2:2"]
        resources = {name: (mask, i * half, half, i * (target.global_events // 2))
                     for i, (name, mask) in enumerate(zip(slots, masks, strict=True))}
        cases = {f"solo_2_2_{name}": [{name: item}] for name, item in resources.items()}
        cases[f"pair_2_2_{half / MIB:g}_{half / MIB:g}"] = [resources]
    else:
        cases = (default_cases(limits, core_ratio, repeat, pair=names) if solo is None else
                 {f"solo_{solo}": [{solo: ((1 << target.cores) - 1, 0, limits.shared_spm_pool_bytes, 0)}]})
    if case_names:
        selected = {name: cases[name] for name in case_names}
        required = {(name, resource) for phases in selected.values() if len(phases[0]) == 2
                    for phase in phases for name, resource in phase.items()}
        baselines = {label: phases for label, phases in cases.items()
                     if len(phases[0]) == 1 and next(iter(phases[0].items())) in required}
        cases = baselines | selected

    model_data, loaded_models, model_rows, model_info = {}, {}, [], []
    weights_path = directory / "weights.bin"
    with weights_path.open("wb"):
        pass
    input_data, programs, relocs = bytearray(), bytearray(), bytearray()
    bindings, patch_groups, scenario_rows, scenarios = [], [], [], []
    segment_rows, config_rows, configs = [], [], {}
    work_bytes = 0
    request_work_bytes = 0
    input_sizes = []
    effective = limits.effective_target(target)
    for name in names:
        sample = samples.get(name, 0)
        source = data_root / name
        loaded = load_bundle(model_root / name, model=name, source=source, expected_target=target)
        bundle, payloads, _, compiled_limits, digest = loaded
        if serve and not bundle.get("service_subgraphs"):
            raise ValueError(f"{name}: expected a model package compiled for service subgraphs")
        cache = bundle.get("kv_cache")
        if bundle.get("validation_layers") or cache and (cache["prefix"] or cache["append"] != 32
                                                         or not cache.get("emit_logits", True)):
            raise ValueError("online inference requires a full model with a complete initial prefill")
        if compiled_limits != limits and not (
                serve and compiled_limits.private_spad_bytes_per_core == limits.private_spad_bytes_per_core
                and limits.shared_spm_pool_bytes <= compiled_limits.shared_spm_pool_bytes
                and set(limits.shared_spm_lease_sizes_bytes) <= set(compiled_limits.shared_spm_lease_sizes_bytes)):
            raise ValueError(f"{name}: bundle SRAM limits differ from the selected profile")
        adapter = MODELS[name]
        manifest = adapter.read_manifest(source)
        raw = export.read_sample(source, manifest, "inputs", sample)
        packed = export.pack_input(adapter, raw, bundle["tensors"][bundle["input"]])
        reference = export.read_sample(source, manifest, "reference", sample)
        dst = bundle["tensors"][bundle["output"]]
        work = align(work_bytes, 64)
        with weights_path.open("ab") as destination, (model_root / name / "weights.bin").open("rb") as weights:
            offset = destination.tell()
            weight = align(offset, 64)
            if weight > NONE:
                raise ValueError("model weight offset exceeds the application wire format")
            destination.write(bytes(weight - offset))
            shutil.copyfileobj(weights, destination, length=8 * 1024 * 1024)
        input_sizes.append(len(packed))
        input_offset = append_aligned(input_data, packed)
        work_bytes = work + bundle["work_bytes"]
        request_work_bytes = max(request_work_bytes, align(bundle["work_bytes"], 64))
        model_rows.append((weight, work, input_offset, dst["pitch"] * dst["rows"], 2 * dst["cols"]))
        model_info.append({"name": name, "sample": sample, "bundle_sha256": digest,
                           "reference_hex": reference.hex(), "output_cols": dst["cols"]})
        if serve:
            model_info[-1]["subgraphs"] = [segment["name"] for segment in bundle["segments"]]
        model_data[name] = bundle, payloads
        loaded_models[name] = loaded

    cached, templates = {}, {}

    def register(name, index, *, shared=False):
        key = name, index, shared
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
        shared_end, event_need = dynamic_limits(source_image, binder, target.shared_spm_beat, shared=shared)
        private = private_end(source_image, effective, shared=shared)
        if binding["private_spad_end"] != private:
            raise ValueError("private Scratchpad footprint mismatch")
        start = len(patch_groups)
        for group in binding["relocations"]:
            offset = group["offset"]
            raw = relocation[offset:offset + group["count"] * RELOCATION.size]
            max_addend = max(record[3] for record in RELOCATION.iter_unpack(raw))
            patch_groups.append((len(relocs), group["count"], group["kind"], 0, max_addend))
            relocs.extend(raw)
        cached[key] = len(bindings)
        template = (name, binding["image"])
        if not serve or template not in templates:
            templates[template] = append_aligned(programs, source_image)
        bindings.append((templates[template], len(source_image), start,
                         len(patch_groups) - start, names.index(name), shared_end, event_need, private))
        return cached[key]

    def configuration(name, count, lease_bytes):
        key = name, count, lease_bytes
        if key in configs:
            return configs[key]
        bundle, _ = model_data[name]
        start = len(segment_rows)
        reserved_events = 0
        for segment in bundle["segments"]:
            variant = choose_variant(segment, count, lease_bytes)
            roles = [register(name, role["binding"]) for role in variant["roles"]]
            if not 0 < len(roles) <= count:
                raise ValueError("invalid core roles")
            event_count = variant.get("event_count", 0)
            shared = NONE
            if variant["dma_required"]:
                if variant["dma_required"] != 1 or not lease_bytes or variant["shared_spm_bytes"] > lease_bytes:
                    raise ValueError("unsupported SharedSPM variant")
                shared = register(name, variant["shared_binding"], shared=True)
            elif variant["shared_spm_bytes"] > lease_bytes or "shared_binding" in variant:
                raise ValueError("invalid Core-only variant")
            for identifier in roles + ([shared] if shared != NONE else []):
                end, need = bindings[identifier][5:7]
                if end > variant["shared_spm_bytes"] or need > event_count:
                    raise ValueError(f"{segment['name']}: bound image exceeds its allocation")
            reserved_events = max(reserved_events, event_count)
            segment_rows.append((shared, *roles, *([NONE] * (4 - len(roles)))))
        config = len(config_rows)
        config_rows.append((names.index(name), start, len(segment_rows) - start, count, lease_bytes, reserved_events))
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
            for slot, name in enumerate(slots):
                if name not in requested:
                    row.extend((NONE, 0, 0, 0))
                    continue
                mask, offset, size, event = requested[name]
                count = len(physical_cores(mask, target.cores))
                if mask & cores_in_use:
                    raise ValueError("overlapping physical core masks")
                cores_in_use |= mask
                config = configuration(name, count, size)
                _, _, segments, _, lease_bytes, event_count = config_rows[config]
                if lease_bytes:
                    Lease(target.shared_spm_base + offset, lease_bytes).values(effective, event, event_count)
                    leases.append((offset, offset + lease_bytes))
                elif offset:
                    raise ValueError("empty SharedSPM lease has a base")
                if event_count:
                    if slot == 1 and not event:
                        event = target.global_events // 2
                    if not 0 <= event <= event + event_count <= target.global_events:
                        raise ValueError("invalid event allocation")
                    events.append((event, event + event_count))
                row.extend((config, mask, offset, event))
                streams[name] = {"config_id": config, "segments": segments, "mask": mask,
                                 "lease_offset": offset, "lease_mib": size / MIB, "lease_bytes": size, "event_base": event}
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

    if serve:
        for info in model_info:
            bundle, _ = model_data[info["name"]]
            info["serve_input"] = bundle["tensors"][bundle["input"]]
        online_configs = [configuration(name, target.cores, limits.shared_spm_pool_bytes) for name in names]

        online_variants = {name: {} for name in names}
        for name in names:
            for cores in range(1, target.cores):
                for quota in limits.shared_spm_lease_sizes_bytes:
                    index = configuration(name, cores, quota)
                    online_variants[name][f"{cores}:{quota}"] = [index, config_rows[index][-1]]

    requested_traffic = {name: set() for name in names}
    for model, _, _, count, lease_bytes, _ in config_rows:
        requested_traffic[names[model]].add((count, lease_bytes))
    for name in slots if serve else names:
        traffic = []
        configs = sorted(requested_traffic[name])
        for cores, mib, segment, stats in analyze(loaded_models[name], configs, (), False):
            if segment != "model":
                continue
            traffic.append({"core_count": cores, "lease_bytes": round(mib * MIB),
                            **{key: stats[key] for key in COLUMNS}})
        model_info[names.index(name)]["traffic"] = traffic

    output_bytes = REPORT.size + CASE_BYTES * len(scenarios)
    for i, scenario in enumerate(scenarios):
        outputs = {}
        for name in scenario["phases"][0]:
            output_bytes = align(output_bytes, 64)
            outputs[name] = output_bytes
            output_bytes += model_rows[names.index(name)][-1]
        scenario["outputs"] = outputs
        scenario_rows[i] += tuple(outputs.get(name, NONE) for name in slots)

    payloads = {
        "programs": (programs, True),
        "relocations": (relocs, False),
    }
    for name, rows in (("patch_group", patch_groups), ("binding", bindings), ("model", model_rows),
                       ("segment", segment_rows), ("configuration", config_rows), ("scenario", scenario_rows)):
        payloads[name + "s"] = (b"".join(WIRE[name].pack(*row) for row in rows), False)
    weight_section = '.cnpu.weights,"a"' if solo is not None else '.rodata.cnpu,"a"'
    lines = [f".section {weight_section},@progbits\n.balign 64\n.global weights\nweights:\n"
             f".incbin {json.dumps(str(weights_path.resolve()))}\n"]
    for symbol, (payload, mutable) in payloads.items():
        filename = directory / (symbol + ".bin")
        filename.write_bytes(payload)
        section = '.data.cnpu,"aw"' if mutable else '.rodata.cnpu,"a"'
        lines.append(f".section {section},@progbits\n.balign 64\n.global {symbol}\n{symbol}:\n"
                     f".incbin {json.dumps(str(filename.resolve()))}\n")
    defines = {"WORK_BYTES": work_bytes,
               "PROGRAM_BYTES": len(programs),
               "MAX_IMAGE_BYTES": max(align(row[1], 64) for row in bindings),
               "LOGITS_STRIDE": align(max(row[3] for row in model_rows), 64),
               "CONFIG_COUNT": len(config_rows), "SEGMENT_COUNT": len(segment_rows),
               "BINDING_COUNT": len(bindings), "MODEL_COUNT": len(names), "SCENARIO_COUNT": len(scenarios),
               "INPUT_BYTES": len(input_data), "OUTPUT_BYTES": output_bytes, "RELOCATION_BYTES": len(relocs),
               "SHARED_POOL_BYTES": limits.shared_spm_pool_bytes,
               "PRIVATE_SPM_BYTES": limits.private_spad_bytes_per_core, "GLOBAL_EVENTS": target.global_events,
               "SHARED_BASE": target.shared_spm_base, "TARGET_MMIO_BASE": target.mmio_base}
    if serve:
        defines["REQUEST_WORK_BYTES"] = request_work_bytes
    (directory / "assets.h").write_text("".join(f"#define {key} {value}u\n" for key, value in defines.items())
                                         + f"#define TARGET_CONTRACT_TAG UINT64_C({target.contract_tag:#x})\n")
    write_c_header(directory / "cnpu_contract.h")
    write_header(directory / "cnpu_wire.h")
    (directory / "input.bin").write_bytes(input_data)
    metadata = {
        "program_tag": PROGRAM_TAG, "target_tag": target.contract_tag, "report_magic": MAGIC,
        "experiment": {"name": "static_partition" if solo is None else "single_model", "core_ratio": core_ratio, "repeat": repeat},
        "input_sha256": hashlib.sha256(input_data).hexdigest(),
        "resources": limits.record(), "resources_sha256": limits.digest(),
        "models": model_info, "scenarios": scenarios, "output_bytes": output_bytes,
        "packed_bytes": {"weights": weights_path.stat().st_size,
                         **{key: len(data) for key, (data, _) in payloads.items()}},
        "packed_sha256": {"weights": file_digest(weights_path),
                          **{key: hashlib.sha256(data).hexdigest() for key, (data, _) in payloads.items()}},
    }
    if serve:
        metadata["experiment"]["pair"] = slots
        metadata["serve_assets"] = {"defines": defines, "configs": online_configs, "input_sizes": input_sizes,
                                    "variants": online_variants}
    plan = (json.dumps(metadata, indent=2) + "\n").encode()
    lines.append(f'.section .rodata.cnpu_plan,"a",@progbits\n.global cnpu_plan\ncnpu_plan:\n.ascii "{app_marker(plan)}"\n')
    if serve:
        source = json.dumps(str((directory / "input.bin").resolve()))
        lines.append(f'.section .rodata.cnpu,"a",@progbits\n.balign 64\n.global serve_test_input\n'
                     f'serve_test_input:\n.incbin {source}\n')
    (directory / "assets.S").write_text("".join(lines))
    (directory / "plan.json").write_bytes(plan)


def read_window(result, offset, streams, names):
    values = WINDOW.unpack_from(result, offset)
    metrics = dict(zip(METRICS, values[:8], strict=True))
    metrics["streams"] = {}
    for i, name in enumerate(names):
        fields = values[8 + i * 5:13 + i * 5]
        if name not in streams:
            if any(fields):
                raise ValueError("unexpected report for inactive stream")
            continue
        flow = dict(zip(STREAM_METRICS, fields, strict=True))
        count, first, last = flow["completed_iters"], flow["first_done_cycle"], flow["last_done_cycle"]
        if (flow["hash_mismatches"] or flow["completed_segs"] > metrics["window_segments"]
                or not 0 <= first <= last <= metrics["window_cycles"]
                or (count >= 2 and last == first)):
            raise ValueError(f"{name}: inconsistent window report {flow}")
        flow["avg_iter_cycles"] = (last - first) / (count - 1) if count >= 2 else None
        metrics["streams"][name] = flow
    if sum(flow["completed_segs"] for flow in metrics["streams"].values()) != metrics["window_segments"]:
        raise ValueError("inconsistent window report segment total")
    window = metrics["window_cycles"]
    for key in ("device", "bind", "lease", "submit", "ack"):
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


def plan_pair(plan):
    pair = plan.get("experiment", {}).get("pair")
    names = tuple(pair) if pair is not None else tuple(model["name"] for model in plan["models"])
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("experiment plan must name two distinct model slots")
    return names


def read_report(meta, result, *, report_only_accuracy=False):
    if len(result) != meta["output_bytes"]:
        raise ValueError("incorrect CFOS report size")
    keys = tuple(name for _, name in LAYOUTS["report"])
    report = dict(zip(keys, REPORT.unpack_from(result), strict=True))
    if report["magic"] != MAGIC:
        raise ValueError("invalid CFOS report signature")
    if report["error"] or report["done"] != len(meta["scenarios"]):
        raise ValueError(f"incomplete board report {report}")
    if meta.get("experiment", {}).get("name") == "single_model":
        model, = meta["models"]
        names = (model["name"], None)
    else:
        names = plan_pair(meta)
    references = {model["name"]: model for model in meta["models"]}
    baseline, cases = {}, []
    for case in meta["scenarios"]:
        if len(case["outputs"]) == 1:
            name, offset = next(iter(case["outputs"].items()))
            baseline.setdefault(name, result[offset:offset + 2 * references[name]["output_cols"]])
    for i, case in enumerate(meta["scenarios"]):
        offset = REPORT.size + i * CASE_BYTES
        resources = case["phases"]
        window = read_window(result, offset, resources[0], names)
        if any(flow["completed_iters"] < case["min_iters"] for flow in window["streams"].values()):
            raise ValueError(f"{case['name']}: minimum window iterations not met")
        phases = [read_window(result, offset + (k + 1) * WINDOW.size, streams, names)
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
            if switch["old_segments"] != phases[0]["window_segments"]:
                raise ValueError(f"{case['name']}: invalid switch boundary")
        scores, signatures = {}, {}
        for name, offset in case["outputs"].items():
            model = references[name]
            raw = result[offset:offset + 2 * model["output_cols"]]
            actual, expected = export.reference(raw), export.reference(bytes.fromhex(model["reference_hex"]))
            finite = all(map(math.isfinite, actual))
            if not finite and not report_only_accuracy:
                raise ValueError(f"{case['name']}/{name}: non-finite logits")
            differences = [abs(a - b) for a, b in zip(actual, expected, strict=True)] if finite else []
            top1 = max(range(len(actual)), key=actual.__getitem__) if finite else None
            reference = max(range(len(expected)), key=expected.__getitem__)
            mae, maximum = (sum(differences) / len(actual), max(differences)) if finite else (None, None)
            if not report_only_accuracy and (top1 != reference or mae > 0.01 or maximum > 0.05):
                raise ValueError(f"{case['name']}/{name}: Top-1 {top1}/{reference}, MAE {mae}, max {maximum}")
            solo_match = raw == baseline[name] if name in baseline else None
            scores[name] = {"top1": top1, "reference_top1": reference, "mae": mae, "max_error": maximum,
                            "finite": finite, "solo_bytes_match": solo_match}
            signatures[name] = hashlib.sha256(raw).hexdigest()
            if not report_only_accuracy and solo_match is False:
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


def run(build, target, timeout, dry_run=False, session=None, report_only_accuracy=False,
        mem_bw_bytes_per_kcycle=None):
    assets = build / "online"
    plan = assets / "plan.json"
    plan_bytes = plan.read_bytes()
    meta = json.loads(plan_bytes)
    if (meta.get("program_tag"), meta.get("target_tag"), meta.get("report_magic")) != (
            PROGRAM_TAG, target.contract_tag, MAGIC):
        raise ValueError("packed experiment targets a different CNPU contract; rebuild with make online-app")
    limits = Limits.from_bundle(meta)
    profile = build / "resources.json"
    if profile.is_file() and Limits.load(profile) != limits:
        raise ValueError("packed app SRAM limits differ from the build profile")
    app = assets / "app.elf"
    def matches_plan():
        marker = app_marker(plan_bytes).encode()
        tail = b""
        with app.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                data = tail + chunk
                if marker in data:
                    return True
                tail = data[1 - len(marker):]
        return False

    if not app.is_file() or not matches_plan():
        raise ValueError("CFOS ELF is missing or does not match the current plan; rebuild with make online-app")
    if hashlib.sha256((assets / "input.bin").read_bytes()).hexdigest() != meta["input_sha256"]:
        raise ValueError("experiment input does not match the packed plan")
    run_dir = build / "runs" / uuid4().hex[:12]
    cfos = [str(CFOS / ".venv/bin/python"), str(CFOS / "cfos.py")]
    command = [*cfos, "--timeout", str(timeout),
               "run", str(app), "--harts", "1", "--input", str(assets / "input.bin"),
               "--output-bytes", str(meta["output_bytes"])]
    if mem_bw_bytes_per_kcycle is not None:
        command += ["--mem-bw-bytes-per-kcycle", mem_bw_bytes_per_kcycle]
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
    record = {"resources": meta["resources"], "resources_sha256": meta["resources_sha256"],
              "board_session": session, "elf_sha256": hashlib.sha256(app.read_bytes()).hexdigest(),
              "host_seconds": monotonic() - start, "cfos_exit": completed.returncode,
              "report_only_accuracy": report_only_accuracy,
              "mem_bw_bytes_per_kcycle": mem_bw_bytes_per_kcycle or "off"}
    try:
        if completed.returncode:
            raise ValueError((run_dir / "cfos.log").read_text().strip())
        report, cases = read_report(meta, result.read_bytes(), report_only_accuracy=report_only_accuracy)
        record.update({"clock": "Rocket rdcycle", "report": report, "cases": cases})
        for case in cases:
            print(f"{case['name']} · {case['window_cycles']} cycles, {case['window_segments']} segments, "
                  f"{case['device_pct']:.2f}% summed device time, {case['bind_pct']:.2f}% bind, {case['lease_pct']:.2f}% lease")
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
    make.add_argument("--target", type=Path)
    make.add_argument("--models", type=Path)
    make.add_argument("--data", type=Path, default=Path.home() / "proj/SimpleNNs/for_npu")
    make.add_argument("--pair", nargs=2, default=DEFAULT_PAIR, metavar="MODEL")
    make.add_argument("--solo", choices=MODELS, help="use all cores and the full Shared SPM lease")
    make.add_argument("--sample", type=int, default=0, help="sample index for --solo")
    make.add_argument("--samples", nargs=2, default=["0", "0"], metavar="MODEL=ID",
                      help="one sample per model, or two IDs in the specified pair order")
    make.add_argument("--cases", nargs="+")
    make.add_argument("--limits", type=Path)
    make.add_argument("--core-ratio", choices=tuple(RATIOS))
    make.add_argument("--repeat", type=int, choices=tuple(range(3)), default=0)
    make.add_argument("--warmup-iters", type=int, default=1)
    make.add_argument("--min-iters", type=int, default=10)
    board = sub.add_parser("run")
    board.add_argument("--target", type=Path)
    board.add_argument("--timeout", type=int, default=3600)
    board.add_argument("--session")
    board.add_argument("--dry-run", action="store_true")
    board.add_argument("--mem-bw-bytes-per-kcycle", metavar="RATE",
                       help="CFOS total HBM limit in B/kcycle, or off")
    board.add_argument("--report-only-accuracy", action="store_true",
                       help="record reference errors and solo agreement without failing on them")
    summary = sub.add_parser("summarize")
    summary.add_argument("runs", type=Path, nargs="+")
    destination = summary.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path)
    destination.add_argument("--campaign", type=Path, help="write runs.txt and summary/ here")
    summary.add_argument("--legacy-columns", action="store_true",
                         help="emit the original PointNet/MobileNetV2 report schema")
    identify = sub.add_parser("pair-id")
    identify.add_argument("--pair", nargs=2, default=DEFAULT_PAIR, metavar="MODEL")
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    build = args.build.resolve()
    if args.command == "pair-id":
        try:
            print(pair_id(resolve_pair(args.pair)))
        except ValueError as error:
            identify.error(str(error))
        return
    if args.command == "summarize":
        from .static_report import summarize
        output = args.campaign / "summary" if args.campaign else args.output
        summarize(args.runs, output, legacy_columns=args.legacy_columns)
        if args.campaign:
            (args.campaign / "runs.txt").write_text("".join(f"{run.resolve()}\n" for run in args.runs))
        return
    if args.command == "manifest":
        from .static_report import create_manifest
        create_manifest(args.directory)
        return
    target = Target.load(args.target or build / "target.json")
    if args.command == "pack":
        if args.solo:
            pack_assets(build, args.models or build / "models", args.data, [args.sample], target,
                        args.cases, args.warmup_iters, args.min_iters, args.limits,
                        args.core_ratio, args.repeat, solo=args.solo)
            return
        try:
            names = resolve_pair(args.pair)
            samples = parse_samples(args.pair, args.samples)
        except ValueError as error:
            make.error(str(error))
        pack_assets(build, args.models or build / "models", args.data, [samples[name] for name in names],
                    target, args.cases, args.warmup_iters, args.min_iters, args.limits,
                    args.core_ratio, args.repeat, pair=names)
    else:
        run(build, target, args.timeout, args.dry_run, args.session, args.report_only_accuracy,
            args.mem_bw_bytes_per_kcycle)


if __name__ == "__main__":
    main()
