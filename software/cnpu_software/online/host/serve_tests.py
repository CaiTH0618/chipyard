"""Prepare finite experiment plans for the resident service."""
from offline.backend.resources import KIB, MIB, Limits
import json
from pathlib import Path
import struct

from offline.backend.target import align
from offline.models import MODELS, export

from .runner import DEFAULT_PAIR, RATIOS, default_cases, read_report, resolve_pair
from .wire import MAX_TEST_CASES, SERVE_CASE_BW, TEST_PLAN, WIRE

NONE = (1 << 32) - 1


def vision_plan(request, profile, packed_inputs, references):
    names = tuple(request.get("models") or DEFAULT_PAIR)
    if len(names) == 2:
        names = resolve_pair(names)
    elif len(names) != 1 or names[0] not in packed_inputs:
        raise ValueError("choose one or two visual models")
    limits = Limits.from_bundle(profile)
    pool = limits.shared_spm_pool_bytes
    warmup = request.get("warmup") if request.get("warmup") is not None else 1
    minimum = request.get("iterations") if request.get("iterations") is not None else 10
    if type(warmup) is not int or type(minimum) is not int or not 0 <= warmup <= 10000 or not 1 <= minimum <= 10000:
        raise ValueError("invalid experiment iteration counts")
    if request.get("matrix"):
        if len(names) != 2:
            raise ValueError("a matrix requires two models")
        if request.get("core_masks") or request.get("quota_kib"):
            raise ValueError("matrix cases supply their own masks and quotas")
        scenes = [(f"repeat_{repeat}/{name}", phases[0])
                  for repeat in range(3)
                  for name, phases in default_cases(limits, core_ratio=request.get("core_ratio"),
                                                       repeat=repeat, pair=names, supported_only=True).items()]
    elif len(names) == 1:
        scenes = [("solo", {names[0]: (15, 0, pool, 0)})]
    else:
        masks = request.get("core_masks") or RATIOS[request.get("core_ratio") or "2:2"]
        quotas = request.get("quota_kib")
        if quotas is None:
            quotas = (pool // (2 * KIB), pool // (2 * KIB))
        first, second = (size * KIB for size in quotas)
        if min(first, second) < 0 or first + second > pool:
            raise ValueError("invalid SharedSPM quotas")
        resources = dict(zip(names, ((masks[0], 0, first, 0),
                                     (masks[1], first if second else 0, second, 16)), strict=True))
        scenes = [(f"solo_{name}", {name: lease}) for name, lease in resources.items()]
        scenes.append(("pair", resources))

    if request.get("case") is not None:
        scenes = [(name, resources) for name, resources in scenes if name == request["case"]]
        if not scenes:
            raise ValueError(f"unknown vision test case: {request['case']}")
    if request.get("matrix") and minimum < 2:
        raise ValueError("matrix throughput requires at least two measured iterations")
    if len(scenes) > MAX_TEST_CASES:
        raise ValueError("too many scenarios")
    models = {model["name"]: (index, model) for index, model in enumerate(profile["models"])}
    slots = (*names, None) if len(names) == 1 else names
    packet = bytearray(TEST_PLAN.size + len(scenes) * WIRE["scenario"].size)
    offsets = []
    for name in slots:
        offsets.append(align(len(packet), 64) if name is not None else 0)
        if name is not None:
            packet.extend(bytes(offsets[-1] - len(packet)))
            packet.extend(packed_inputs[name])
    TEST_PLAN.pack_into(packet, 0, len(scenes), *(models[n][0] if n is not None else NONE for n in slots), *offsets)

    cursor = WIRE["report"].size + len(scenes) * WIRE["scenario_report"].size
    scenarios = []
    for i, (label, resources) in enumerate(scenes):
        row, outputs, flows = [], {}, {}
        for name in slots:
            if name not in resources:
                row.extend((NONE, 0, 0, 0))
                continue
            mask, offset, size, event = resources[name]
            try:
                config, need = profile["serve_assets"]["variants"][name][f"{mask.bit_count()}:{size}"]
            except KeyError as error:
                raise ValueError(f"{name} has no variant for mask {mask:#x}, quota {size // KIB} KiB") from error
            if need > (32 if mask == 15 else 16):
                raise ValueError(f"{name} needs more events than the lease allows")
            row.extend((config, mask, offset, event))
            outputs[name] = cursor = align(cursor, 64)
            cursor += models[name][1]["output_cols"] * 2
            flows[name] = {"mask": mask, "lease_offset": offset, "lease_bytes": size,
                           "lease_mib": size / MIB, "event_base": event}
        WIRE["scenario"].pack_into(packet, TEST_PLAN.size + i * WIRE["scenario"].size,
                                   *row, *((NONE, 0, 0, 0) * 2), warmup, minimum, 0,
                                   *(outputs.get(name, NONE) for name in slots))
        scenarios.append({"name": label, "min_iters": minimum, "phases": [flows], "outputs": outputs})
    experiment = {"name": "single_model"} if len(names) == 1 else {"pair": names}
    return bytes(packet), {"experiment": experiment, "scenarios": scenarios, "output_bytes": cursor,
                            "case_hbm_bytes": len(scenarios) * SERVE_CASE_BW.size,
                            "models": [models[n][1] | {"reference_hex": references[n].hex()} for n in names]}


def vision_results(plan, data, rate, supported):
    boundary = plan["output_bytes"]
    if len(data) != boundary + plan["case_hbm_bytes"]:
        raise ValueError("incorrect vision test report size")
    report, cases = read_report(plan, data[:boundary])
    for case, stats in zip(cases, SERVE_CASE_BW.iter_unpack(data[boundary:]), strict=True):
        cycles, read, write, rlimited, wlimited = stats
        case["hbm"] = {"supported": supported, "scope": "full_scenario", "rate": rate,
                       "bus_cycles": cycles, "read_bytes": read, "write_bytes": write,
                       "read_limited_cycles": rlimited, "write_limited_cycles": wlimited,
                       "observed_bytes_per_kcycle": (read + write) * 1000 / cycles if cycles else None}
    return report, cases


def prepare_vision(request, profile, source):
    packed_inputs, references = {}, {}
    sample_args = request.get("samples") or ()
    samples = dict(token.rsplit("=", 1) for token in sample_args)
    if len(samples) != len(sample_args):
        raise ValueError("specify each sample only once")
    selected = request.get("models") or DEFAULT_PAIR
    if not set(samples) <= set(selected):
        raise ValueError("sample IDs must refer to selected models")
    for name in selected:
        adapter, folder = MODELS[name], source / name
        manifest = adapter.read_manifest(folder)
        sample = int(samples.get(name, 0))
        model = next(m for m in profile["models"] if m["name"] == name)
        raw = export.read_sample(folder, manifest, "inputs", sample)
        packed_inputs[name] = export.pack_input(adapter, raw, model["serve_input"])
        references[name] = export.read_sample(folder, manifest, "reference", sample)
    return vision_plan(request, profile, packed_inputs, references)


def prepare_llama(path, source, checkpoint, manifest):
    from .serve_llama import TextInput

    scenario_path = Path(path)
    scenario = json.loads(scenario_path.read_text())
    turns = scenario["turns"]
    if not 1 <= len(turns) <= 8:
        raise ValueError("choose one to eight Llama turns")
    tokenizer = TextInput(source / "llama_3_2_1b", checkpoint, manifest).tokenizer
    words = [len(turns)]
    capacity = 0
    for turn in turns:
        if "reference_logits" in turn:
            turn["reference_logits"] = str(scenario_path.parent / turn["reference_logits"])
            turn["logits"] = True
        prompt = tokenizer.encode(turn["user"], add_special_tokens=False)
        budget = turn.get("max_new_tokens", 4)
        if not 1 <= budget <= 1024 or not 1 <= len(prompt) <= 1024:
            raise ValueError("invalid Llama test token count")
        flags = bool(turn.get("reset")) | (bool(turn.get("logits")) << 1)
        words.extend((flags, len(prompt) + 1, budget, *prompt))
        capacity += 32 + (budget + 2) * 4 + 40 + (128256 * 2 if flags & 2 else 0)
    return struct.pack(f"<{len(words)}I", *words), {
        "turns": turns, "output_bytes": capacity, "tokenizer": tokenizer,
    }


def llama_results(plan, data):
    header = struct.Struct("<4I2Q")
    position, results = 0, []
    for turn in plan["turns"]:
        size, logits_bytes, _, _, before_hash, after_hash = header.unpack_from(data, position)
        position += header.size
        if size < 48 or size % 4 or logits_bytes not in (0, 128256 * 2) or position + size + logits_bytes > len(data):
            raise ValueError("invalid Llama test reply")
        before, after, *tokens = struct.unpack_from(f"<{(size - 40) // 4}I", data, position)
        timing = struct.unpack_from("<5Q", data, position + size - 40)
        position += size
        result = {"tokens": tokens, "prefix_before": before, "prefix_after": after,
                  "text": plan["tokenizer"].decode(tokens, skip_special_tokens=True),
                  "kv_before": f"{before_hash:016x}", "kv_after": f"{after_hash:016x}",
                  "rocket_cycles": dict(zip(("total", "relocation", "preparation", "cnpu", "longest_subgraph"), timing))}
        if logits_bytes:
            result["logits_fp16_hex"] = data[position:position + logits_bytes].hex()
            position += logits_bytes
        if "reference_logits" in turn:
            raw = Path(turn["reference_logits"]).read_bytes()
            if not logits_bytes or len(raw) != logits_bytes:
                raise ValueError("Llama logits comparison requires a complete FP16 reference")
            actual = export.reference(bytes.fromhex(result["logits_fp16_hex"]))
            expected = export.reference(raw)
            errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
            mae, maximum = sum(errors) / len(errors), max(errors)
            top1 = max(range(len(actual)), key=actual.__getitem__)
            reference_top1 = max(range(len(expected)), key=expected.__getitem__)
            result["accuracy"] = {"mae": mae, "max_error": maximum,
                                  "top1": top1, "reference_top1": reference_top1}
            if top1 != reference_top1 or not mae <= turn.get("mae_limit", 0.01) or not maximum <= turn.get("max_error_limit", 0.05):
                raise ValueError(f"Llama test turn {len(results) + 1} differs from the FP16 reference")
        for name in ("tokens", "prefix_after", "kv_after"):
            if name in turn.get("expected", {}) and result[name] != turn["expected"][name]:
                raise ValueError(f"Llama test turn {len(results) + 1} differs in {name}")
        results.append(result)
    if position != len(data):
        raise ValueError("unexpected trailing Llama test data")
    return results
