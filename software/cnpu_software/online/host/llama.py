"""Pack a scripted sequence of full-model Llama KV windows for one CFOS run."""

import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from offline.backend.binder import ImageBinder, RELOCATION
from offline.backend.contract import write_c_header
from offline.backend.resources import Limits
from offline.backend.program import DMA_BASE, WEIGHTS
from offline.backend.target import Target, align
from offline.bundle import file_digest, load_bundle
from offline.check import choose_variant
from offline.compile import compile_bundle
from offline.llama_sequence import drive_dialogue
from offline.models import llama_3_2_1b as llama
from .runner import dynamic_limits
from .wire import WIRE, write_header


NO_TOKEN = (1 << 32) - 1
DIAGNOSTIC = struct.Struct("<QQQII")


def append_segments(bundle, payloads, target, lease, segments, groups, bindings,
                    image_data, relocations, relocate_weight, *, share_templates=False, hbm_limits=None):
    index = {}
    templates = {}

    def bind(binding_index):
        if binding_index in index:
            return index[binding_index]
        metadata = bundle["bindings"][binding_index]
        image = bundle["images"][metadata["image"]]
        offset, image_size = image["offset"], image["bytes"]
        data = bytearray(payloads["programs.bin"][offset:offset + image_size])
        binder = ImageBinder(data, payloads["relocations.bin"], metadata["relocations"])
        weight_spans = {}
        shared_end, events = dynamic_limits(data, binder, target.dma_beat,
                                             weight_spans=weight_spans, hbm_limits=hbm_limits)
        image_at = templates.get(metadata["image"])
        if image_at is None:
            image_at = align(len(image_data), 64)
            image_data.extend(bytes(image_at - len(image_data)))
            image_data.extend(data)
            if share_templates:
                templates[metadata["image"]] = image_at
        start = len(groups)
        for symbol, (entries, _) in binder.groups.items():
            addends = []
            group_offset = len(relocations)
            for site, addend in entries:
                if symbol == WEIGHTS:
                    addend = relocate_weight(data, site, addend, weight_spans[site])
                addends.append(addend)
                relocations.extend(RELOCATION.pack(site, symbol, 0, addend))
            groups.append((group_offset, len(entries), symbol, 0, max(addends)))
        result = len(bindings)
        bindings.append((image_at, image_size, start, len(groups) - start, 0,
                         shared_end, events, metadata["private_spad_end"]))
        index[binding_index] = result
        return result

    for segment in bundle["segments"]:
        variant = choose_variant(segment, target.cores, lease)
        if variant["dma_required"] or len(variant["roles"]) != target.cores:
            raise ValueError("script requires four core images per segment")
        cores = [bind(role["binding"]) for role in variant["roles"]]
        segments.append((variant["event_count"], *cores))


def pack(build, source, target, steps, *, diagnostics=False):
    if target.cores != 4:
        raise ValueError("scripted Llama requires the four-core CNPU target")
    manifest = llama.read_manifest(source)
    record = manifest["input_preprocessing"]["embedding_weight"]
    embedding = np.memmap(source / record["file"], "<f2", "r", shape=tuple(record["shape"]))
    if hashlib.sha256(embedding).hexdigest() != record["sha256"]:
        raise ValueError("embedding checksum mismatch")
    build.mkdir(parents=True, exist_ok=True)
    windows = []
    segments, groups, bindings = [], [], []
    input_data, image_data, relocations = bytearray(), bytearray(), bytearray()
    weights = {}
    prefix = max_work = 0
    layout = None
    payload_file = build / "weights.bin"

    with payload_file.open("wb") as weight_file:
        def append_weight(block, key):
            if key not in weights:
                destination = align(weight_file.tell(), 64)
                weight_file.write(bytes(destination - weight_file.tell()))
                weight_file.write(block)
                weights[key] = destination
            return weights[key]

        for step in steps:
            bundle, payloads, _, limits, _ = load_bundle(Path(step["bundle"]), model="llama_3_2_1b",
                                                        source=source, expected_target=target)
            if bundle.get("validation_layers") or "kv_cache" not in bundle:
                raise ValueError("scripted CFOS execution requires full-model KV windows")
            cache = bundle["kv_cache"]
            if diagnostics and (cache["capacity"] != llama.CACHE_TOKENS or cache["pitch"] != llama.CACHE_PITCH
                                or cache["offsets"] != llama.Window(0, 1).cache(llama.LAYERS)
                                or bundle["work_bytes"] < 2 * llama.LAYERS * llama.CACHE_TOKENS * llama.CACHE_PITCH):
                raise ValueError("invalid Llama cache layout for board diagnostics")
            if layout is None:
                layout = limits.digest(), cache["capacity"], cache["offsets"], cache["pitch"]
                lease = limits.shared_spm_pool_bytes
            elif layout != (limits.digest(), cache["capacity"], cache["offsets"], cache["pitch"]):
                raise ValueError("script changes KV layout or SRAM limits")
            ids = step["token_ids"]
            if (cache["prefix"] != prefix or cache["append"] != len(ids)
                    or not all(type(token) is int and 0 <= token < llama.VOCAB for token in ids)):
                raise ValueError(f"script does not append the expected tokens at cache position {prefix}")
            reference = step["next_token"]
            if not cache.get("emit_logits", True):
                if reference is not None:
                    raise ValueError("cache-only window cannot expect a next token")
                reference = NO_TOKEN
            elif type(reference) is not int or not 0 <= reference < llama.VOCAB:
                raise ValueError("invalid expected next token")
            windows.append((len(segments), len(bundle["segments"]), len(input_data), reference,
                            cache["prefix"], cache["append"]))
            input_data.extend(llama.pack_sample(embedding[ids].tobytes(), bundle["tensors"][bundle["input"]]))
            max_work = max(max_work, bundle["work_bytes"])
            prefix += len(ids)
            weight_data = memoryview(payloads["weights.bin"])
            blocks = bundle.get("weight_blocks", [])
            starts = [record["offset"] for record in blocks]
            ends = [record["offset"] + record["bytes"] for record in blocks]
            block_keys = [bytes.fromhex(record["sha256"]) for record in blocks]
            if any(not previous <= start < end <= len(weight_data) or start % 64
                   for previous, start, end in zip([0, *ends], starts, ends)):
                raise ValueError("invalid packed weight block")
            destinations = {}

            def relocate_weight(data, site, addend, length):
                if not 0 <= addend < addend + length <= len(weight_data):
                    raise ValueError("weight DMA exceeds its package")
                block_index = bisect_right(starts, addend) - 1
                if block_index >= 0 and addend < ends[block_index]:
                    if addend + length > ends[block_index]:
                        raise ValueError("weight DMA crosses a packed weight block")
                    if block_index not in destinations:
                        key = block_keys[block_index]
                        block = weight_data[starts[block_index]:ends[block_index]]
                        if hashlib.sha256(block).digest() != key:
                            raise ValueError("packed weight checksum mismatch")
                        destinations[block_index] = append_weight(block, key)
                    addend += destinations[block_index] - starts[block_index]
                else:
                    _, _, row_size = DMA_BASE.unpack_from(data, site)
                    if row_size != length:
                        raise ValueError("strided weight DMA requires a packed weight block")
                    block = weight_data[addend:addend + length]
                    addend = append_weight(block, hashlib.sha256(block).digest())
                return addend

            append_segments(bundle, payloads, target, lease, segments, groups, bindings,
                            image_data, relocations, relocate_weight)

    if not windows:
        raise ValueError("empty scripted conversation")
    for name, rows in (("segments", ("segment", segments)), ("bindings", ("binding", bindings)),
                       ("groups", ("patch_group", groups))):
        (build / (name + ".bin")).write_bytes(b"".join(WIRE[rows[0]].pack(*row) for row in rows[1]))
    window_record = struct.Struct("<6I")
    (build / "windows.bin").write_bytes(b"".join(window_record.pack(*row) for row in windows))
    (build / "programs.bin").write_bytes(image_data)
    (build / "relocations.bin").write_bytes(relocations)
    (build / "input.bin").write_bytes(input_data)
    sections = {"weights": ".cnpu.weights", "programs": ".data.cnpu"}
    assets = []
    for name in ("weights", "programs", "relocations", "groups", "bindings", "segments", "windows"):
        section = sections.get(name, ".rodata.cnpu")
        flags = "aw" if name == "programs" else "a"
        path = json.dumps(str((build / (name + ".bin")).resolve()))
        assets.append(f'.section {section},"{flags}",@progbits\n.balign 64\n.global {name}\n{name}:\n.incbin {path}\n')
    (build / "assets.S").write_text("".join(assets))
    scored = sum(window[3] != NO_TOKEN for window in windows)
    output_size = (len(windows) * DIAGNOSTIC.size + scored * llama.VOCAB * 2
                   if diagnostics else 4 * len(windows))
    defines = {"WORK_BYTES": max_work, "LEASE_BYTES": lease, "CACHE_PITCH": layout[3],
               "KV_PLANES": len(layout[2]),
               "PRIVATE_SPM_BYTES": limits.private_spad_bytes_per_core,
               "SEGMENT_COUNT": len(segments), "KV_TOKENS": layout[1],
               "INPUT_BYTES": len(input_data), "OUTPUT_BYTES": output_size, "WINDOW_COUNT": len(windows),
               "BINDING_COUNT": len(bindings), "GROUP_COUNT": len(groups), "PROGRAM_BYTES": len(image_data), "RELOCATION_BYTES": len(relocations),
               "VOCAB": llama.VOCAB, "INPUT_PITCH": 2 * llama.HIDDEN, "DIAGNOSTICS": int(diagnostics),
               "TARGET_MMIO_BASE": target.mmio_base, "SHARED_BASE": target.shared_spm_base}
    (build / "assets.h").write_text("".join(f"#define {key} {value}u\n" for key, value in defines.items())
                                    + f"#define TARGET_CONTRACT_TAG UINT64_C({target.contract_tag:#x})\n")
    write_c_header(build / "cnpu_contract.h")
    write_header(build / "cnpu_wire.h")
    (build / "plan.json").write_text(json.dumps({
        "input_bytes": len(input_data), "output_bytes": output_size,
        "diagnostics": diagnostics, "windows": steps,
        "weights_bytes": payload_file.stat().st_size, "weights_sha256": file_digest(payload_file),
    }, indent=2) + "\n")
    print(f"{len(windows)} windows, {len(segments)} segments, {payload_file.stat().st_size} weight bytes")


def prepare(source, checkpoint, target, limits, scenario, build, *, diagnostics=False):
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM

    manifest = llama.read_manifest(source)
    for name in ("config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        if file_digest(checkpoint / name) != manifest["source"]["files_sha256"][name]:
            raise ValueError(f"{name}: checkpoint differs from the CNPU export")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = LlamaForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=torch.float32,
                                            attn_implementation="eager").eval()
    steps, history = [], []
    configurations = {target.cores: (limits.shared_spm_pool_bytes,)}

    def append(ids, *, emit_logits):
        window = llama.Window(len(history), len(ids), emit_logits=emit_logits)
        bundle = build / f"kv_{window.prefix}_{window.rows}"
        next_token = None
        if emit_logits:
            with torch.inference_mode():
                result = model(input_ids=torch.tensor([history + ids]), use_cache=False, logits_to_keep=1)
                next_token = int(result.logits[0, -1].argmax())
                if diagnostics:
                    np.save(build / f"reference_{len(steps)}.npy", result.logits[0, -1].numpy())
        compile_bundle("llama_3_2_1b", source, target, bundle, limits=limits,
                       configurations=configurations, window=window)
        steps.append({"bundle": str(bundle.resolve()), "token_ids": ids, "next_token": next_token})
        history.extend(ids)
        return next_token

    eos = manifest["llama"]["eos_token_id"]
    transcript = drive_dialogue(tokenizer, scenario["turns"], append, eos=eos)
    (build / "steps.json").write_text(json.dumps(steps, indent=2) + "\n")
    (build / "reference_transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False) + "\n")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--steps", type=Path)
    inputs.add_argument("--scenario", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limits", type=Path)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    target = Target.load(args.target)
    if args.scenario:
        if not args.checkpoint or not args.limits:
            parser.error("--scenario requires --checkpoint and --limits")
        args.build.mkdir(parents=True, exist_ok=True)
        steps = prepare(args.data, args.checkpoint, target, Limits.load(args.limits),
                        json.loads(args.scenario.read_text()), args.build, diagnostics=args.diagnostics)
    else:
        steps = json.loads(args.steps.read_text())
    pack(args.build, args.data, target, steps, diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
