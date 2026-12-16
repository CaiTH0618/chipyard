"""Offline window library for the resident Llama service."""
import hashlib
import json
import math
from functools import lru_cache

from offline.backend.program import INPUT, KV_APPEND, OUTPUT, ROPE, WEIGHTS, WORK
from offline.backend.resources import Limits
from offline.backend.kernels import rotary
from offline.backend.kernels.attention import function_table
from offline.backend.target import align
from offline.bundle import file_digest
from offline.models import llama_3_2_1b as llama
from .llama import append_segments
from .wire import WIRE
from offline.llama_windows import ResidentWindows

CACHE_BYTES = 2 * llama.LAYERS * llama.CACHE_TOKENS * llama.CACHE_PITCH
WORK_BYTES = CACHE_BYTES + (64 << 20)
CAPS = {"CHAT_ROWS": llama.TOKENS, "CHAT_LAYERS": llama.LAYERS,
        "CHAT_SEGMENTS": llama.LAYERS + 1, "CHAT_BINDINGS": 256, "CHAT_GROUPS": 4096,
        "CHAT_PROGRAM_BYTES": 12 << 20, "CHAT_RELOC_BYTES": 8 << 20,
        "CHAT_CONSTANT_BYTES": ResidentWindows.constant_capacity}


class WindowPackets:
    def __init__(self, windows):
        self.windows = windows

    @lru_cache(maxsize=8)
    def image(self, window, *, runtime_context=0):
        path, bundle = self.windows.compile(window, runtime_context=runtime_context)
        _, target, limits = self.windows.contract
        payloads = {name: (path / name).read_bytes() for name in ("programs.bin", "relocations.bin")}
        constants = (path / "constants.bin").read_bytes()
        segments, groups, bindings, programs, relocations = [], [], [], bytearray(), bytearray()

        def check_weight(image, site, addend, size):
            base = self.windows.bytes
            stop = addend + size
            if not (0 <= addend < stop <= base or base <= addend < stop <= base + len(constants)):
                raise ValueError("weight DMA crosses a resident allocation")
            return addend

        geometry = bundle["tensors"][bundle["input"]]
        output = bundle["tensors"][bundle["output"]]
        bounds = {WEIGHTS: self.windows.bytes + len(constants), WORK: bundle["work_bytes"],
                  INPUT: geometry["rows"] * geometry["pitch"],
                  OUTPUT: output["rows"] * output["pitch"] if window.emit_logits else 0}
        if runtime_context:
            bounds.update({KV_APPEND: CACHE_BYTES, ROPE: window.rows * llama.HEAD_DIM * 4})
            bundle = dict(bundle, segments=[s for s in bundle["segments"] if "attention" not in s])
        append_segments(bundle, payloads, target, limits.shared_spm_pool_bytes, segments, groups,
                        bindings, programs, relocations, check_weight, share_templates=True, hbm_limits=bounds)
        sizes = (len(segments), len(bindings), len(groups), len(relocations), len(programs), len(constants))
        maximums = (CAPS["CHAT_BINDINGS"], CAPS["CHAT_GROUPS"],
                    CAPS["CHAT_RELOC_BYTES"], CAPS["CHAT_PROGRAM_BYTES"], CAPS["CHAT_CONSTANT_BYTES"])
        expected = llama.LAYERS * (3 if runtime_context else 1) + window.emit_logits
        if (len(segments) != expected or bundle["work_bytes"] > WORK_BYTES
                or any(size > limit for size, limit in zip(sizes[1:], maximums, strict=True))):
            raise ValueError("window exceeds the resident image capacities")
        tables = b"".join(WIRE[kind].pack(*row) for kind, rows in
                          (("segment", segments), ("binding", bindings), ("patch_group", groups)) for row in rows)
        return sizes + (bundle["work_bytes"],), (tables, relocations, programs, constants), geometry


CONTEXT = 1024
SESSIONS = 2


def pack_llama(path, source, target):
    if target.vpu_regs < 7 or target.vpu_reg_bytes < 64:
        raise ValueError("resident Llama attention requires seven VPU registers of at least 64 bytes")
    manifest = llama.read_manifest(source)
    embedding = manifest["input_preprocessing"]["embedding_weight"]
    embedding_path = source / embedding["file"]
    if file_digest(embedding_path) != embedding["sha256"]:
        raise ValueError("Llama embedding checksum mismatch")
    folder = path.parent / "llama"
    windows = ResidentWindows(source, target, Limits(), folder)
    packets = WindowPackets(windows)
    # Every row count has one program, including an optional scoring segment.
    # Prefix positions do not affect these assets.
    binary = folder / "windows.bin"
    rows = []
    attention = None
    with binary.open("wb") as output:
        for length in range(1, llama.TOKENS + 1):
            window = llama.Window(0, length)
            sizes, (tables, relocations, programs, constants), _ = packets.image(
                window, runtime_context=CONTEXT)
            _, bundle = windows.compile(window, runtime_context=CONTEXT)
            stages = bundle["segments"]
            for layer, (attention_end, feed_forward_end) in enumerate(zip(llama.ATTENTION_CUTS, llama.SEGMENT_CUTS, strict=True)):
                projection, dynamic, attention_tail, feed_forward = stages[4 * layer:4 * layer + 4]
                if (projection["name"] != f"layer_{layer}_k_rotary" or "attention" not in dynamic
                        or attention_tail["name"] != attention_end or feed_forward["name"] != feed_forward_end):
                    raise ValueError(f"unexpected service subgraph layout in Llama layer {layer}")
            if len(stages) != 4 * llama.LAYERS + 1 or stages[-1]["name"] != "logits":
                raise ValueError("expected a single final Llama scoring subgraph")
            offsets_by_layer = [s["attention"] for s in bundle["segments"] if "attention" in s]
            if len(offsets_by_layer) != llama.LAYERS or (attention is not None and attention != offsets_by_layer):
                raise ValueError("inconsistent runtime attention layout across Llama templates")
            attention = offsets_by_layer
            segments, bindings, groups, rel_bytes, program_bytes, _, _ = sizes
            offsets = []
            for data in (tables, relocations, programs, constants):
                offset = (output.tell() + 63) & ~63
                output.write(bytes(offset - output.tell()))
                offsets.append(offset)
                output.write(data)
            rows.append((segments, bindings, groups,
                         rel_bytes, program_bytes, len(constants), *offsets))
        rope_offset = align(output.tell(), 64)
        output.write(bytes(rope_offset - output.tell()))
        config = manifest["llama"]
        output.write(rotary.tables(llama.HEAD_DIM, range(CONTEXT), config["rope_theta"], config["rope_scaling"]))
        lut_offset = align(output.tell(), 64)
        output.write(bytes(lut_offset - output.tell()))
        lut = function_table(-256, -4, math.exp, above=0x3c00)
        output.write(lut.ljust(align(len(lut), target.dma_beat), b"\0"))
    header = path / "serve_llama_assets.h"
    header.write_text(f"#define SERVE_LLAMA_BOS 128000u\n"
                      f"#define SERVE_LLAMA_EOS {manifest['llama']['eos_token_id']}u\n"
                      f"#define SERVE_LLAMA_CONTEXT {CONTEXT}\n"
                      f"#define SERVE_LLAMA_SESSIONS {SESSIONS}\n"
                      f"#define SERVE_LLAMA_WORK {WORK_BYTES}\n"
                      f"#define SERVE_LLAMA_CHUNK {llama.TOKENS}u\n"
                      f"#define SERVE_LLAMA_CACHE_PITCH {llama.CACHE_PITCH}u\n"
                      f"#define SERVE_LLAMA_ROPE_PITCH {llama.HEAD_DIM * 4}u\n"
                      f"#define SERVE_LLAMA_ROPE_OFFSET {rope_offset}u\n"
                      f"#define SERVE_LLAMA_LUT_OFFSET {lut_offset}u\n"
                      f"#define SERVE_LLAMA_LAYERS {llama.LAYERS}u\n"
                      f"#define SERVE_LLAMA_WEIGHT_BYTES {windows.bytes}ULL\n"
                      "static const struct resident_window resident_windows[] = {\n"
                      + "".join("    {" + ", ".join(map(str, row)) + "},\n" for row in rows) + "};\n"
                      + "static const uint32_t attention_offsets[][4] = {\n"
                      + "".join("    {" + ", ".join(map(str, row)) + "},\n" for row in attention) + "};\n")
    with (path / "assets.S").open("a") as assembly:
        for section, symbol, file in ((".rodata.cnpu", "llama_windows", binary),
                                      (".cnpu.weights", "llama_embedding", embedding_path),
                                      (".cnpu.weights", "llama_weights", windows.image)):
            assembly.write(f'.section {section},"a",@progbits\n.balign 64\n.global {symbol}\n'
                           f'{symbol}:\n.incbin {json.dumps(str(file.resolve()))}\n')
    with (path / "assets.S").open("a") as assembly:
        for name in ("llama_embedding", "llama_weights"):
            assembly.write(f'.section .rodata.cnpu,"a",@progbits\n.balign 8\n'
                           f'.global {name}_address\n{name}_address:\n.quad {name}\n')
    return {"context": CONTEXT, "sessions": SESSIONS, "windows": len(rows), "chunk_tokens": llama.TOKENS,
            "subgraph_counts": {"prefill": 2 * llama.LAYERS, "scoring": 2 * llama.LAYERS + 1},
            "timing": "subgraph",
            "window_bytes": binary.stat().st_size, "window_sha256": file_digest(binary),
            "weight_sha256": windows.sha256, "cache_bytes": CACHE_BYTES,
            "source_sha256": file_digest(source / "manifest.json")}


class TextInput:
    def __init__(self, source, checkpoint, plan):
        from transformers import AutoTokenizer
        if file_digest(source / "manifest.json") != plan["source_sha256"]:
            raise ValueError("Llama source manifest differs from the service ELF")
        manifest = llama.read_manifest(source)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if file_digest(checkpoint / name) != manifest["source"]["files_sha256"][name]:
                raise ValueError(f"Llama tokenizer asset differs from export: {name}")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.eos = manifest["llama"]["eos_token_id"]
