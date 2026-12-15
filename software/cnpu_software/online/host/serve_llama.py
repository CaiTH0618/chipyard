"""Offline window library for the resident Llama service."""
import hashlib
import json

import numpy as np

from offline.backend.resources import Limits
from offline.bundle import file_digest
from offline.models import llama_3_2_1b as llama
from .llama_chat import CACHE_BYTES, WORK_BYTES, WindowPackets
from offline.llama_windows import ResidentWindows

CONTEXT = 64
SESSIONS = 2


def pack_llama(path, source, target):
    folder = path.parent / "llama"
    windows = ResidentWindows(source, target, Limits(), folder)
    packets = WindowPackets.from_windows(windows)
    keys = [(prefix, 1, score) for prefix in range(CONTEXT) for score in (False, True)]
    keys += [(0, 32, score) for score in (False, True)]
    binary = folder / "windows.bin"
    rows = []
    with binary.open("wb") as output:
        for prefix, length, score in keys:
            sizes, (tables, relocations, programs, constants), _ = packets.image(
                llama.Window(prefix, length, emit_logits=score))
            segments, bindings, groups, rel_bytes, program_bytes, _, _ = sizes
            offsets = []
            for data in (tables, relocations, programs, constants):
                offset = (output.tell() + 63) & ~63
                output.write(bytes(offset - output.tell()))
                offsets.append(offset)
                output.write(data)
            rows.append((prefix, length, int(score), segments, bindings, groups,
                         rel_bytes, program_bytes, len(constants), *offsets))
    header = path / "serve_llama_assets.h"
    header.write_text(f"#define SERVE_LLAMA_CONTEXT {CONTEXT}\n"
                      f"#define SERVE_LLAMA_SESSIONS {SESSIONS}\n"
                      f"#define SERVE_LLAMA_WORK {WORK_BYTES}\n"
                      f"#define SERVE_LLAMA_WEIGHT_BYTES {windows.bytes}ULL\n"
                      "static const struct resident_window resident_windows[] = {\n"
                      + "".join("    {" + ", ".join(map(str, row)) + "},\n" for row in rows) + "};\n")
    with (path / "assets.S").open("a") as assembly:
        for section, symbol, file in ((".rodata.cnpu", "llama_windows", binary),
                                      (".cnpu.weights", "llama_weights", windows.image)):
            assembly.write(f'.section {section},"a",@progbits\n.balign 64\n.global {symbol}\n'
                           f'{symbol}:\n.incbin {json.dumps(str(file.resolve()))}\n')
    return {"context": CONTEXT, "sessions": SESSIONS, "windows": len(keys),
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
        embedding = manifest["input_preprocessing"]["embedding_weight"]
        self.embedding = np.memmap(source / embedding["file"], "<f2", "r", shape=tuple(embedding["shape"]))
        if hashlib.sha256(self.embedding).hexdigest() != embedding["sha256"]:
            raise ValueError("Llama embedding checksum mismatch")
        self.eos = manifest["llama"]["eos_token_id"]
