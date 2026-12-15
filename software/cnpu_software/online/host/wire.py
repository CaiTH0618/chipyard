"""Shared layout of the assets and reports exchanged with the Rocket experiment."""
import hashlib
from math import prod
import struct

# Fields are (type, name, optional array dimensions), in wire order.
LAYOUTS = {
    "patch_group": [("I", name) for name in ("offset", "count", "symbol", "reserved")] + [("Q", "max_addend")],
    "binding": [("I", name) for name in ("offset", "bytes", "group", "groups", "model", "shared_end", "event_need", "private_end")],
    "model": [("I", name) for name in ("weight", "work", "input", "output_bytes", "logits_bytes")],
    "segment": [("I", "shared"), ("I", "roles", (4,))],
    "configuration": [("I", name) for name in ("model", "start", "count", "core_count", "lease_bytes", "event_count")],
    "stream": [("I", name) for name in ("config", "mask", "lease_offset", "event_base")],
    "scenario": [("stream", "phase", (2, 2)), ("I", "warmup_iters"), ("I", "min_iters"),
                 ("I", "switch_after"), ("I", "output", (2,))],
    "report": [("Q", name) for name in ("magic", "run_id", "load_cycles", "total_cycles")] + [
        ("I", name) for name in ("load_writes", "done", "error", "failed_case", "status", "cause", "member",
                                 "subprogram", "pc", "failed_phase")],
    "stream_report": [("Q", name) for name in ("completed_iters", "completed_segs", "first_done_cycle",
                                               "last_done_cycle", "hash_mismatches")],
    "window_report": [("Q", name) for name in ("window_cycles", "device_cycles", "bind_cycles", "lease_cycles",
                                               "submit_cycles", "ack_cycles", "window_segments", "patch_writes")] + [
        ("stream_report", "stream", (2,))],
    "scenario_report": [("window_report", "window"), ("window_report", "phase", (2,))] + [
        ("Q", "switch_" + name) for name in ("bind_cycles", "lease_cycles", "submit_cycles", "ack_cycles",
                                             "patch_writes", "old_segments")],
}


def _format(fields):
    return "".join((kind if kind in ("I", "Q") else _format(LAYOUTS[kind])) * prod(dimensions[0] if dimensions else ())
                   for kind, _, *dimensions in fields)


WIRE = {name: struct.Struct("<" + _format(fields)) for name, fields in LAYOUTS.items()}
MAGIC = int.from_bytes(hashlib.sha256(repr(LAYOUTS).encode()).digest()[:8], "little")


def write_header(path):
    lines = ["/* Generated from online/host/wire.py. */", "#ifndef CNPU_WIRE_H", "#define CNPU_WIRE_H",
             "#include <stdint.h>", f"#define REPORT_MAGIC UINT64_C({MAGIC:#x})"]
    for name, fields in LAYOUTS.items():
        lines.append(f"struct {name} {{")
        for kind, field, *dimensions in fields:
            c_type = {"I": "uint32_t", "Q": "uint64_t"}.get(kind, f"struct {kind}")
            suffix = "".join(f"[{n}]" for n in dimensions[0]) if dimensions else ""
            lines.append(f"    {c_type} {field}{suffix};")
        lines.extend(("};", f'_Static_assert(sizeof(struct {name}) == {WIRE[name].size}, "{name} wire layout");'))
    path.write_text("\n".join((*lines, "#endif", "")))

SERVE_MAGIC = 0x35565253
SERVE_READY, SERVE_INFER, SERVE_TEST, SERVE_STOP, SERVE_SET_BW, SERVE_LLAMA, SERVE_REWIND, SERVE_PAIR = range(8)
SERVE_INHERIT = (1 << 32) - 1
SERVE_CAPS = struct.Struct("<4I")
SERVE_BW_STATE = struct.Struct("<3I")
SERVE_PROFILE = struct.Struct("<I")
SERVE_BW_REPORT = struct.Struct("<4I5Q")
SERVE_MESSAGE = struct.Struct("<5I")
SERVE_PAIR_STATS = struct.Struct("<4Q")


def write_serve_header(path, input_sizes):
    fields = {
        "SERVE_MAGIC": SERVE_MAGIC, "SERVE_INFER": SERVE_INFER,
        "SERVE_TEST": SERVE_TEST, "SERVE_STOP": SERVE_STOP,
        "SERVE_LLAMA": SERVE_LLAMA, "SERVE_REWIND": SERVE_REWIND, "SERVE_PAIR": SERVE_PAIR,
        "SERVE_SET_BW": SERVE_SET_BW, "SERVE_INHERIT": f"{SERVE_INHERIT}u",
        "SERVE_INPUT_SIZES": "{" + ", ".join(map(str, input_sizes)) + "}",
    }
    path.write_text("".join(f"#define {key} {value}\n" for key, value in fields.items())
                    + "struct serve_message { uint32_t magic, op, id, value, bytes; };\n"
                    + f'_Static_assert(sizeof(struct serve_message) == {SERVE_MESSAGE.size}, "serve protocol");\n')
