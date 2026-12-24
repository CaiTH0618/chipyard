"""Shared layout of the assets and reports exchanged with the Rocket experiment."""
import hashlib
from math import prod
import struct


def require_quad_runtime(target):
    """Check the fixed Rocket runtime and replay layout before building assets."""
    target.require_backend()
    if target.cores != 4 or target.contexts != 2:
        raise ValueError(f"Quad runtime requires 4 cores and 2 contexts, got {target.cores} and {target.contexts}")
    if (target.shared_spm_bytes != 4 << 20 or target.shared_spm_slices != 8
            or target.shared_spm_stripe != 64 or target.shared_spm_dmas != 2):
        raise ValueError("Quad runtime requires 4 MiB SharedSPM with 8 slices, 64-byte stripes and 2 DMAs")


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

SERVE_MAGIC = 0x3C565253
MAX_TEST_CASES = 144
TEST_PLAN = struct.Struct("<5I")
SERVE_READY, SERVE_INFER, SERVE_TEST, SERVE_STOP, SERVE_SET, SERVE_CHAT, SERVE_RESET, SERVE_REBALANCE = range(8)
SERVE_INHERIT = (1 << 32) - 1
SERVE_BW_REPORT = struct.Struct("<4I5Q")
SERVE_CASE_BW = struct.Struct("<5Q")
SERVE_MESSAGE = struct.Struct("<5I")
SERVE_MAIL = struct.Struct("<3Q4I")
SERVE_STATE = struct.Struct("<15I")
ONLINE_COMMAND = struct.Struct("<13I")
TEST_CANCEL_OFFSET = 0x1300
SERVE_CANCELLED, SERVE_INPUT_TIMEOUT, SERVE_INPUT_FAILED = range(0x100, 0x103)
ONLINE_RESULT = struct.Struct("<6I5Q")
REQUEST_SLOTS = 8


def write_serve_header(path):
    fields = {
        "MAX_TEST_CASES": MAX_TEST_CASES, "SERVE_MAGIC": SERVE_MAGIC, "SERVE_INFER": SERVE_INFER,
        "SERVE_TEST": SERVE_TEST, "SERVE_STOP": SERVE_STOP,
        "SERVE_CHAT": SERVE_CHAT, "SERVE_RESET": SERVE_RESET, "SERVE_SET": SERVE_SET,
        "SERVE_REBALANCE": SERVE_REBALANCE, "TEST_CANCEL_OFFSET": TEST_CANCEL_OFFSET,
        "SERVE_CANCELLED": SERVE_CANCELLED, "SERVE_INPUT_TIMEOUT": SERVE_INPUT_TIMEOUT,
        "SERVE_INPUT_FAILED": SERVE_INPUT_FAILED,
        "SERVE_INHERIT": f"{SERVE_INHERIT}u", "REQUEST_SLOTS": REQUEST_SLOTS,
    }
    path.write_text("#include <stdint.h>\n" + "".join(f"#define {key} {value}\n" for key, value in fields.items())
                    + """struct test_plan { uint32_t count, model[2], input[2]; };
struct serve_message { uint32_t magic, op, id, value, bytes; };
struct online_command {
    uint32_t id, ready, op, model, bytes, profile, rate, policy, dual, masks, split, granularity, terminal;
};
struct online_result {
    uint32_t id, status, bytes, context, order, transitions;
    uint64_t started, done, ready, dispatched, paused;
};
struct serve_state {
    uint32_t pause, rate, profile, version, policy, dual, masks, split;
    uint32_t active[2], queued, test, test_profile, test_rate, granularity;
};
int serve_test_cancelled(void);
""")
