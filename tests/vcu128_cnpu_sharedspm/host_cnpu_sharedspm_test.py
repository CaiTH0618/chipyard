#!/usr/bin/env python3
import argparse
import ctypes
import errno
import math
import mmap
import os
import struct
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

HBM_BASE = 0x80000000
HBM_END = 0x90000000
ABI = struct.Struct("<8Q")
ABI_V1 = (0x314D505355504E43, 1, 2, 128, 512, 640, 64, 2)
MAILBOX = struct.Struct("<16Q")
RUNNING, PASS, FAIL, TRAP = range(1, 5)
VERIFY_STAGE = 5
GROUP_DONE = 2
MAILBOX_FIELDS = (
    "state", "hart", "stage", "error", "group_status", "fault_cause",
    "fault_member", "fault_subprogram", "fault_pc", "mcause", "mepc",
    "mtval", "offset", "expected", "actual", "checked_bytes",
)


# Aligned DMA from the board-verified dual Rocket test.
libc = ctypes.CDLL(None, use_errno=True)
for name in ("pread", "pwrite"):
    fn=getattr(libc, name)
    fn.argtypes=[ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    fn.restype=ctypes.c_ssize_t

def dma(fd, address, *, data=None, size=None):
    length = len(data) if data is not None else size
    if length is None or length <= 0:
        raise ValueError("invalid DMA length")
    output = bytearray()
    transfer = libc.pwrite if data is not None else libc.pread
    for position in range(0, length, 65536):
        count = min(65536, length - position)
        endpoint = address + position
        offset = endpoint % mmap.PAGESIZE
        with mmap.mmap(-1, offset + count) as buffer:
            anchor = ctypes.c_char.from_buffer(buffer)
            pointer = ctypes.addressof(anchor) + offset
            del anchor
            if data is not None:
                buffer[offset:offset + count] = data[position:position + count]
            while True:
                result = transfer(fd, pointer, count, endpoint)
                if result >= 0 or ctypes.get_errno() != errno.EINTR:
                    break
            if result < 0:
                error = ctypes.get_errno()
                raise OSError(error, f"DMA at {endpoint:#x}: {os.strerror(error)}")
            if result != count:
                raise IOError(f"short DMA at {endpoint:#x}: {result}/{count}")
            if data is None:
                output.extend(buffer[offset:offset + count])
    return bytes(output) if data is None else None


@dataclass(frozen=True)
class ElfPlan:
    segments: list
    mailboxes: int
    sync: int
    inputs: int
    outputs: int


def elf_plan(path):
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        if (elf.elfclass != 64 or not elf.little_endian or
                elf["e_machine"] != "EM_RISCV" or elf["e_type"] != "ET_EXEC" or
                elf["e_entry"] != HBM_BASE):
            raise ValueError("expected an RV64 little-endian executable at 0x80000000")
        symtab = elf.get_section_by_name(".symtab")
        if symtab is None:
            raise ValueError("expected an unstripped FPGA ELF")

        def symbol(name):
            matches = symtab.get_symbol_by_name(name) or []
            if len(matches) != 1 or matches[0]["st_shndx"] == "SHN_UNDEF":
                raise ValueError(f"missing or ambiguous ELF symbol {name}")
            return matches[0]

        def value(name):
            return symbol(name)["st_value"]

        image_limit = value("__image_limit")
        stack_top = value("__stack_top")
        if not HBM_BASE < image_limit < stack_top <= HBM_END or stack_top - image_limit != 0x8000:
            raise ValueError("invalid dual hart stack region")
        segments = []
        executable_entry = False
        for segment in elf.iter_segments("PT_LOAD"):
            address, length = segment["p_paddr"], segment["p_memsz"]
            filesz = segment["p_filesz"]
            if address != segment["p_vaddr"] or filesz > length:
                raise ValueError("invalid PT_LOAD physical address or size")
            if length == 0:
                continue
            if not HBM_BASE <= address < address + length <= image_limit:
                raise ValueError("PT_LOAD outside firmware image region")
            data = segment.data()
            if len(data) != filesz:
                raise ValueError("short ELF segment")
            segments.append((address, data, length))
            executable_entry |= address <= HBM_BASE < address + filesz and bool(segment["p_flags"] & 1)

        if not executable_entry:
            raise ValueError("entry is not backed by executable bytes")
        segments.sort()
        for (address, _, length), (following, _, _) in zip(segments, segments[1:]):
            if address + length > following:
                raise ValueError("overlapping PT_LOAD segments")

        abi = symbol("cnpu_fpga_abi")
        abi_address = abi["st_value"]
        for address, data, _ in segments:
            offset = abi_address - address
            if 0 <= offset <= len(data) - ABI.size:
                if abi["st_size"] == ABI.size and ABI.unpack_from(data, offset) == ABI_V1:
                    break
                raise ValueError("unsupported CNPU FPGA ABI")
        else:
            raise ValueError("CNPU FPGA ABI outside initialized ELF data")

        _, _, harts, mailbox_size, input_bytes, output_stride, _, _ = ABI_V1
        regions = [(value("__mailboxes"), harts * mailbox_size), (value("__sync"), 64),
                   (value("__input"), input_bytes), (value("__outputs"), harts * output_stride)]
        end = stack_top
        for address, length in sorted(regions):
            if address % 64 or not end <= address < address + length <= HBM_END:
                raise ValueError("invalid or overlapping mailbox, sync, or test buffer region")
            end = address + length
        return ElfPlan([(address, data + bytes(length - len(data))) for address, data, length in segments],
                       *(address for address, _ in regions))


def compare(actual, expected, label):
    if actual != expected:
        offset = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                      min(len(actual), len(expected)))
        got = actual[offset:offset + 1].hex()
        wanted = expected[offset:offset + 1].hex()
        raise RuntimeError(f"{label}: mismatch at {offset:#x}, got {got}, expected {wanted}")


def prepare_and_start(h2c, c2h, bar, plan):
    def reg(offset):
        return struct.unpack_from("<I", bar, offset)[0]

    if reg(0) != 0x534F4301:
        raise RuntimeError("wrong controller ID or user BAR")
    ready_deadline = time.monotonic() + 10
    while not reg(8) & 2:
        if time.monotonic() >= ready_deadline:
            raise TimeoutError("board infrastructure not ready")
        time.sleep(0.05)
    if reg(8) & 1:
        raise RuntimeError("board START already used; restore the full board reset path")

    _, _, harts, mailbox_size, input_bytes, output_stride, guard, rounds = ABI_V1
    round_size = input_bytes // rounds
    inputs = bytes((13 + 37 * (i // round_size) + 7 * i) % 256 for i in range(input_bytes))
    expected_outputs = []
    buffers = [(plan.mailboxes, bytes(harts * mailbox_size)), (plan.sync, bytes(64)),
               (plan.inputs, inputs)]
    for hart in range(harts):
        guard_data = bytes([0xA0 + hart]) * guard
        sentinel = bytes(byte ^ 0xFF for byte in inputs)
        buffers.append((plan.outputs + hart * output_stride, guard_data + sentinel + guard_data))
        expected_outputs.append(guard_data + inputs + guard_data)

    for address, data in plan.segments + buffers:
        dma(h2c, address, data=data)
        compare(dma(c2h, address, size=len(data)), data, f"initial readback at {address:#010x}")

    if (reg(8) & 3) != 2:
        raise RuntimeError("board readiness or START state changed before submission")
    struct.pack_into("<I", bar, 0x0C, 1)
    if not reg(8) & 1:
        raise RuntimeError("board START not accepted")
    return inputs, expected_outputs


def wait_for_results(c2h, plan, timeout):
    _, _, harts, mailbox_size, _, output_stride, _, _ = ABI_V1
    last = [None] * harts
    deadline = time.monotonic() + timeout
    while True:
        snapshots = []
        for hart in range(harts):
            address = plan.mailboxes + hart * mailbox_size
            words = MAILBOX.unpack(dma(c2h, address, size=mailbox_size))
            state, reported_hart, stage, error = words[:4]
            if state and reported_hart != hart:
                raise RuntimeError(f"mailbox {hart} reported hart {reported_hart}")
            snapshot = dict(zip(MAILBOX_FIELDS, words))
            snapshots.append(snapshot)
            progress = (state, stage, error)
            if progress != last[hart]:
                print(f"hart{hart}: state={state} stage={stage} error={error}", flush=True)
                last[hart] = progress
            if state not in (0, RUNNING, PASS):
                raise RuntimeError(f"hart{hart} failure: {snapshot}")
            if state == PASS and (stage != VERIFY_STAGE or error or words[-1] != output_stride or
                                  (hart == 0 and snapshot["group_status"] != GROUP_DONE)):
                raise RuntimeError(f"hart{hart} invalid PASS record: {snapshot}")
        if all(snapshot["state"] == PASS for snapshot in snapshots):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"waiting for both harts: {snapshots}")
        time.sleep(0.05)


def run_test(args, plan):
    _, _, harts, _, input_bytes, output_stride, _, _ = ABI_V1
    with ExitStack() as stack:
        h2c = stack.enter_context(args.h2c.open("r+b", buffering=0))
        c2h = stack.enter_context(args.c2h.open("r+b", buffering=0))
        user_fd = os.open(args.user, os.O_RDWR | os.O_SYNC)
        stack.callback(os.close, user_fd)
        bar = stack.enter_context(mmap.mmap(user_fd, 4096, flags=mmap.MAP_SHARED,
                                            prot=mmap.PROT_READ | mmap.PROT_WRITE))
        inputs, expected_outputs = prepare_and_start(h2c.fileno(), c2h.fileno(), bar, plan)
        wait_for_results(c2h.fileno(), plan, args.timeout_sec)
        compare(dma(c2h.fileno(), plan.inputs, size=input_bytes), inputs, "input after group")
        for hart in range(harts):
            address = plan.outputs + hart * output_stride
            compare(dma(c2h.fileno(), address, size=output_stride), expected_outputs[hart],
                    f"hart{hart} output and guards")
    print("PASS CNPU SharedSPM: group completed and ACKed; both harts, outputs and guards verified")


def main():
    parser = argparse.ArgumentParser(description="Dual Rocket CNPU SharedSPM FPGA smoke test")
    parser.add_argument("--elf", required=True, type=Path)
    parser.add_argument("--h2c", type=Path, default=Path("/dev/xdma0_h2c_0"))
    parser.add_argument("--c2h", type=Path, default=Path("/dev/xdma0_c2h_0"))
    parser.add_argument("--user", type=Path, default=Path("/dev/xdma0_user"))
    parser.add_argument("--timeout-sec", type=float, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.timeout_sec) or args.timeout_sec <= 0:
        parser.error("--timeout-sec must be finite and positive")

    try:
        plan = elf_plan(args.elf)
        for address, data in plan.segments:
            print(f"PT_LOAD {address:#010x} .. {address + len(data):#010x}")
        print(f"mailboxes={plan.mailboxes:#010x} sync={plan.sync:#010x} "
              f"input={plan.inputs:#010x} outputs={plan.outputs:#010x}")
        if args.dry_run:
            print("DRY RUN PASS: CNPU FPGA ABI, ELF and HBM layout validated")
            return 0
        run_test(args, plan)
        return 0
    except (ELFError, ValueError, OSError, RuntimeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
