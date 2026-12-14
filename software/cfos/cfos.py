#!/usr/bin/env python3
"""Boot CFOS and submit one bare-metal experiment at a time."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import math
from pathlib import Path
import secrets
import struct
import sys
import time

from elftools.common.exceptions import ELFError

from elf_load import ABI, CHUNK, allocate, clear, parse
from platform_layout import DEFAULT, ROOT, Layout
from xdma import READY_BIT, START_BIT, XDMA

MAGIC = 0x31534F4643594843
LINE = struct.Struct("<8Q")
QWORD = struct.Struct("<Q")
HART = struct.Struct("<3Qq4Q")
CONSOLE = 4608
CONSOLE_VERSION = 1
CONFIG, BOOT, COMMAND, HOST, RUNTIME, HARTS = (n * LINE.size for n in range(6))
BOOTING, READY, BOOT_ERROR = range(3)
COMPLETED, REJECTED = (1, 2)
TRAP, DIRTY = (1, 2)
BOOT_ERRORS = {1: "ABI/profile mismatch", 2: "invalid BootROM DTB",
               3: "unsupported or inconsistent hart topology"}


@dataclass(frozen=True)
class Header:
    session: int
    mask: int
    boot_state: int
    error: int
    staging: int
    submitted: int
    launch: int
    done: int
    outcome: int
    membw_max: int

    @property
    def online(self):
        return self.mask.bit_count()


class Session:
    def __init__(self, board, layout):
        self.board = board
        self.layout = layout

    def read(self, offset, size):
        return self.board.read(self.layout.mailbox + offset, size)

    def write(self, offset, data):
        self.board.write(self.layout.mailbox + offset, data)

    def marker(self, offset, number):
        data = QWORD.pack(number)
        self.write(offset, data)
        if self.read(offset, len(data)) != data:
            raise RuntimeError("mailbox write readback failed")

    def header(self):
        data = self.read(0, HARTS)
        magic, abi, layout_id, cookie, *_ = LINE.unpack_from(data, CONFIG)
        session, mask, _, _, state, error, _, membw_max = LINE.unpack_from(data, BOOT)
        staging, submitted, *_ = LINE.unpack_from(data, HOST)
        launch, done, outcome, *_ = LINE.unpack_from(data, RUNTIME)
        if (magic, abi, layout_id) != (MAGIC, ABI, self.layout.layout_id) or not cookie:
            raise RuntimeError("START is in use without a compatible CFOS session; reset the board to install CFOS")
        if session != cookie and (session or state != BOOTING):
            raise RuntimeError("mailbox session mismatch; use a fresh board reset")
        return Header(cookie, mask, state, error, staging, submitted, launch, done, outcome, membw_max)

    def harts(self):
        raw = self.read(HARTS, self.layout.hart_limit * HART.size)
        return list(HART.iter_unpack(raw))

    @staticmethod
    def boot_ok(header):
        if header.boot_state == BOOT_ERROR:
            raise RuntimeError(f"CFOS boot failed: {BOOT_ERRORS.get(header.error, header.error)}")
        return header.boot_state == READY

    def check_faults(self, harts):
        for hart, (_, _, fault, _, cause, pc, value, _) in enumerate(harts):
            if fault == TRAP:
                raise RuntimeError(f"hart {hart} trapped (mcause={cause:#x}, mepc={pc:#x}, "
                                   f"mtval={value:#x}); experiment memory is quarantined")
            if fault:
                raise RuntimeError(f"hart {hart} left the board dirty (fault={fault}); "
                                   "experiment memory is quarantined")

    def wait_ready(self, timeout, expected=None):
        deadline = time.monotonic() + timeout
        while True:
            header = self.header()
            if expected is not None and header.session != expected:
                raise RuntimeError("board session changed during boot")
            harts = self.harts()
            self.check_faults(harts)
            if self.boot_ok(header):
                if not header.online or header.mask != (1 << header.online) - 1:
                    raise RuntimeError("invalid online hart mask")
                return header
            missing = [i for i, (online, *_) in enumerate(harts)
                       if header.mask & (1 << i) and not online]
            if time.monotonic() >= deadline:
                raise TimeoutError(f"waiting for CFOS READY; missing harts {missing}")
            time.sleep(0.02)

    def boot(self, elf, timeout):
        with self.board.lock():
            flags = self.board.flags()
            if flags & START_BIT:
                return self.wait_ready(timeout)
            if not flags & READY_BIT:
                raise RuntimeError("board infrastructure is not ready")
            with elf.open("rb") as stream:
                parse(stream, self.layout, runtime=True).load(stream, self.board)
            session = secrets.randbits(64) or 1
            config = LINE.pack(MAGIC, ABI, self.layout.layout_id, session, 0, 0, 0, 0)
            mailbox = config.ljust(CONSOLE + 3 * LINE.size, b"\0")
            self.write(0, mailbox)
            if self.read(0, len(mailbox)) != mailbox:
                raise RuntimeError("mailbox initialization readback failed")
            self.board.start()
            return self.wait_ready(timeout, expected=session)

    def ready(self):
        flags = self.board.flags()
        if flags & 3 != (READY_BIT | START_BIT):
            raise RuntimeError("board is unready or CFOS has not been booted")
        header = self.header()
        if not self.boot_ok(header):
            raise RuntimeError("CFOS boot is still in progress")
        return header

    def status(self):
        flags = self.board.flags()
        if not flags & START_BIT:
            print(f"CFOS not booted, infrastructure ready={bool(flags & READY_BIT)}")
            return 0
        header = self.header()
        harts = self.harts()
        online = [i for i, (seen, *_) in enumerate(harts) if seen]
        acknowledged = [i for i, (_, done, *_) in enumerate(harts)
                        if header.launch and done == header.launch]
        print(f"session={header.session:#018x} online={online} expected={header.mask:#x} "
              f"staging={header.staging} submitted={header.submitted} "
              f"launch={header.launch} done={header.done} outcome={header.outcome}")
        if header.launch:
            print(f"harts acknowledging launch {header.launch}: {acknowledged}")
        if header.membw_max:
            print(f"MemBWController available, maximum setting={header.membw_max} B/kcycle")
        self.check_faults(harts)
        print("READY" if self.boot_ok(header) else "BOOTING")
        return 0

    def collect(self, seq, output, timeout, *, expected):
        deadline = time.monotonic() + timeout
        while True:
            header = self.ready()
            if header.session != expected:
                raise RuntimeError("board reset or CFOS session changed")
            if (header.staging, header.submitted) != (seq, seq) or not seq:
                raise RuntimeError(f"run {seq} is unavailable or its experiment area has been reused")
            harts = self.harts()
            self.check_faults(harts)
            if header.done == seq:
                # Re-read after observing completion so fields sampled before
                # the completion word come from the committed result.
                header = self.ready()
                if header.session != expected:
                    raise RuntimeError("board reset or CFOS session changed")
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"run {seq} still pending; use status or collect {seq}")
            time.sleep(0.02)

        if header.outcome == REJECTED:
            raise RuntimeError(f"CFOS rejected run {seq} before executing")
        _, _, _, _, _, out_addr, out_size, active = LINE.unpack(self.read(COMMAND, LINE.size))
        if (header.outcome != COMPLETED or header.launch != seq
                or not 1 <= active <= header.online <= self.layout.hart_limit
                or any(done != seq for _, done, *_ in harts[:header.online])):
            raise RuntimeError(f"inconsistent completion for run {seq}")
        if output is not None:
            if out_size and not self.layout.app_base <= out_addr < out_addr + out_size <= self.layout.memory_end:
                raise RuntimeError("invalid output range in completed mailbox")
            with output.open("wb") as file:
                for offset in range(0, out_size, CHUNK):
                    file.write(self.board.read(out_addr + offset, min(CHUNK, out_size - offset)))
        codes = [hart[3] for hart in harts[:active]]
        print(f"run {seq} complete, hart exit codes={codes}")
        if header.membw_max:
            _, _, rate, *_ = LINE.unpack(self.read(HOST, LINE.size))
            _, _, _, cycles, read, write, read_limited, write_limited = LINE.unpack(
                self.read(RUNTIME, LINE.size))
            observed = (read + write) * 1000 / cycles if cycles else 0
            cap = f"{rate} B/kcycle" if rate else "off"
            print(f"MemBW cap={cap}, observed={observed:.2f} B/kcycle, mbus_cycles={cycles}, "
                  f"read_bytes={read}, write_bytes={write}, "
                  f"read_limit_cycles={read_limited}, write_limit_cycles={write_limited}")
        return int(any(codes))

    def launch(self, stream, image, args, inputs, *, console=False):
        """Stage and launch with the caller holding board.lock()."""
        header = self.ready()
        self.check_faults(self.harts())
        if header.submitted != header.done:
            raise RuntimeError(f"run {header.submitted} still pending; use status or collect")
        rate = args.mem_bw_bytes_per_kcycle
        if rate and not header.membw_max:
            raise RuntimeError("session does not advertise MemBWController; boot matching RTL and CFOS")
        if rate > header.membw_max:
            raise ValueError(f"memory bandwidth limit exceeds {header.membw_max} B/kcycle")
        harts = args.harts if args.harts is not None else header.online
        if not 1 <= harts <= header.online:
            raise ValueError(f"requested {harts} harts but only {header.online} are online")
        input_size = 0 if inputs is None else inputs.seek(0, 2)
        command = allocate(image, self.layout, harts=harts, stack_size=args.stack_bytes,
                           input_size=args.output_bytes if console else input_size,
                           output_size=args.output_bytes)
        seq = header.submitted + 1
        if seq >= 2**64:
            raise RuntimeError("run IDs exhausted; start a new board session")
        version, = QWORD.unpack(self.read(CONSOLE, QWORD.size))
        if console and (version != CONSOLE_VERSION or harts != 1 or inputs is not None
                        or not args.output_bytes):
            raise ValueError("console needs compatible CFOS, one hart and bidirectional buffers")
        self.marker(HOST, seq)
        image.load(stream, self.board)
        _, stacks, stack_size, input_addr, _, out_addr, out_size, _ = command
        clear(self.board, stacks, stack_size * harts)
        clear(self.board, out_addr, out_size)
        if inputs is not None:
            inputs.seek(0)
            for offset in range(0, input_size, CHUNK):
                count = min(CHUNK, input_size - offset)
                data = inputs.read(count)
                if len(data) != count:
                    raise ValueError("input file shrank while loading")
                self.board.write(input_addr + offset, data)
        self.write(COMMAND, LINE.pack(*command))
        if version == CONSOLE_VERSION:
            self.write(CONSOLE + QWORD.size,
                       QWORD.pack(seq if console else 0) + bytes(3 * LINE.size - 2 * QWORD.size))
        self.marker(HOST + 2 * QWORD.size, rate)
        current = self.ready()
        self.check_faults(self.harts())
        if current.session != header.session or current.staging != seq or current.submitted != header.submitted:
            raise RuntimeError("board or mailbox changed during staging")
        print(f"submitting run {seq} on {harts}/{header.online} harts", flush=True)
        self.marker(HOST + QWORD.size, seq)
        return header.session, seq, command

    def submit(self, stream, image, args, inputs):
        with self.board.lock():
            session, seq, _ = self.launch(stream, image, args, inputs)
            return self.collect(seq, args.output, args.timeout, expected=session)


def number(text):
    try:
        return int(text, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def memory_rate(text):
    value = 0 if text == "off" else number(text)
    if not 0 <= value < 2**32:
        raise argparse.ArgumentTypeError("expected 'off' or an unsigned 32-bit integer in B/kcycle")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=DEFAULT)
    p.add_argument("--device", default="/dev/xdma0", help="XDMA device path prefix")
    p.add_argument("--timeout", type=float, default=30, help="boot or result wait in seconds")
    sub = p.add_subparsers(dest="operation", required=True)
    boot = sub.add_parser("boot", help="start CFOS once per board reset")
    boot.add_argument("elf", type=Path, nargs="?", default=ROOT / "build/cfos.elf")
    sub.add_parser("status")
    run = sub.add_parser("run", help="load and execute a CFOS experiment ELF")
    run.add_argument("elf", type=Path)
    run.add_argument("--harts", type=number)
    run.add_argument("--input", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--output-bytes", type=number, default=0)
    run.add_argument("--stack-bytes", type=number, default=16384, help="experiment stack per participating hart")
    run.add_argument("--mem-bw-bytes-per-kcycle", type=memory_rate, default=0, metavar="RATE",
                     help="total read+write bytes per 1000 memory-bus cycles (default: off)")
    run.add_argument("--dry-run", action="store_true", help="validate ELF and layout without accessing hardware")
    console = sub.add_parser("console", help="run one interactive CFOS application")
    console.add_argument("elf", type=Path)
    console.add_argument("--buffer-bytes", type=number, default=65536)
    console.add_argument("--dry-run", action="store_true")
    collect = sub.add_parser("collect", help="retrieve the current run within this board session")
    collect.add_argument("run_id", type=number)
    collect.add_argument("--output", type=Path)
    collect.add_argument("--session", type=number, help="require the specified boot session ID")
    args = p.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("--timeout must be finite and positive")
    try:
        layout = Layout.read(args.profile)
        with ExitStack() as stack:
            if args.operation == "run":
                if (args.stack_bytes <= 0 or args.stack_bytes % 16 or args.output_bytes < 0
                        or args.harts is not None and not 1 <= args.harts <= layout.hart_limit):
                    p.error("invalid stack, output size, or hart count")
                stream = stack.enter_context(args.elf.open("rb"))
                inputs = stack.enter_context(args.input.open("rb")) if args.input else None
                image = parse(stream, layout)
                if args.dry_run:
                    harts = args.harts if args.harts is not None else 1
                    plan = allocate(image, layout, harts=harts, stack_size=args.stack_bytes,
                                    input_size=inputs.seek(0, 2) if inputs else 0,
                                    output_size=args.output_bytes)
                    print(f"ELF valid, entry={plan[0]:#x}, planned harts={harts}")
                    return 0
            if args.operation == "console":
                if not 0 < args.buffer_bytes <= 16 * 1024 * 1024:
                    p.error("console buffer must be between 1 byte and 16 MiB")
                stream = stack.enter_context(args.elf.open("rb"))
                image = parse(stream, layout)
                if args.dry_run:
                    plan = allocate(image, layout, harts=1, stack_size=16384,
                                    input_size=args.buffer_bytes, output_size=args.buffer_bytes)
                    print(f"ELF valid, entry={plan[0]:#x}, inbox={plan[3]:#x}, outbox={plan[5]:#x}")
                    return 0
            board = XDMA(stack, args.device, read_only=args.operation in {"collect", "status"})
            session = Session(board, layout)
            if args.operation == "boot":
                header = session.boot(args.elf, args.timeout)
                print(f"CFOS READY, session={header.session:#018x}, online harts={header.online}, "
                      f"experiment memory={layout.app_base:#x}..{layout.memory_end:#x}")
                return 0
            if args.operation == "run":
                return session.submit(stream, image, args, inputs)
            if args.operation == "console":
                from console import run_terminal

                return run_terminal(session, stream, image, args.buffer_bytes, args.timeout)
            if args.operation == "collect":
                with board.lock():
                    expected = session.ready().session if args.session is None else args.session
                    return session.collect(args.run_id, args.output, args.timeout, expected=expected)
            return session.status()
    except (ValueError, TypeError, OSError, RuntimeError, ELFError) as exc:
        print(f"CFOS: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("CFOS: stopped waiting on Host; check board status before submitting again",
              file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
