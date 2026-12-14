import contextlib
from dataclasses import replace
import io
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from cfos import COMMAND, HOST, LINE, Session
from console import open_console
from elf_load import allocate, parse
from platform_layout import DEFAULT, ROOT, Layout
from xdma import transfer

BUILD = Path(os.environ.get("CFOS_TEST_BUILD", ROOT / "build")).resolve()
PROFILE = Path(os.environ.get("CFOS_TEST_PROFILE", DEFAULT))
QEMU = os.environ.get("CFOS_QEMU")
GDB = os.environ.get("CFOS_GDB", "riscv64-unknown-elf-gdb")


class LoaderTest(unittest.TestCase):
    def test_aligned_xdma_transfer_with_odd_file_offset(self):
        with tempfile.TemporaryFile() as stream:
            data = b"test bytes"
            transfer(stream.fileno(), 4093, len(data), memoryview(data))
            self.assertEqual(transfer(stream.fileno(), 4093, len(data)), data)

    def test_notes_and_layout(self):
        layout = Layout.read(PROFILE)
        with (BUILD / "cfos.elf").open("rb") as stream:
            self.assertEqual(parse(stream, layout, runtime=True).entry, layout.resident_base)
        with (BUILD / "cpu-a.elf").open("rb") as stream:
            image = parse(stream, layout)
        self.assertEqual(image.entry, layout.app_base)
        with (BUILD / "cpu-a.elf").open("rb") as stream, self.assertRaises(ValueError):
            parse(stream, layout, runtime=True)

    def test_resident_sram_releases_hbm(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "sram.json"
            layout = replace(Layout.read(DEFAULT), resident_base=0x40000000,
                             resident_size=512 * 1024)
            profile.write_text(json.dumps(vars(layout)))
            self.assertEqual(Layout.read(profile).app_base, layout.memory_base)
            profile.write_text(json.dumps(vars(replace(layout, resident_base=layout.memory_base + 0x100000))))
            with self.assertRaises(ValueError):
                Layout.read(profile)

    def test_buffers_cannot_overlap_image_or_end(self):
        layout = Layout.read(PROFILE)
        with (BUILD / "cpu-a.elf").open("rb") as stream:
            image = parse(stream, layout)
        end = max(s.addr + s.size for s in image.segments)
        _, stack, stack_size, src, src_size, dst, dst_size, _ = allocate(
            image, layout, harts=2, stack_size=16, input_size=1, output_size=128)
        self.assertLessEqual(end, stack)
        self.assertLessEqual(stack + 2 * stack_size, src)
        self.assertLessEqual(src + src_size, dst)
        self.assertLessEqual(dst + dst_size, layout.memory_end)
        with self.assertRaises(ValueError):
            allocate(image, layout, harts=2, stack_size=16, input_size=0,
                     output_size=layout.memory_size)


class EmulatedBoard:
    """Replace only XDMA/BAR transport with QEMU's shared guest RAM."""
    def __init__(self, cleanup, layout, ram, firmware, harts):
        self.layout = layout
        self.firmware = firmware
        self.harts = harts
        self.path = ram
        self.debugger = ram.with_name("gdb.sock")
        self.cleanup = cleanup
        self.process = None
        with ram.open("w+b") as file:
            file.truncate(layout.memory_size)
            self.memory = cleanup.enter_context(mmap.mmap(file.fileno(), layout.memory_size))

    @contextlib.contextmanager
    def lock(self):
        yield

    def flags(self):
        if self.process and self.process.poll() is not None:
            raise RuntimeError(self.process.stderr.read().decode())
        return 3 if self.process else 2

    def start(self):
        self.process = subprocess.Popen(
            [QEMU, "-machine", "virt,memory-backend=cfosmem",
             "-object", f"memory-backend-file,id=cfosmem,size={self.layout.memory_size},"
                        f"mem-path={self.path},share=on",
             "-m", str(self.layout.memory_size // 2**20), "-smp", str(self.harts),
             "-bios", str(self.firmware), "-display", "none", "-serial", "none",
             "-monitor", "none", "-gdb", f"unix:{self.debugger},server=on,wait=off"], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
        self.cleanup.callback(self.stop)

    def stop(self):
        self.process.terminate()
        try:
            self.process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()

    def write(self, address, data):
        index = address - self.layout.memory_base
        if self.process and address == self.layout.app_base:
            # Writes through the shared file bypass TCG's translated-code invalidation.
            # Use the QEMU debug port for these code bytes only.
            code = self.path.with_name("image.bin")
            code.write_bytes(data)
            result = subprocess.run(
                [GDB, "-nx", "-batch", str(self.firmware), "-ex", f"target remote {self.debugger}",
                 "-ex", f"restore {code} binary {address:#x}", "-ex", "detach"],
                capture_output=True, text=True, timeout=10)
            if result.returncode or "Restoring binary file" not in result.stdout or result.stderr:
                raise RuntimeError(f"QEMU code write failed: {result.stdout}\n{result.stderr}")
        else:
            self.memory[index:index + len(data)] = data

    def read(self, address, size):
        index = address - self.layout.memory_base
        return self.memory[index:index + size]


@unittest.skipUnless(QEMU, "set CFOS_QEMU to a riscv64 system emulator")
class FirmwareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = contextlib.ExitStack()
        cls.addClassCleanup(cls.resources.close)
        cls.tmp = Path(cls.resources.enter_context(tempfile.TemporaryDirectory()))
        path = cls.tmp / "profile.json"
        # Emulate the same compact layout at the start of QEMU's shared RAM.
        layout = Layout.read(DEFAULT)
        cls.layout = replace(layout, resident_base=0x80000000, memory_base=0x80000000, memory_size=256 << 20,
                             dtb_base=0x1000, dtb_size=0x8FFFF000)
        path.write_text(json.dumps(vars(cls.layout)))
        cls.build = cls.tmp / "build"
        subprocess.run(["make", "-C", ROOT, "-j2", f"PROFILE={path}", f"BUILD={cls.build}",
                        "all", "examples"], check=True, stdout=subprocess.DEVNULL)

    def run_image(self, session, image, harts, directory, input_byte=b"\x5a", size=128):
        args = SimpleNamespace(harts=harts, stack_bytes=4096, output_bytes=size,
                               output=directory / "output", timeout=5, mem_bw_bytes_per_kcycle=0)
        with (self.build / image).open("rb") as stream:
            return session.submit(stream, parse(stream, self.layout), args, io.BytesIO(input_byte))

    def test_interactive_run_then_legacy(self):
        with contextlib.ExitStack() as stack:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=self.tmp)))
            board = EmulatedBoard(stack, self.layout, directory / "ram", self.build / "cfos.elf", 2)
            session = Session(board, self.layout)
            boot = session.boot(self.build / "cfos.elf", 10)
            with (self.build / "console.elf").open("rb") as stream:
                with open_console(session, stream, parse(stream, self.layout), 16, 5) as channel:
                    self.assertEqual(channel.request(), (2, 16))
                    for part in (b"hello", b"", "第二轮".encode(), bytes(range(16))):
                        channel.send(part)
                        self.assertEqual(channel.receive(len(part)), part)
                    # Short Host consumption must be visible to the application.
                    channel.send(b"abcdefgh")
                    self.assertEqual(channel.receive(3), b"abc")
                    self.assertEqual(channel.receive(5), b"defgh")
                    self.assertEqual(channel.finish(), 0)
            self.assertEqual(self.run_image(session, "cpu-a.elf", 1, directory), 0)
            self.assertEqual(session.ready().session, boot.session)
            self.assertEqual(session.ready().done, 2)

    def test_same_runtime_on_two_and_four_harts(self):
        for count in (2, 4):
            with self.subTest(harts=count), contextlib.ExitStack() as stack:
                directory = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=self.tmp)))
                firmware = self.build / "cfos.elf"
                board = EmulatedBoard(stack, self.layout, directory / "ram", firmware, count)
                session = Session(board, self.layout)
                boot = session.boot(firmware, 10)
                self.assertEqual(boot.online, count)
                for sequence, (image, sig, active) in enumerate(
                        (("cpu-a.elf", 0xAAAAAAAA, count), ("cpu-b.elf", 0xBBBBBBBB, 2),
                         ("cpu-a.elf", 0xAAAAAAAA, count)), start=1):
                    self.assertEqual(self.run_image(session, image, active, directory,
                                                   bytes([sequence])), 0)
                    rows = list(struct.iter_unpack("<4Q", (directory / "output").read_bytes()))
                    self.assertEqual(rows[:active], [(sig, i, 1, sequence) for i in range(active)])
                    self.assertTrue(all(row == (0, 0, 0, 0) for row in rows[active:]))
                    self.assertEqual(session.header().done, sequence)

                # A clean application error returns, and an uncommitted overwrite expires results.
                self.assertEqual(self.run_image(session, "cpu-a.elf", count, directory, size=0), 1)
                session.marker(HOST, 5)
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    session.collect(4, None, 1, expected=boot.session)
                self.assertEqual(self.run_image(session, "cpu-b.elf", count, directory), 0)
                self.assertEqual(session.header().done, 5)

                # A malformed descriptor is rejected before control reaches its entry.
                session.marker(HOST, 6)
                session.write(COMMAND, LINE.pack(*([0] * 8)))
                session.marker(HOST + 8, 6)
                with self.assertRaisesRegex(RuntimeError, "rejected"):
                    session.collect(6, None, 5, expected=boot.session)
                self.assertEqual(self.run_image(session, "cpu-a.elf", count, directory), 0)

                with self.assertRaisesRegex(RuntimeError, "hart 0 trapped"):
                    self.run_image(session, "trap.elf", count, directory)
                with self.assertRaisesRegex(RuntimeError, "quarantined"):
                    self.run_image(session, "cpu-b.elf", count, directory)
