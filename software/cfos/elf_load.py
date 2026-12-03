"""Validate ELF files and load only the physical segments allowed by a profile."""
from dataclasses import dataclass
import os
import struct

from elftools.elf.elffile import ELFFile

APP_NOTE = 0xCF01
RUNTIME_NOTE = 0xCF02
ABI = 1
CHUNK = 65536
ALIGNMENT = 64


@dataclass(frozen=True)
class Segment:
    addr: int
    size: int
    offset: int
    filesz: int


@dataclass(frozen=True)
class Image:
    entry: int
    segments: tuple

    def load(self, stream, board):
        for segment in self.segments:
            stream.seek(segment.offset)
            for offset in range(0, segment.filesz, CHUNK):
                count = min(CHUNK, segment.filesz - offset)
                data = stream.read(count)
                if len(data) != count:
                    raise ValueError("short ELF segment while loading")
                board.write(segment.addr + offset, data)
            clear(board, segment.addr + segment.filesz, segment.size - segment.filesz)


def align(value):
    return (value + ALIGNMENT - 1) & -ALIGNMENT


def clear(board, address, size):
    zeros = bytes(min(size, CHUNK))
    for offset in range(0, size, CHUNK):
        board.write(address + offset, zeros[:min(CHUNK, size - offset)])


def parse(stream, layout, *, runtime=False):
    elf = ELFFile(stream)
    if (elf.elfclass != 64 or not elf.little_endian or elf["e_machine"] != "EM_RISCV"
            or elf["e_type"] != "ET_EXEC" or elf["e_flags"] & 0xE):
        raise ValueError("expected a static little-endian RV64 LP64 executable")
    start, end = ((layout.resident_base, layout.mailbox) if runtime else
                  (layout.app_base, layout.memory_end))
    entry = elf["e_entry"]
    if (runtime and entry != start) or entry % 4:
        raise ValueError("invalid ELF entry point for this profile")
    size = os.fstat(stream.fileno()).st_size
    segments = []
    notes = []
    executable_entry = False
    note_type = RUNTIME_NOTE if runtime else APP_NOTE
    expected = struct.pack("<QQ" if runtime else "<Q",
                           *((ABI, layout.layout_id) if runtime else (ABI,)))
    for ph in elf.iter_segments():
        kind = ph["p_type"]
        if kind in {"PT_INTERP", "PT_DYNAMIC", "PT_TLS"}:
            raise ValueError(f"unsupported ELF segment {kind}")
        offset, filesz = ph["p_offset"], ph["p_filesz"]
        if filesz and offset + filesz > size:
            raise ValueError("ELF segment extends past the file")
        if kind == "PT_NOTE":
            if filesz > 65536:
                raise ValueError("oversized ELF notes")
            notes.extend(note["n_desc"] for note in ph.iter_notes()
                         if note["n_name"] == "CFOS" and note["n_type"] == note_type)
        if kind != "PT_LOAD":
            continue
        addr, memsz = ph["p_paddr"], ph["p_memsz"]
        if addr != ph["p_vaddr"] or memsz < filesz:
            raise ValueError("invalid PT_LOAD physical address or size")
        if not memsz:
            continue
        if not start <= addr < addr + memsz <= end:
            raise ValueError(f"PT_LOAD at {addr:#x} is outside {start:#x}..{end:#x}")
        if ph["p_flags"] & 1 and addr <= entry and entry + 4 <= addr + filesz:
            executable_entry = True
        segments.append(Segment(addr, memsz, offset, filesz))
    if notes != [expected]:
        raise ValueError("missing or incompatible CFOS ABI/profile ELF note")
    if not executable_entry:
        raise ValueError("entry point is outside executable file-backed data")
    segments.sort(key=lambda s: s.addr)
    if any(a.addr + a.size > b.addr for a, b in zip(segments, segments[1:])):
        raise ValueError("overlapping PT_LOAD segments")
    return Image(entry, tuple(segments))


def allocate(image, layout, *, harts, stack_size, input_size, output_size):
    """Put stacks and I/O in any aligned gaps left by the application ELF."""
    occupied = [(s.addr, s.addr + s.size) for s in image.segments]

    def reserve(size):
        if not size:
            return 0
        addr = align(layout.app_base)
        for left, right in sorted(occupied):
            if addr + size <= left:
                break
            addr = max(addr, align(right))
        if addr + size > layout.memory_end:
            raise ValueError(f"no space for a {size}-byte stack or buffer in experiment memory")
        occupied.append((addr, addr + size))
        return addr

    sizes = (harts * stack_size, input_size, output_size)
    stacks, inputs, outputs = (reserve(size) for size in sizes)
    return (image.entry, stacks, stack_size, inputs, input_size, outputs, output_size, harts)
