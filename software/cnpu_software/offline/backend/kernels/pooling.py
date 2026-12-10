"""Global average pooling with FP32 accumulation in the VPU."""
import struct

from ..contract import VALUES
from ..program import LD, ST, VPU


def emit(program, src, dst, *, tile=None, partial=False):
    target = program.target
    panel = target.dma_beat
    start, stop = (tile.col_start * 2, tile.col_stop * 2) if tile else (0, src.pitch(target))
    first, last = (tile.row_start, tile.row_stop) if partial else (0, src.rows)
    count = last - first
    scale, = struct.unpack("<I", struct.pack("<f", 1 / src.rows))
    chunk = min(count, (target.spad_bytes - 4 * panel) // (2 * panel))
    if chunk <= 0:
        raise ValueError(f"pooling needs at least {6 * panel} private Scratchpad bytes")
    output_slot = 2 * chunk * panel
    ticket = 0
    for seq, col in enumerate(range(start, stop, panel), 1):
        size = min(panel, stop - col)
        length = size // 2
        slot = (seq - 1) % 2
        out = output_slot + slot * 2 * panel
        program.vector(VALUES["VFILL"], 1, length, 0, wide=True)
        for first_row in range(first, last, chunk):
            rows = min(chunk, last - first_row)
            a = (ticket % 2) * chunk * panel
            program.wait(LD, VPU, max(0, ticket - 1), counter=3)
            program.dma(LD, src.region, src.offset + first_row * src.pitch(target) + col, a, size,
                        rows=rows, local_pitch=size, bus_pitch=src.pitch(target), stage=True)
            program.post(LD)
            ticket += 1
            program.wait(VPU, LD, ticket)
            for row in range(rows):
                program.vector(VALUES["VLD"], 0, length, a + row * size)
                program.vector(VALUES["VADD"], 1, length, 1 | (1 << 13), wide=True)
            program.post(VPU, counter=3)
        program.wait(VPU, ST, max(0, seq - 2))
        if partial:
            program.vector(VALUES["VST"], 1, length, out, wide=True)
        else:
            program.vector(VALUES["VFILL"], 2, 1, scale, wide=True)
            program.vector(VALUES["VMUL"], 1, length, 1 | (2 << 6) | (1 << 14), wide=True)
            program.vector(VALUES["VCVT"], 0, length, 1 | (1 << 6))
            program.vector(VALUES["VST"], 0, length, out)
        program.post(VPU)
        program.wait(ST, VPU, seq)
        program.dma(ST, dst.region, dst.offset + col * (2 if partial else 1), out, size * (2 if partial else 1))
        program.post(ST)
