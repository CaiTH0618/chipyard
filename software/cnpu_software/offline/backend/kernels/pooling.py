"""Global average pooling with FP32 accumulation in the VPU."""
import struct

from ..program import LD, ST, VPU


def emit(program, src, dst, *, tile=None, partial=False):
    target = program.target
    panel = target.dma_beat
    start, stop = (tile.col_start * 2, tile.col_stop * 2) if tile else (0, src.pitch(target))
    first, last = (tile.row_start, tile.row_stop) if partial else (0, src.rows)
    count = last - first
    scale, = struct.unpack("<I", struct.pack("<f", 1 / src.rows))
    output_slot = 2 * count * panel
    for seq, col in enumerate(range(start, stop, panel), 1):
        size = min(panel, stop - col)
        length = size // 2
        slot = (seq - 1) % 2
        a, out = slot * count * panel, output_slot + slot * 2 * panel
        program.wait(LD, VPU, max(0, seq - 2))
        program.dma(LD, src.region, src.offset + first * src.pitch(target) + col, a, size, rows=count,
                    local_pitch=size, bus_pitch=src.pitch(target), stage=True)
        program.post(LD)
        program.wait(VPU, LD, seq)
        program.vector(0x62, 1, length, 0, wide=True)
        for row in range(count):
            program.vector(0x60, 0, length, a + row * size)
            program.vector(0x68, 1, length, 1 | (1 << 13), wide=True)
        program.wait(VPU, ST, max(0, seq - 2))
        if partial:
            program.vector(0x61, 1, length, out, wide=True)
        else:
            program.vector(0x62, 2, 1, scale, wide=True)
            program.vector(0x6A, 1, length, 1 | (2 << 6) | (1 << 14), wide=True)
            program.vector(0x63, 0, length, 1 | (1 << 6))
            program.vector(0x61, 0, length, out)
        program.post(VPU)
        program.wait(ST, VPU, seq)
        program.dma(ST, dst.region, dst.offset + col * (2 if partial else 1), out, size * (2 if partial else 1))
        program.post(ST)
