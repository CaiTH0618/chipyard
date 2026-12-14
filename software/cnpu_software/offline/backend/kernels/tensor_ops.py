"""Tile row-wise FP16 operations and the 3×3 max-pool used by ResNet."""
import struct

from ..contract import VALUES
from ..program import LD, ST, VPU, WEIGHTS
from ..target import align


def rows(program, src, dst, tile, *, right=None, relu=False, lut=None, previous=0):
    target = program.target
    size = 2 * (tile.col_stop - tile.col_start)
    lanes = target.vpu_reg_bytes // 2
    lut_bytes = align(len(lut[1]), target.dma_beat) if lut else 0
    capacity = (target.spad_bytes - lut_bytes) // (size * (2 if right else 1))
    if not capacity:
        raise ValueError("row operation exceeds private Scratchpad")
    ticket = previous
    for row in range(tile.row_start, tile.row_stop, capacity):
        ticket += 1
        count = min(capacity, tile.row_stop - row)
        half = size * count
        program.wait(LD, ST, ticket - 1)
        if lut and ticket == 1:
            offset, data = lut
            program.dma(LD, WEIGHTS, offset, target.spad_bytes - lut_bytes, lut_bytes)
        for tensor, local in ((src, 0), (right, half)):
            if tensor is not None:
                pitch = tensor.pitch(target)
                program.dma(LD, tensor.region, tensor.offset + row * pitch + 2 * tile.col_start,
                            local, size, rows=count, local_pitch=size, bus_pitch=pitch)
        program.post(LD)
        program.wait(VPU, LD, ticket)
        if lut and ticket == 1:
            program.vector(VALUES["VFLUT_LOAD"], 0, 0, target.spad_bytes - lut_bytes)
        for offset in range(0, half, 2 * lanes):
            vl = min(lanes, (half - offset) // 2)
            program.vector(VALUES["VLD"], 0, vl, offset)
            if right:
                program.vector(VALUES["VLD"], 1, vl, half + offset)
                program.vector(VALUES["VADD"], 0, vl, 1 << 6)
            if relu:
                program.vector(VALUES["VMAX"], 0, vl, 2 << 14)
            if lut:
                program.vector(VALUES["VFLUT"], 0, vl, 0)
            program.vector(VALUES["VST"], 0, vl, offset)
        program.post(VPU)
        program.wait(ST, VPU, ticket)
        pitch = dst.pitch(target)
        program.dma(ST, dst.region, dst.offset + row * pitch + 2 * tile.col_start,
                    0, size, rows=count, local_pitch=size, bus_pitch=pitch)
        program.post(ST)
    return ticket


def maxpool(program, src, dst, hw, tile):
    target = program.target
    height, width = hw
    out_width = (width + 1) // 2
    size = 2 * (tile.col_stop - tile.col_start)
    lanes = target.vpu_reg_bytes // 2
    out_base = 3 * width * size
    if out_base + out_width * size > target.spad_bytes:
        raise ValueError("max-pool row exceeds private Scratchpad")
    src_pitch, dst_pitch = src.pitch(target), dst.pitch(target)
    for ticket, y in enumerate(range(tile.row_start // out_width, tile.row_stop // out_width), 1):
        top, bottom = max(0, 2 * y - 1), min(height, 2 * y + 2)
        program.wait(LD, ST, ticket - 1)
        program.dma(LD, src.region, src.offset + top * width * src_pitch + 2 * tile.col_start,
                    0, size, rows=(bottom - top) * width, local_pitch=size, bus_pitch=src_pitch)
        program.post(LD)
        program.wait(VPU, LD, ticket)
        for x in range(out_width):
            left, right = max(0, 2 * x - 1), min(width, 2 * x + 2)
            for offset in range(0, size, 2 * lanes):
                vl = min(lanes, (size - offset) // 2)
                program.vector(VALUES["VLD"], 0, vl, left * size + offset)
                for row in range(bottom - top):
                    for col in range(left + (row == 0), right):
                        address = (row * width + col) * size + offset
                        program.vector(VALUES["VLD"], 1, vl, address)
                        program.vector(VALUES["VMAX"], 0, vl, 1 << 6)
                program.vector(VALUES["VST"], 0, vl, out_base + x * size + offset)
        program.post(VPU)
        program.wait(ST, VPU, ticket)
        program.dma(ST, dst.region, dst.offset + y * out_width * dst_pitch + 2 * tile.col_start,
                    out_base, size, rows=out_width, local_pitch=size, bus_pitch=dst_pitch)
        program.post(ST)


def normalize(program, weights, src, dst, tile, gamma, beta, epsilon, *, center=True):
    target = program.target
    pitch = src.pitch(target)
    beat = target.dma_beat
    affine = gamma.ljust(pitch, b"\0")
    if beta is not None:
        affine += beta.ljust(pitch, b"\0")
    data = beat + len(affine)
    chunk = (target.spad_bytes - data) // pitch
    if not chunk:
        raise ValueError("normalization row exceeds private Scratchpad")
    affine_offset = weights(affine)
    flags = int(center) | (2 if beta is not None else 0)
    for ticket, first in enumerate(range(tile.row_start, tile.row_stop, chunk), 1):
        count = min(chunk, tile.row_stop - first)
        descriptor = struct.pack("<IIIIHHIfHH", data, data, beat, beat + pitch,
                                 src.cols, count, pitch, epsilon, flags, 0)
        program.wait(LD, ST, ticket - 1)
        if ticket == 1:
            program.dma(LD, WEIGHTS, affine_offset, beat, len(affine))
        program.dma(LD, WEIGHTS, weights(descriptor.ljust(beat, b"\0")), 0, beat)
        src.dma_rows(program, LD, first, count, data)
        program.post(LD)
        program.wait(VPU, LD, ticket)
        program.vector(VALUES["VNORM"], 0, 0, 0)
        program.post(VPU)
        program.wait(ST, VPU, ticket)
        dst.dma_rows(program, ST, first, count, data)
        program.post(ST)
