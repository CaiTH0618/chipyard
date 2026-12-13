"""Key-major score tiles and softmax for full self-attention."""
import math
import struct

from ..contract import VALUES
from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align


def function_table(first, exponent, function, *, flags=0, below=0, above=0):
    knots = [struct.pack("<e", function(math.ldexp(first + i, exponent))) for i in range(257)]
    return struct.pack("<hbBHHQ", first, exponent, flags, below, above, 0) + b"".join(
        left + right for left, right in zip(knots, knots[1:]))


def softmax(program, scores, keys, queries, pitch):
    def vector(op, dst, operands, *, wide=False):
        program.vector(VALUES[op], dst, queries, operands, wide=wide)

    vector("VLD", 1, scores)
    for key in range(1, keys):
        vector("VLD", 0, scores + key * pitch)
        vector("VMAX", 1, 1)
    vector("VCVT", 4, 1, wide=True)
    vector("VFILL", 2, 0, wide=True)
    program.vector(VALUES["VFILL"], 3, 1, 0x3e000000, wide=True)
    for key in range(keys):
        address = scores + key * pitch
        vector("VLD", 0, address)
        vector("VSUB", 6, (4 << 6) | (1 << 12), wide=True)
        vector("VMUL", 6, 6 | (3 << 6) | (1 << 14), wide=True)
        vector("VCVT", 0, 6 | (1 << 6))
        vector("VFLUT", 0, 0)
        vector("VADD", 2, 2 | (1 << 13), wide=True)
        vector("VST", 0, address)
    vector("VRSQRT", 5, 2, wide=True)
    vector("VMUL", 5, 5 | (5 << 6), wide=True)
    for key in range(keys):
        address = scores + key * pitch
        vector("VLD", 0, address)
        vector("VCVT", 6, 0, wide=True)
        vector("VMUL", 6, 6 | (5 << 6), wide=True)
        vector("VCVT", 0, 6 | (1 << 6))
        vector("VST", 0, address)


def emit(program, weights, q, k, v, dst, tile, *, head_dim):
    target = program.target
    beat = target.dma_beat
    keys = k.rows
    head_pitch = 2 * head_dim
    queries = target.vpu_reg_bytes // 4
    query_pitch = align(2 * queries, beat)
    k_base = queries * head_pitch
    v_base = k_base + keys * head_pitch
    scores = v_base + keys * head_pitch
    result = scores + keys * query_pitch
    lut = result + queries * head_pitch
    data = function_table(-256, -3, math.exp, above=0x3c00)
    data = data.ljust(align(len(data), beat), b"\0")
    if lut + len(data) > target.spad_bytes:
        raise ValueError("attention tile exceeds private Scratchpad")
    table_offset = weights(data)
    ticket = 0
    for head in range(tile.col_start, tile.col_stop, head_dim):
        for first in range(tile.row_start, tile.row_stop, queries):
            count = min(queries, tile.row_stop - first)
            program.wait(LD, ST, ticket)
            if ticket == 0:
                program.dma(LD, WEIGHTS, table_offset, lut, len(data))
            if first == tile.row_start:
                for tensor, local in ((k, k_base), (v, v_base)):
                    program.dma(LD, tensor.region, tensor.offset + 2 * head, local, head_pitch, rows=keys,
                                local_pitch=head_pitch, bus_pitch=tensor.pitch(target))
            pitch = q.pitch(target)
            program.dma(LD, q.region, q.offset + first * pitch + 2 * head, 0, head_pitch,
                        rows=count, local_pitch=head_pitch, bus_pitch=pitch)
            program.post(LD)
            ticket += 1
            program.wait(MXU, LD, ticket)
            program.mxu_run(k_base, 0, scores, rows=keys, cols=count, k=head_dim,
                            a_pitch=head_pitch, b_n=head_pitch, b_k=2, c_pitch=query_pitch)
            program.post(MXU)
            program.wait(VPU, MXU, 2 * ticket - 1)
            if ticket == 1:
                program.vector(VALUES["VFLUT_LOAD"], 0, 0, lut)
            softmax(program, scores, keys, count, query_pitch)
            program.post(VPU)
            program.wait(MXU, VPU, ticket)
            program.mxu_run(scores, v_base, result, rows=count, cols=head_dim, k=keys,
                            a_pitch=2, a_k=query_pitch, b_n=2, b_k=head_pitch, c_pitch=head_pitch)
            program.post(MXU)
            program.wait(ST, MXU, 2 * ticket)
            pitch = dst.pitch(target)
            program.dma(ST, dst.region, dst.offset + first * pitch + 2 * head, result, head_pitch,
                        rows=count, local_pitch=head_pitch, bus_pitch=pitch)
            program.post(ST)
