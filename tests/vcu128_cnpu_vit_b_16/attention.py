"""Keep score and probability tiles (key-major) in SPM between the two GEMMs."""
import math
import struct

from kernels import LD, MXU, SPAD, ST, VPU, WEIGHTS, ZERO, align, cfg, execute, init, store
from compile_model import VCVT, VFILL, VLD, VMAX, VMUL, VSUB, VST, VADD, vector, vpu_word

VFLUT_LOAD, VFLUT, VRSQRT = 0x78, 0x79, 0x7a
QUERY_TILE = 32


def exp_table():
    # [-32, 0) at steps of 1/8. The upper tail includes exp(0) = 1.
    knots = [struct.pack("<e", math.exp(i / 8)) for i in range(-256, 1)]
    return struct.pack("<hbBHHQ", -256, -3, 0, 0, 0x3c00, 0) + b"".join(
        a + b for a, b in zip(knots, knots[1:]))


def exp_softmax(ops, scores, keys, queries, pitch):
    def load(reg, addr):
        return vpu_word(VLD, reg, queries, addr)

    # One lane per query. Traversing keys leaves one maximum and sum per lane.
    ops.append(load(1, scores))
    for key in range(1, keys):
        ops.append(load(0, scores + key * pitch))
        ops.append(vector(VMAX, 1, 1, 0, queries))
    ops.extend((
        vpu_word(VCVT, 4, queries, 1, True),
        vpu_word(VFILL, 2, queries, 0, True),
        vpu_word(VFILL, 3, 1, 0x3e000000, True),  # scale = 1/8
    ))
    for key in range(keys):
        addr = scores + key * pitch
        ops.extend((
            load(0, addr),
            vpu_word(VSUB, 6, queries, (4 << 6) | (1 << 12), True),
            vector(VMUL, 6, 6, 3, queries, wide=True, rhs_mode=1),
            vpu_word(VCVT, 0, queries, 6 | (1 << 6)),
            vpu_word(VFLUT, 0, queries, 0),
            vector(VADD, 2, 2, 0, queries, wide=True, widen_rhs=True),
            vpu_word(VST, 0, queries, addr),
        ))
    ops.append(vpu_word(VRSQRT, 5, queries, 2, True))
    ops.append(vector(VMUL, 5, 5, 5, queries, wide=True))
    for key in range(keys):
        addr = scores + key * pitch
        ops.extend((
            load(0, addr),
            vpu_word(VCVT, 6, queries, 0, True),
            vector(VMUL, 6, 6, 5, queries, wide=True),
            vpu_word(VCVT, 0, queries, 6 | (1 << 6)),
            vpu_word(VST, 0, queries, addr),
        ))


def attention(p, q, k, v, dst, table_offset, heads=12, dim=64):
    keys = q.rows
    token_pitch = dim * 2
    query_pitch = QUERY_TILE * 2
    q_base = 0
    k_base = QUERY_TILE * token_pitch
    v_base = k_base + align(keys, 4) * token_pitch
    scores = v_base + keys * token_pitch
    result = scores + align(keys, 4) * query_pitch
    zero = result + QUERY_TILE * token_pitch
    table = zero + 16
    if table + 1040 > SPAD:
        raise ValueError("attention tile exceeds SPM")

    for head in range(heads):
        col = head * token_pitch
        for first in range(0, keys, QUERY_TILE):
            count = min(QUERY_TILE, keys - first)
            p.begin()
            if p.tiles == 0:
                p.dma(LD, WEIGHTS, table_offset, table, 1040)
                p.dma(LD, ZERO, 0, zero, 16)
            if first == 0:
                if keys % 4:
                    p.dma(LD, ZERO, 0, k_base + keys * token_pitch,
                          (align(keys, 4) - keys) * token_pitch)
                for src, local in ((k, k_base), (v, v_base)):
                    p.dma(LD, src.region, src.offset + col, local, token_pitch,
                          ((keys, token_pitch, src.pitch),))
            if count % 4:
                p.dma(LD, ZERO, 0, q_base + count * token_pitch,
                      (align(count, 4) - count) * token_pitch)
            p.dma(LD, q.region, q.offset + first * q.pitch + col, q_base, token_pitch,
                  ((count, token_pitch, q.pitch),))
            mxu = p.compute(MXU)
            cfg(p, 1, token_pitch, 2, token_pitch, 2)
            for key in range(0, keys, 4):
                for query in range(0, count, 4):
                    mxu.extend((init(zero), execute(k_base + key * token_pitch,
                                                   q_base + query * token_pitch, dim),
                                store(scores + key * query_pitch + query * 2, query_pitch)))
            p.post(MXU)
            p.wait(VPU, MXU, 2 * p.tiles + 1)
            ops = p.code[VPU]
            if p.tiles == 0:
                ops.append(vpu_word(VFLUT_LOAD, 0, 0, table))
            exp_softmax(ops, scores, keys, count, query_pitch)
            p.post(VPU)
            p.wait(MXU, VPU, p.tiles + 1)
            cfg(p, 1, 2, query_pitch, 2, token_pitch)
            for query in range(0, count, 4):
                for lane in range(0, dim, 4):
                    mxu.extend((init(zero), execute(scores + query * 2, v_base + lane * 2, keys),
                                store(result + query * token_pitch + lane * 2, token_pitch)))
            p.post(MXU)
            p.wait(ST, MXU, 2 * (p.tiles + 1))
            p.dma(ST, dst.region, dst.offset + first * dst.pitch + col, result, token_pitch,
                  ((count, token_pitch, dst.pitch),))
            p.end()
