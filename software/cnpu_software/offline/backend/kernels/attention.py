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


def causal_grouped(program, weights, q, k, v, dst, tile, *, head_dim, group_size, prefix=0):
    """Evaluate causal attention for the query heads sharing each KV head."""
    target = program.target
    beat = target.dma_beat
    width = 2 * head_dim
    keys_max = prefix + q.rows
    if k.rows < keys_max or v.rows < keys_max:
        raise ValueError("attention cache is shorter than the query prefix")
    data = function_table(-256, -4, math.exp, above=0x3c00)
    data = data.ljust(align(len(data), beat), b"\0")

    def layout(batch):
        lanes = batch * group_size
        pitch = align(2 * lanes, beat)
        scores = align(lanes * width, beat)
        result = scores + pitch * keys_max
        partial = result + lanes * width
        lut = partial + 2 * lanes * width
        return pitch, scores, result, partial, lut, align(lut + len(data), beat)

    batch = 1
    score_pitch, scores, result, partial, lut, cache = layout(batch)
    resident = cache + 2 * keys_max * width <= target.spad_bytes
    panel_rows = keys_max
    if not resident:
        panel_rows = 0
        # Pack the heads of several successive queries along the key-major score row.
        for count in range(min(4, tile.row_stop - tile.row_start), 0, -1):
            if 4 * count * group_size > target.vpu_reg_bytes:
                continue
            candidate = layout(count)
            panel = min(128, (target.spad_bytes - candidate[-1]) // (2 * width))
            if count > 1:
                panel -= panel % target.mxu_shape[2]
            if panel > 0:
                batch = count
                panel_rows = panel
                score_pitch, scores, result, partial, lut, cache = candidate
                break
    if panel_rows <= 0:
        raise ValueError("causal attention exceeds private Scratchpad")
    table_offset = weights(data)
    loads = products = queries = 0
    consumed = [0, 0]
    first_head, last_head = tile.col_start // head_dim, tile.col_stop // head_dim
    for group in range(first_head // group_size, math.ceil(last_head / group_size)):
        head = max(first_head, group * group_size)
        heads = min(last_head, (group + 1) * group_size) - head
        for row in range(tile.row_start, tile.row_stop, batch):
            rows = min(batch, tile.row_stop - row)
            lanes = rows * heads
            keys = prefix + row + rows
            program.wait(LD, ST, queries)
            if queries == 0:
                program.dma(LD, WEIGHTS, table_offset, lut, len(data))
            q.dma_rows(program, LD, row, rows, 0, col=head * width, size=heads * width)
            if resident and row == tile.row_start:
                k.dma_rows(program, LD, 0, keys_max, cache, col=group * width, size=width)
                v.dma_rows(program, LD, 0, keys_max, cache + panel_rows * width, col=group * width, size=width)

            for phase, tensor in enumerate((k, v)):
                for index, first in enumerate(range(0, keys, panel_rows)):
                    count = min(keys - first, panel_rows)
                    slot = phase if resident else (loads % 2)
                    local = cache + slot * panel_rows * width
                    if not resident:
                        program.wait(LD, MXU, consumed[slot])
                        tensor.dma_rows(program, LD, first, count, local, col=group * width, size=width)
                    if not resident or phase == 0:
                        program.post(LD)
                        loads += 1
                        program.wait(MXU, LD, loads)
                    if phase == 0:
                        program.mxu_run(local, 0, scores + first * score_pitch, rows=count, cols=lanes,
                                        k=head_dim, a_pitch=width, b_n=width, b_k=2, c_pitch=score_pitch)
                    else:
                        if index == 0:
                            program.wait(MXU, VPU, queries + 1)
                        last = first + count == keys
                        program.mxu_run(scores + first * score_pitch, local, result if last else partial,
                                        rows=lanes, cols=head_dim, k=count, a_pitch=2, a_k=score_pitch,
                                        b_n=2, b_k=width, c_pitch=width if last else 2 * width,
                                        initial=partial if first else 0, initial_mode=2 if first else 0,
                                        initial_pitch=2 * width, fp32=not last)
                    program.post(MXU)
                    products += 1
                    consumed[slot] = products
                if phase == 0:
                    program.wait(VPU, MXU, products)
                    if queries == 0:
                        program.vector(VALUES["VFLUT_LOAD"], 0, 0, lut)
                    # Only the last few keys need a mask. Earlier queries occupy
                    # the leading lanes, so a masked store preserves the valid scores.
                    # The exp LUT maps negative infinity to zero.
                    for index in range(1, rows):
                        masked = index * heads
                        address = scores + (prefix + row + index) * score_pitch
                        program.vector(VALUES["VFILL"], 0, masked, 0xfc00)
                        program.vector(VALUES["VST"], 0, masked, address)
                    softmax(program, scores, keys, lanes, score_pitch)
                    program.post(VPU)
            program.wait(ST, MXU, products)
            dst.dma_rows(program, ST, row, rows, result, col=head * width, size=heads * width)
            program.post(ST)
            queries += 1
