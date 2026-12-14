"""Fused expand, GELU and project with private activation tiles."""
from functools import lru_cache
import math

from ..contract import VALUES
from ..program import LD, MXU, SHARED_BUS, ST, VPU, WEIGHTS
from ..target import align
from . import attention, matmul


def gelu_table(beat):
    table = attention.function_table(-128, -4, lambda x: 0.5 * x * math.erfc(-x / math.sqrt(2)),
                                     flags=0x28, below=0x8000)
    return table.ljust(align(len(table), beat), b"\0")


@lru_cache(maxsize=512)
def layout(target, tokens, hidden, input_pitch, output_pitch, table_bytes, *, input_shared, partial_shared):
    """Compare HBM and Shared SPM DMA payload for fitting MLP tiles."""
    alignment = max(target.mxu_beats)
    grain = target.dma_beat // 2
    matrix_rows = target.mxu_shape[0]
    candidates = []
    for depth in (1024, 768, 512, 384, 320, 256, 192, 128, 64, 32, grain):
        if depth > hidden or depth % grain:
            continue
        slices = math.ceil(hidden / depth)
        for up in (192, 128, 96, 64, 48, 32, 16):
            if up > depth:
                continue
            up_loads = (hidden // depth) * math.ceil(depth / up) + math.ceil(hidden % depth / up)
            full_k = input_pitch // 2
            for up_k in (full_k, *(width for width in (384, 256, 128, 64) if width < full_k)):
                for down in (64, 32, 16):
                    if down * 2 > output_pitch:
                        continue
                    for keep_input in ((False, True) if up_k == full_k else (False,)):
                        for keep_partial in (False, True):
                            for rows in range(matrix_rows, align(tokens, matrix_rows) + 1, matrix_rows):
                                expand_bytes = up * (2 * up_k + 2)
                                if up_k != full_k:
                                    expand_bytes += rows * up * 4
                                project_bytes = down * (2 * depth + 2) + rows * 6 * down
                                end = align(table_bytes + rows * depth * 2, alignment)
                                if keep_partial:
                                    end += rows * 2 * output_pitch
                                remaining = target.spad_bytes - end
                                if keep_input:
                                    a_rows = rows
                                    if max(expand_bytes, project_bytes) + rows * up_k * 2 > remaining:
                                        break
                                else:
                                    a_rows = min(rows, (remaining - expand_bytes) // (2 * up_k))
                                    a_rows = a_rows // matrix_rows * matrix_rows
                                if a_rows < matrix_rows or project_bytes > remaining:
                                    break
                                blocks = math.ceil(tokens / rows)
                                a_reads = (1 if keep_input else up_loads) * input_pitch
                                spills = 0 if keep_partial else 4 * (slices - 1) * output_pitch
                                weights = blocks * (hidden * (input_pitch + output_pitch + 2) + output_pitch)
                                shared = a_reads * input_shared + spills * partial_shared
                                total = weights + (a_reads + spills) * tokens
                                hbm = total - shared
                                last_rows = tokens - (blocks - 1) * rows
                                row_groups = (blocks - 1) * math.ceil(rows / a_rows) + math.ceil(last_rows / a_rows)
                                # Estimate the command and descriptor traffic of
                                # smaller expansion chunks fetched from memory.
                                issue_bytes = 80 * row_groups * up_loads * math.ceil(full_k / up_k)
                                # A Shared SPM byte still consumes DMA bandwidth. Prefer
                                # fewer transfers when they save little HBM traffic.
                                candidates.append((4 * (hbm + issue_bytes) + shared, hbm, -rows, -up_k, -up, -down,
                                                   -depth, -a_rows, keep_input, keep_partial))
    if not candidates:
        raise ValueError("fused MLP tile exceeds private Scratchpad")
    _, _, rows, up_k, up, down, depth, a_rows, keep_input, keep_partial = min(candidates)
    return -rows, -up_k, -up, -down, -depth, -a_rows, keep_input, keep_partial


def emit(program, weights, src, dst, partial, tile, *, up, down):
    import numpy as np

    target = program.target
    beat = target.dma_beat
    alignment = max(target.mxu_beats)
    lanes = target.mxu_shape[1]
    up_weight, up_bias = up
    down_weight, down_bias = down
    hidden = len(up_bias) // 2
    down_matrix = np.frombuffer(down_weight, "<f2").reshape(dst.cols, hidden)
    a_pitch, c_pitch, p_pitch = (tensor.pitch(target) for tensor in (src, dst, partial))
    table = gelu_table(beat)
    tokens = tile.row_stop - tile.row_start

    def shared_rows(tensor):
        if tensor.region == SHARED_BUS:
            return tokens
        return max(0, min(tile.row_stop, tensor.shared_rows) - tile.row_start)

    rows, up_k, up_cols, down_cols, depth, a_rows, keep_input, keep_partial = layout(
        target, tokens, hidden, a_pitch, c_pitch, len(table),
        input_shared=shared_rows(src), partial_shared=shared_rows(partial))
    act = len(table)
    act_pitch = depth * 2
    private_partial = align(act + rows * act_pitch, alignment)
    buffer = private_partial + (rows * p_pitch if keep_partial else 0)
    up_b = buffer + a_rows * up_k * 2
    down_b = up_b if keep_input else buffer
    up_bias_at = up_b + up_cols * up_k * 2
    expand_acc = up_bias_at + up_cols * 2
    down_bias_at = down_b + down_cols * act_pitch
    acc = down_bias_at + down_cols * 2
    result = acc + rows * down_cols * 4
    up_matrix = np.frombuffer(up_weight, "<f2").reshape(hidden, src.cols)

    up_panels = {}
    down_panels = {}
    for start in range(0, hidden, depth):
        width = min(depth, hidden - start)
        for col in range(start, start + width, up_cols):
            count = min(up_cols, start + width - col)
            bias = up_bias[2 * col:2 * (col + count)]
            chunks = []
            for k_start in range(0, src.cols, up_k):
                k = min(up_k, src.cols - k_start)
                matrix = up_matrix[col:col + count, k_start:k_start + k].tobytes()
                panel, _ = matmul.pack_panel(matrix, bias, k, k, 0, count, count, lanes)
                chunks.append((k_start, k, weights(panel + bias if k_start == 0 else panel)))
            up_panels[col] = chunks
        for col in range(tile.col_start, tile.col_stop, down_cols):
            count = min(down_cols, tile.col_stop - col)
            matrix = down_matrix[col:col + count, start:start + width].tobytes()
            bias = down_bias[2 * col:2 * (col + count)]
            panel, _ = matmul.pack_panel(matrix, bias, width, width, 0, count, count, lanes)
            down_panels[start, col] = weights(panel), weights(bias)

    loaded = computed = stored = activated = 0
    program.dma(LD, WEIGHTS, weights(table), 0, len(table))
    for first in range(tile.row_start, tile.row_stop, rows):
        count = min(rows, tile.row_stop - first)
        if keep_input:
            program.wait(LD, ST, stored)
            src.dma_rows(program, LD, first, count, buffer)
        for start in range(0, hidden, depth):
            width = min(depth, hidden - start)
            last = start + width == hidden
            program.wait(LD, ST, stored)
            for col in range(start, start + width, up_cols):
                columns = min(up_cols, start + width - col)
                for k_start, k, offset in up_panels[col]:
                    final_k = k_start + k == src.cols
                    program.wait(LD, MXU, computed)
                    panel_bytes = columns * k * 2
                    program.dma(LD, WEIGHTS, offset, up_b, panel_bytes)
                    if k_start == 0:
                        program.dma(LD, WEIGHTS, offset + panel_bytes, up_bias_at, 2 * columns)
                    for row in range(0, count, a_rows):
                        block = min(a_rows, count - row)
                        if not keep_input:
                            program.wait(LD, MXU, computed)
                            src.dma_rows(program, LD, first + row, block, buffer,
                                         col=2 * k_start, size=2 * k)
                        program.post(LD)
                        loaded += 1
                        program.wait(MXU, LD, loaded)
                        wide = expand_acc + row * columns * 4
                        output = act + row * act_pitch + (col - start) * 2
                        program.mxu_run(buffer, up_b, output if final_k else wide,
                                        rows=block, cols=columns, k=k,
                                        a_pitch=2 * k, b_n=2, b_k=2 * lanes,
                                        c_pitch=act_pitch if final_k else 4 * columns,
                                        group_pitch=k * 2 * lanes, initial=wide if k_start else up_bias_at,
                                        initial_mode=2 if k_start else 1, initial_pitch=4 * columns,
                                        fp32=not final_k)
                        program.post(MXU)
                        computed += 1

            program.wait(VPU, MXU, computed)
            if activated == 0:
                program.vector(VALUES["VFLUT_LOAD"], 0, 0, 0)
            vector_lanes = target.vpu_reg_bytes // 2
            for row in range(count):
                for col in range(0, width, vector_lanes):
                    length = min(vector_lanes, width - col)
                    address = act + row * act_pitch + col * 2
                    program.vector(VALUES["VLD"], 0, length, address)
                    program.vector(VALUES["VFLUT"], 0, length, 0)
                    program.vector(VALUES["VST"], 0, length, address)
            program.post(VPU)
            activated += 1

            for col in range(tile.col_start, tile.col_stop, down_cols):
                columns = min(down_cols, tile.col_stop - col)
                panel, bias = down_panels[start, col]
                program.wait(LD, ST, stored)
                program.wait(LD, MXU, computed)
                program.dma(LD, WEIGHTS, panel, down_b, columns * width * 2)
                accum = private_partial + 4 * col if keep_partial else acc
                accum_pitch = p_pitch if keep_partial else 4 * columns
                if start and not keep_partial:
                    partial.dma_rows(program, LD, first, count, accum, col=4 * col, size=4 * columns)
                elif not start:
                    program.dma(LD, WEIGHTS, bias, down_bias_at, 2 * columns)
                program.post(LD)
                loaded += 1
                program.wait(MXU, LD, loaded)
                program.wait(MXU, VPU, activated)
                program.mxu_run(act, down_b, result if last else accum, rows=count, cols=columns, k=width,
                                a_pitch=act_pitch, b_n=2, b_k=2 * lanes,
                                c_pitch=2 * columns if last else accum_pitch, group_pitch=width * 2 * lanes,
                                initial=accum if start else down_bias_at, initial_pitch=accum_pitch,
                                initial_mode=2 if start else 1, fp32=not last)
                program.post(MXU)
                computed += 1
                if last or not keep_partial:
                    program.wait(ST, MXU, computed)
                    if last:
                        dst.dma_rows(program, ST, first, count, result, col=2 * col, size=2 * columns)
                    else:
                        partial.dma_rows(program, ST, first, count, accum, col=4 * col, size=4 * columns)
                    program.post(ST)
                    stored += 1


def swiglu(program, weights, gate, up, dst, tile):
    """Apply the SiLU lookup table to the gate and multiply by the up projection."""
    target = program.target
    beat = target.dma_beat
    table = attention.function_table(-128, -4, lambda x: x / (1 + math.exp(-x)),
                                     flags=0x28, below=0x8000)
    table = table.ljust(align(len(table), beat), b"\0")
    table_at = weights(table)
    width = 2 * (tile.col_stop - tile.col_start)
    row_limit = (target.spad_bytes - len(table)) // (2 * width)
    if not row_limit:
        raise ValueError("SwiGLU tile exceeds private Scratchpad")
    lanes = target.vpu_reg_bytes // 2
    for ticket, row in enumerate(range(tile.row_start, tile.row_stop, row_limit), 1):
        count = min(row_limit, tile.row_stop - row)
        span = count * width
        program.wait(LD, ST, ticket - 1)
        if ticket == 1:
            program.dma(LD, WEIGHTS, table_at, 0, len(table))
        gate.dma_rows(program, LD, row, count, len(table), col=2 * tile.col_start, size=width)
        up.dma_rows(program, LD, row, count, len(table) + span, col=2 * tile.col_start, size=width)
        program.post(LD)
        program.wait(VPU, LD, ticket)
        if ticket == 1:
            program.vector(VALUES["VFLUT_LOAD"], 0, 0, 0)
        for offset in range(0, span, 2 * lanes):
            vl = min(lanes, (span - offset) // 2)
            local = len(table) + offset
            program.vector(VALUES["VLD"], 0, vl, local)
            program.vector(VALUES["VLD"], 1, vl, local + span)
            program.vector(VALUES["VFLUT"], 0, vl, 0)
            program.vector(VALUES["VMUL"], 0, vl, 1 << 6)
            program.vector(VALUES["VST"], 0, vl, local)
        program.post(VPU)
        program.wait(ST, VPU, ticket)
        dst.dma_rows(program, ST, row, count, len(table), col=2 * tile.col_start, size=width)
        program.post(ST)
