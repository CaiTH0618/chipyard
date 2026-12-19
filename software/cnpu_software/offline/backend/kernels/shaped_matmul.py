"""Scratchpad-bounded dense lowering for the shaped MXU."""

from dataclasses import replace

import numpy as np

from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align
from . import epilogue
from .streamed_matmul import SHAPED_WEIGHT_PANEL


def _pack_input(program, raw, identity, packed, rows, depth, raw_pitch, packed_pitch):
    for row in range(rows):
        program.mxu_shaped(raw + row * raw_pitch, identity, packed + 2 * row,
                           rows=depth, cols=1, k=1, a_k=raw_pitch, b_k=64, c_pitch=packed_pitch)


def emit(program, weights, src, dst, tile, *, weight=None, packed=None, bias=None, transform=None,
         postprocess=None, residual=None):
    target = program.target
    beat = target.dma_beat
    optimized = program.shaped_pipeline and transform is None
    max_rows = min(32, tile.row_stop - tile.row_start)
    panel = min(64, target.vpu_reg_bytes // 2)
    panel = panel // (beat // 2) * (beat // 2)
    depth_limit = min(256, align(src.cols, 32))
    reducing = postprocess in ("relu_max", "relu_avg", "relu_avg_partial")
    row_start, row_stop = tile.row_start, tile.row_stop
    if reducing and row_stop - row_start == 1:
        row_start, row_stop = 0, src.rows
        max_rows = min(32, src.rows)
    if not panel:
        raise ValueError("shaped matmul needs a beat-sized vector panel")

    if (optimized and program.shape_policy == "adaptive" and weight is not None
            and residual is None and postprocess in (None, "relu", "relu6", "relu_max")
            and row_stop - row_start > max_rows and tile.col_stop - tile.col_start > panel):
        resident_tile = replace(tile, row_start=row_start, row_stop=row_stop)
        if _resident_weights(program, weights, src, dst, resident_tile, weight, bias, postprocess, panel, max_rows):
            return

    def layout(depth, slots=1, a_pitch=64, *, resident_a=False):
        raw_pitch = depth * 2
        raw_b = max_rows * raw_pitch
        a = raw_b + (align(transform.cols * 2, 64) if transform is not None else 0)
        b_pitch = align(panel * 2, 64)
        b = a + (0 if resident_a else depth * a_pitch) + (31 * b_pitch if transform is not None else 0)
        if a_pitch == 128:
            # A and B advance at the same stride. Place A outside the two
            # 64-byte groups occupied by every B row in the Quad Scratchpad.
            b += (a + 128 - b) % 256
        operand_size = b + depth * b_pitch
        if a_pitch == 128:
            operand_size = align(operand_size, 256)
        seed = slots * operand_size
        partial = seed + align(2 * panel, 64) + 64
        result = partial + max_rows * panel * 4
        skip = result + max_rows * panel * 4
        end = skip + (max_rows * panel * 2 if residual is not None else 0)
        return raw_pitch, raw_b, a, b, b_pitch, operand_size, seed, partial, result, skip, end

    while depth_limit > 0 and layout(depth_limit)[-1] > target.spad_bytes:
        depth_limit -= 32
    if not depth_limit:
        raise ValueError("shaped matmul exceeds private Scratchpad")
    if optimized and max_rows == 1 and src.cols > depth_limit and layout(depth_limit, 2)[-1] > target.spad_bytes:
        # Single-row projections have a small FP32 partial sum. Shorten K
        # enough to prefetch the next panel, but limit the extra descriptors
        # and partial-sum traffic by keeping at least half the original depth.
        depth_limit = next((depth for depth in range(depth_limit - 32, depth_limit // 2 - 1, -32)
                            if layout(depth, 2)[-1] <= target.spad_bytes), depth_limit)
    several_rows = row_stop - row_start > max_rows
    several_panels = tile.col_stop - tile.col_start > panel
    if optimized and depth_limit < src.cols <= 0xffff:
        full_depth = align(src.cols, 32)
        if ((several_rows and layout(full_depth)[-1] <= target.spad_bytes)
                or (max_rows > 1 and several_panels and layout(full_depth, 2)[-1] <= target.spad_bytes)):
            # Keep all weights across row blocks, or reuse a complete packed
            # input across output panels while streaming their weights.
            depth_limit = full_depth
    one_part = src.cols <= depth_limit
    if (optimized and program.shape_policy == "adaptive" and weight is not None and postprocess is None
            and residual is None and not one_part and several_rows and several_panels
            and _split_k_panels(program, weights, src, dst, tile, weight, bias, max_rows, panel, depth_limit)):
        return
    # The packed dynamic transform is invariant across row blocks too.
    keep_weights = program.shaped_pipeline and one_part and several_rows
    keep_input = optimized and one_part and not several_rows
    prefetch = optimized and (not one_part or keep_input and several_panels)
    slots = 2 if prefetch and layout(depth_limit, 2)[-1] <= target.spad_bytes else 1
    a_pitch = 64
    if optimized and max_rows > 1 and panel == 64 and layout(depth_limit, slots, 128)[-1] <= target.spad_bytes:
        a_pitch = 128
    compact_input = False
    if (optimized and program.shape_policy == "adaptive" and packed is not None
            and not one_part and not several_rows and several_panels):
        # These projections share the same activation across all weight panels.
        # Reserve one K-major copy and reuse it directly instead of also
        # allocating a private packed A inside each raw-input/weight slot.
        packed_bytes = src.cols * 64
        for depth in range(depth_limit, depth_limit // 2 - 1, -32):
            scratch_end = layout(depth, 2, resident_a=True)[-1]
            if align(scratch_end, 64) + packed_bytes <= target.spad_bytes:
                compact_input = True
                depth_limit, slots, a_pitch = depth, 2, 64
                break
    raw_pitch, raw_b, a_base, b_base, b_pitch, slot_size, seed, partial, result, skip, end = layout(
        depth_limit, slots, a_pitch, resident_a=compact_input)
    resident_input = align(end, 64)
    if a_pitch == 128:
        resident_input += (a_base - resident_input) % 256
    keep_split_input = (optimized and not one_part and not several_rows and several_panels
                        and resident_input + src.cols * a_pitch <= target.spad_bytes)
    extra = align(resident_input + src.cols * a_pitch if keep_split_input else end, 64)
    extra_seed = extra
    extra_result = extra_seed + align(panel * 2, 64)
    extra_skip = extra_result + max_rows * panel * 2
    double_output = (optimized and not reducing
                     and (several_rows or several_panels)
                     and extra_skip + (max_rows * panel * 2 if residual is not None else 0) <= target.spad_bytes)
    one = seed + align(2 * panel, 64)
    one_bus = weights(b"\x00\x3c" + bytes(62))
    zeros = weights(bytes(depth_limit * b_pitch)) if transform is not None else None
    blocked = (packed is not None and optimized and panel == SHAPED_WEIGHT_PANEL
               and (dst.cols | tile.col_start | tile.col_stop) % panel == 0)
    if packed is not None:
        weight_base = packed.address(weights, target.mxu_shape[1], shaped=True, blocked=blocked)
        weight_pitch = align(2 * dst.cols, 64)
    if weight is not None:
        matrix = np.frombuffer(weight, dtype="<u2").reshape(dst.cols, src.cols)
        bias = bias if bias is not None else bytes(dst.cols * 2)
    tiles = loads = products = 0

    for col in range(tile.col_start, tile.col_stop, panel):
        cols = min(panel, tile.col_stop - col)
        valid = min(cols, dst.cols - col)
        if valid <= 0 or cols * 2 % beat:
            raise ValueError("invalid shaped output panel")
        if weight is not None:
            bias_bus = weights(bias[2 * col:2 * (col + valid)].ljust(cols * 2, b"\0"))
            panels = []
            for first in range(0, src.cols, depth_limit):
                depth = min(depth_limit, src.cols - first)
                data = np.zeros((depth, b_pitch // 2), dtype="<u2")
                data[:, :valid] = matrix[col:col + valid, first:first + depth].T
                panels.append(weights(data.tobytes()))
        for row in range(row_start, row_stop, max_rows):
            rows = min(max_rows, row_stop - row)
            alternate = double_output and tiles % 2
            tile_seed = extra_seed if alternate else seed
            tile_result = extra_result if alternate else result
            tile_skip = extra_skip if alternate else skip
            for part, first in enumerate(range(0, src.cols, depth_limit)):
                depth = min(depth_limit, src.cols - first)
                last_k = first + depth == src.cols
                slot = products % slots
                raw = slot * slot_size
                a = resident_input + first * a_pitch if keep_split_input else a_base + (0 if keep_input else raw)
                b = b_base + raw
                load_input = not (keep_input or keep_split_input) or col == tile.col_start
                load_weights = not keep_weights or row == row_start
                program.wait(LD, MXU, max(0, products + 1 - slots))
                if first == 0:
                    program.wait(LD, ST, max(0, tiles - int(double_output)))
                    if not tiles:
                        program.dma(LD, WEIGHTS, one_bus, one, 64)
                    if weight is not None and (load_weights or double_output and row <= row_start + max_rows):
                        program.dma(LD, WEIGHTS, bias_bus, tile_seed, cols * 2)
                    if residual is not None:
                        residual.dma_rows(program, LD, row, rows, tile_skip, col=2 * col, size=cols * 2)
                if load_input:
                    src.dma_rows(program, LD, row, rows, raw, col=2 * first, size=align(2 * depth, beat),
                                 local_pitch=raw_pitch)
                if transform is not None:
                    if load_weights:
                        program.dma(LD, WEIGHTS, zeros, b, depth * b_pitch)
                        transform.dma_rows(program, LD, 0, 1, raw_b)
                elif load_weights and blocked:
                    offset = (col * src.cols + first * panel) * 2
                    program.dma(LD, WEIGHTS, weight_base + offset, b, depth * b_pitch, stage=True)
                elif load_weights and packed is not None:
                    program.dma(LD, WEIGHTS, weight_base + first * weight_pitch + 2 * col, b, 2 * cols,
                                rows=depth, local_pitch=b_pitch, bus_pitch=weight_pitch, stage=True)
                elif load_weights:
                    program.dma(LD, WEIGHTS, panels[part], b, depth * b_pitch, stage=True)
                program.post(LD)
                loads += 1
                program.wait(MXU, LD, loads)
                if load_input:
                    _pack_input(program, raw, one, a, rows, depth, raw_pitch, a_pitch)
                if transform is not None and load_weights:
                    for lane in range(valid):
                        start = (col + lane) * src.cols + first
                        leading = start % 32
                        program.mxu_shaped(raw_b + 2 * (start - leading), one,
                                           b + 2 * lane - leading * b_pitch,
                                           rows=depth + leading, cols=1, k=1,
                                           a_k=align(2 * (depth + leading), 64),
                                           b_k=64, c_pitch=b_pitch)
                program.mxu_shaped(a, b, tile_result if last_k else partial, rows=rows, cols=cols, k=depth,
                                   a_k=a_pitch, b_k=b_pitch, c_pitch=cols * (2 if last_k else 4),
                                   initial=partial if first else tile_seed,
                                   initial_mode=2 if first else (1 if weight is not None else 0),
                                   initial_pitch=4 * cols, fp32=not last_k)
                program.post(MXU)
                products += 1
            tiles += 1
            last_row = row + rows == row_stop
            if postprocess:
                program.wait(VPU, MXU, products)
                epilogue.emit(program, tile_result, rows, cols, postprocess, first=row == row_start,
                              last=last_row, residual=tile_skip if residual is not None else None, count=src.rows)
                program.post(VPU)
            program.wait(ST, VPU if postprocess else MXU, tiles if postprocess else products)
            if not reducing:
                dst.dma_rows(program, ST, row, rows, tile_result, col=2 * col, size=2 * cols)
            elif last_row:
                width = 4 if postprocess == "relu_avg_partial" else 2
                program.dma(ST, dst.region, dst.offset + col * width, result, cols * width)
            program.post(ST)


def _split_k_panels(program, weights, src, dst, tile, weight, bias, band, panel, depth):
    """Share each split-K activation across output panels with private FP32 sums."""
    target = program.target
    columns = range(tile.col_start, tile.col_stop, panel)
    a_pitch = 128
    b_pitch = align(2 * panel, 64)
    panel_bytes = b_pitch + band * panel * 6

    def layout(k):
        raw_pitch = k * 2
        raw_bytes = band * raw_pitch
        input_bytes = align(raw_bytes + k * a_pitch, 256)
        b_bytes = k * b_pitch
        b_base = 2 * input_bytes
        b_base += (raw_bytes + 128 - b_base) % 256
        scratch = b_base + 2 * b_bytes + 64
        capacity = (target.spad_bytes - scratch) // panel_bytes
        return raw_pitch, raw_bytes, input_bytes, b_bytes, b_base, scratch, capacity

    group = min(len(columns), layout(depth)[-1])
    if group < 2:
        return False
    # Increase K only if every output panel in the group still fits and
    # there is one less partial-sum round trip.
    chunks = (src.cols + depth - 1) // depth
    for candidate in range(min(512, align(src.cols, 32)), depth, -32):
        if layout(candidate)[-1] >= group and (src.cols + candidate - 1) // candidate < chunks:
            depth = candidate
            break
    raw_pitch, raw_bytes, input_bytes, b_bytes, b_base, scratch, _ = layout(depth)
    one = scratch - 64

    matrix = np.frombuffer(weight, "<u2").reshape(dst.cols, src.cols)
    bias = bias if bias is not None else bytes(2 * dst.cols)
    program.dma(LD, WEIGHTS, weights(b"\x00\x3c" + bytes(62)), one, 64)
    loads = products = stores = input_part = 0
    input_released = [0, 0]
    result_released = [0] * group
    for first_col in range(0, len(columns), group):
        program.wait(LD, MXU, products)
        panels = []
        for index, col in enumerate(columns[first_col:first_col + group]):
            cols = min(panel, tile.col_stop - col)
            valid = min(cols, dst.cols - col)
            seed = scratch + index * panel_bytes
            program.dma(LD, WEIGHTS, weights(bias[2 * col:2 * (col + valid)].ljust(2 * cols, b"\0")),
                        seed, 2 * cols)
            packed = np.zeros((src.cols, b_pitch // 2), "<u2")
            packed[:, :valid] = matrix[col:col + valid].T
            panels.append((col, cols, seed, weights(packed.tobytes())))
        for row in range(tile.row_start, tile.row_stop, band):
            rows = min(band, tile.row_stop - row)
            for first in range(0, src.cols, depth):
                count = min(depth, src.cols - first)
                last = first + count == src.cols
                slot = input_part % 2
                raw = slot * input_bytes
                a = raw + raw_bytes
                program.wait(LD, MXU, input_released[slot])
                src.dma_rows(program, LD, row, rows, raw, col=2 * first,
                             size=align(2 * count, target.dma_beat), local_pitch=raw_pitch)
                for index, (col, cols, seed, bus) in enumerate(panels):
                    b = b_base + products % 2 * b_bytes
                    partial = seed + b_pitch
                    result = partial + band * panel * 4
                    program.wait(LD, MXU, max(0, products - 1))
                    program.dma(LD, WEIGHTS, bus + first * b_pitch, b, count * b_pitch, stage=True)
                    loads += 1
                    program.post(LD)
                    program.wait(MXU, LD, loads)
                    if index == 0:
                        _pack_input(program, raw, one, a, rows, count, raw_pitch, a_pitch)
                    if last:
                        program.wait(MXU, ST, result_released[index])
                    program.mxu_shaped(a, b, result if last else partial, rows=rows, cols=cols, k=count,
                                       a_k=a_pitch, b_k=b_pitch, c_pitch=cols * (2 if last else 4),
                                       initial=partial if first else seed, initial_mode=2 if first else 1,
                                       initial_pitch=4 * cols, fp32=not last)
                    products += 1
                    program.post(MXU)
                    if last:
                        program.wait(ST, MXU, products)
                        dst.dma_rows(program, ST, row, rows, result, col=2 * col, size=2 * cols)
                        stores += 1
                        program.post(ST)
                        result_released[index] = stores
                input_released[slot] = products
                input_part += 1
    return True


def _resident_weights(program, weights, src, dst, tile, weight, bias, postprocess, panel, band):
    """Pack each activation band once per group of resident weight panels."""
    target = program.target
    depth = src.cols
    if depth > 0xffff:
        return False
    reduction = postprocess == "relu_max"
    columns = range(tile.col_start, tile.col_stop, panel)
    if reduction and len(columns) + 2 > target.vpu_regs:
        # Each resident panel keeps its own maximum across bands.
        return False
    raw_pitch = align(2 * depth, 64)
    raw_size = band * raw_pitch

    def layout(panel, a_pitch, input_slots):
        columns = range(tile.col_start, tile.col_stop, panel)
        weight_pitch = align(panel * 2, 64)
        weight_bytes = depth * weight_pitch
        output_bytes = band * weight_pitch
        slot = align(raw_size + depth * a_pitch, 256)
        weight_start = input_slots * slot
        # Give equally strided operands disjoint banks where possible.
        weight_start += (raw_size + weight_pitch - weight_start) % 256
        weight_slot = align(weight_bytes + weight_pitch, 256)
        capacity = target.spad_bytes - weight_start - 64 - 2 * output_bytes
        panels = min(len(columns), capacity // weight_slot)
        return columns, weight_pitch, weight_bytes, output_bytes, slot, weight_start, weight_slot, panels

    input_slots = 2
    for a_pitch in (128, 64):
        scratch = layout(panel, a_pitch, input_slots)
        if scratch[-1] == len(scratch[0]):
            break
    else:
        # Long projections can trade smaller weight groups for a full K run
        # and a shared packed input. Keep the original schedule for short K
        # and fused epilogues that benefit from wider output panels.
        if depth <= 512 or postprocess is not None:
            return False
        original_panel = panel
        panel = min(32, panel)
        input_slots, a_pitch = 1, 64
        scratch = layout(panel, a_pitch, input_slots)
        if scratch[-1] * panel <= original_panel:
            return False
    columns, weight_pitch, weight_bytes, output_bytes, slot, weight_start, weight_slot, panels = scratch
    one = weight_start + panels * weight_slot
    result = one + 64
    matrix = np.frombuffer(weight, "<u2").reshape(dst.cols, depth)
    bias = bias if bias is not None else bytes(dst.cols * 2)
    identity = weights(b"\x00\x3c" + bytes(62))
    products = loads = 0
    packed_bands = 0
    program.dma(LD, WEIGHTS, identity, one, 64)
    for group in range(0, len(columns), panels):
        program.wait(LD, MXU, products)
        for band_index, row in enumerate(range(tile.row_start, tile.row_stop, band)):
            rows = min(band, tile.row_stop - row)
            raw = band_index % input_slots * slot
            a = raw + raw_size
            for index, col in enumerate(columns[group:group + panels]):
                cols = min(panel, tile.col_stop - col)
                b = weight_start + index * weight_slot
                seed = b + weight_bytes
                if index == 0:
                    if input_slots == 1:
                        program.wait(LD, MXU, packed_bands, counter=1)
                    else:
                        program.wait(LD, MXU, max(0, products - panels))
                    src.dma_rows(program, LD, row, rows, raw, size=align(2 * depth, target.dma_beat),
                                 local_pitch=raw_pitch)
                if not band_index:
                    valid = min(cols, dst.cols - col)
                    packed = np.zeros((depth, weight_pitch // 2), "<u2")
                    packed[:, :valid] = matrix[col:col + valid].T
                    seeds = bias[2 * col:2 * (col + valid)].ljust(2 * cols, b"\0")
                    program.dma(LD, WEIGHTS, weights(packed.tobytes()), b, weight_bytes, stage=True)
                    program.dma(LD, WEIGHTS, weights(seeds), seed, 2 * cols)
                if index == 0 or not band_index:
                    loads += 1
                    program.post(LD)
                    program.wait(MXU, LD, loads)
                if index == 0:
                    _pack_input(program, raw, one, a, rows, depth, raw_pitch, a_pitch)
                    if input_slots == 1:
                        # LD can refill raw A while the MXU reads the packed copy.
                        packed_bands += 1
                        program.post(MXU, counter=1)
                output = result + products % 2 * output_bytes
                program.wait(MXU, ST, max(0, products - 1))
                program.mxu_shaped(a, b, output, rows=rows, cols=cols, k=depth,
                                   a_k=a_pitch, b_k=weight_pitch, c_pitch=cols * 2,
                                   initial=seed, initial_mode=1)
                products += 1
                program.post(MXU)
                if postprocess:
                    program.wait(VPU, MXU, products)
                    epilogue.emit(program, output, rows, cols, postprocess, first=not band_index,
                                  last=row + rows == tile.row_stop, coalesce=True,
                                  maximum_reg=index + 2 if reduction else 0)
                    program.post(VPU)
                program.wait(ST, VPU if postprocess else MXU, products)
                if not reduction:
                    dst.dma_rows(program, ST, row, rows, output, col=2 * col, size=2 * cols)
                elif row + rows == tile.row_stop:
                    program.dma(ST, dst.region, dst.offset + 2 * col, output, 2 * cols)
                program.post(ST)
    return True
