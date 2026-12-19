"""Lower spatial convolution through dense MXU panels or VPU depthwise products."""

from math import gcd

import numpy as np

from ..contract import VALUES
from ..program import LD, MXU, SHARED_BUS, ST, VPU, WEIGHTS
from ..target import align
from ..tiling import Tile
from . import epilogue


def emit(program, weights, src, dst, *, hw, kernel, stride, padding, weight, bias,
         postprocess, tile=None, rgb=False, depthwise=False):
    target = program.target
    beat = target.dma_beat
    height, width = hw
    out_width = (width + 2 * padding - kernel) // stride + 1
    channels = 3 if rgb else src.cols
    tile = tile or Tile(0, dst.rows, 0, dst.pitch(target) // 2)
    optimized = program.shaped_pipeline
    tile_width = tile.col_stop - tile.col_start
    cols = 32 if optimized and not depthwise and tile_width % 32 == 0 and target.vpu_reg_bytes >= 128 else beat // 2
    k_limit = 512 if not depthwise else 1
    depth = min(channels, k_limit)
    raw_pitch = align(2 * (cols if depthwise else depth), 64)
    separate_banks = optimized and not depthwise
    # Quad private Scratchpad interleaves 16 banks of 16 bytes. Equal
    # 64-byte K strides keep corresponding A and B reads a bank group apart.
    bank_period = 256

    def filter_base(after, packed):
        return after + (packed + packed_pitch - after) % bank_period if separate_banks else after

    adaptive_spatial = program.shape_policy == "adaptive" and not depthwise and not rgb
    # A whole window avoids partial-sum traffic for narrow inputs. For wider
    # inputs the per-tap pipeline overlaps reads better than the fused window.
    fused_spatial = adaptive_spatial and kernel == 3 and channels in (3, 32, 64)
    if optimized and kernel > 1 and (rgb or fused_spatial) and _fused_window(
            program, weights, src, dst, tile, hw, kernel, stride, padding, cols, weight, bias, postprocess, rgb=rgb):
        return

    packed_pitch = filter_pitch = 64
    out_bytes = 2 * cols

    def layout(rows, slots):
        raw = align(width * 8, 64) if rgb else rows * raw_pitch
        packed = raw + (31 * 64 if rgb else 0)
        b = filter_base(packed + (0 if depthwise else depth * packed_pitch), packed)
        slot_size = b + (beat if depthwise else depth * filter_pitch)
        if separate_banks:
            slot_size = align(slot_size, bank_period)
        one = slots * slot_size
        bias_at = one + 64
        partial = bias_at + align(out_bytes, 64)
        result = partial + rows * cols * 4
        return packed, b, slot_size, one, bias_at, partial, result, result + rows * out_bytes

    if (optimized and adaptive_spatial and kernel == 3 and cols == 32
            and tile_width % 64 == 0 and target.vpu_reg_bytes >= 128 and 128 <= channels <= 256):
        # Reuse each packed activation across twice as many output channels.
        # Keep all taps resident and preserve both input buffers before using
        # the wider panel. Otherwise the extra filter traffic can erase reuse.
        cols, out_bytes = 64, 128
        packed_pitch = filter_pitch = 128
        end = layout(16, 2)[-1]
        if end + kernel ** 2 * (channels * filter_pitch + bank_period) > target.spad_bytes:
            cols, out_bytes = 32, 64
            packed_pitch = filter_pitch = 64

    panel_rows = next((rows for rows in (16, 8, 4, 1) if layout(rows, 1)[-1] <= target.spad_bytes), 0)
    if not panel_rows:
        raise ValueError("shaped convolution panel exceeds private Scratchpad")
    keep_weights = optimized and kernel == 1 and channels <= k_limit
    slots = 2 if optimized and not keep_weights and layout(panel_rows, 2)[-1] <= target.spad_bytes else 1
    filter_reserve = kernel ** 2 * (channels * filter_pitch + bank_period) if filter_pitch == 128 else 0
    if (optimized and adaptive_spatial and kernel == 3 and out_width >= 24
            and layout(32, slots)[-1] + filter_reserve <= target.spad_bytes):
        panel_rows = 32
    packed_base, b_base, slot_size, one, bias_at, partial, result, scratch_end = layout(panel_rows, slots)
    steps = [(ky, kx, first, min(k_limit, channels - first))
             for ky in range(kernel) for kx in range(kernel)
             for first in range(0, 1 if depthwise else channels, k_limit)]
    resident_taps = {}
    if optimized and not depthwise and not keep_weights and tile.row_stop - tile.row_start > panel_rows:
        # Keep filter panels across output blocks without displacing the two input
        # buffers. Uncached taps continue to use the B area in each input slot.
        cursor = align(scratch_end, 64)
        for tap, (_, _, _, count) in enumerate(steps):
            base = filter_base(cursor, packed_base)
            end = base + count * filter_pitch
            if end <= target.spad_bytes:
                resident_taps[tap] = base
                cursor = end
    identity = weights(b"\x00\x3c" + bytes(62)) if not depthwise else None
    zero = weights(bytes(beat * panel_rows if depthwise else depth * packed_pitch))
    filters = np.frombuffer(weight, "<u2").reshape(dst.cols, 1 if depthwise else channels, kernel, kernel)
    loads = computes = stores = 0
    compute_stream = VPU if depthwise else MXU

    def vec(op, dst_reg, length, operand=0, *, wide=False):
        program.vector(VALUES[op], dst_reg, length, operand, wide=wide)

    def load_pixels(y, x0, first, stop, local, local_pitch, load_size, channel):
        source = y * width + x0 + first * stride
        pitch = src.pitch(target)
        shared = max(0, min(stop - first, (src.shared_rows - source + stride - 1) // stride))
        for region, base, skip, copies in (
                (SHARED_BUS, src.shared_offset, 0, shared),
                (src.region, src.offset, shared, stop - first - shared)):
            if copies:
                program.dma(LD, region, base + (source + skip * stride) * pitch + channel,
                            local + skip * local_pitch, load_size, rows=copies,
                            local_pitch=local_pitch, bus_pitch=pitch * stride)

    def depthwise_groups():
        # Keep three weight vectors in registers for a band of pixels. Each
        # intermediate accumulator stays in registers across those three taps.
        group = 3
        slots = 2
        pixels_per_vector = min(panel_rows, target.vpu_reg_bytes // (4 * cols))
        if not pixels_per_vector:
            return False
        reuse_window = (program.shape_policy == "adaptive" and kernel == 3 and stride in (1, 2)
                        and postprocess in (None, "relu", "relu6"))
        filter_bytes = beat * pixels_per_vector
        result_slots = 2 if reuse_window else 1

        def scratch(band):
            pitch = (band + ((kernel - 1) // stride if reuse_window else 0)) * beat
            slot = group * pitch
            taps = slots * slot
            seed = taps + len(steps) * filter_bytes
            accumulator = seed + filter_bytes
            output = accumulator + 2 * band * beat
            return pitch, slot, taps, seed, accumulator, output, output + result_slots * band * beat

        band = min(out_width, 128) if reuse_window else panel_rows
        if scratch(band)[-1] > target.spad_bytes:
            band = panel_rows
        window_pitch, slot_size, filter_at, bias_at, partial, result, end = scratch(band)
        if end > target.spad_bytes:
            return False
        if reuse_window:
            window_zero = weights(bytes(window_pitch))
            if postprocess == "relu6":
                vec("VFILL", 1, 1, 0x4600)  # FP16 6, broadcast during the clamp.
        loads = computes = stores = 0
        for col in range(tile.col_start, tile.col_stop, cols):
            valid = min(cols, dst.cols - col)
            taps = b"".join(filters[col:col + valid, 0, ky, kx].tobytes().ljust(beat, b"\0") * pixels_per_vector
                            for ky, kx, _, _ in steps)
            taps_at = weights(taps)
            seed = weights(bias[2 * col:2 * (col + valid)].ljust(beat, b"\0") * pixels_per_vector)
            for row in range(tile.row_start // out_width, tile.row_stop // out_width):
                for x in range(0, out_width, band):
                    rows = min(band, out_width - x)
                    output_at = result + stores % result_slots * band * beat
                    for start in range(0, len(steps), group):
                        end = min(start + group, len(steps))
                        bank = computes % slots * slot_size
                        program.wait(LD, VPU, max(0, computes + 1 - slots))
                        if start == 0 and row == tile.row_start // out_width and x == 0:
                            program.wait(LD, VPU, computes)
                            program.dma(LD, WEIGHTS, taps_at, filter_at, len(taps))
                            program.dma(LD, WEIGHTS, seed, bias_at, filter_bytes)
                        # Taps with the same horizontal offset modulo stride
                        # share a window. For stride two, taps 0 and 2 share
                        # one parity and tap 1 reads the other parity.
                        window_steps = steps[start:start + stride] if reuse_window else steps[start:end]
                        for index, (ky, kx, _, _) in enumerate(window_steps):
                            address = bank + index * window_pitch
                            span = rows + ((kernel - 1 - kx) // stride if reuse_window else 0)
                            y, x0 = row * stride - padding + ky, x * stride - padding + kx
                            first = max(0, (-x0 + stride - 1) // stride)
                            stop = min(span, (width - x0 + stride - 1) // stride)
                            live = 0 <= y < height and first < stop
                            if not live or first != 0 or stop != span:
                                program.dma(LD, WEIGHTS, window_zero if reuse_window else zero, address, span * beat)
                            if live:
                                load_pixels(y, x0, first, stop, address + first * beat, beat, beat, 2 * col)
                        loads += 1
                        program.post(LD)
                        program.wait(VPU, LD, loads)
                        if end == len(steps):
                            program.wait(VPU, ST, max(0, stores + 1 - result_slots))
                        for index in range(end - start):
                            vec("VLD", 4 + index, cols * pixels_per_vector, filter_at + (start + index) * filter_bytes)
                        if start == 0:
                            vec("VLD", 7, cols * pixels_per_vector, bias_at)
                        for pixel in range(0, rows, pixels_per_vector):
                            length = cols * min(pixels_per_vector, rows - pixel)
                            accumulator = partial + 2 * beat * pixel
                            if start:
                                vec("VLD", 3, length, accumulator, wide=True)
                            for index in range(end - start):
                                if reuse_window:
                                    address = bank + index % stride * window_pitch + (pixel + index // stride) * beat
                                else:
                                    address = bank + index * window_pitch + pixel * beat
                                vec("VLD", 0, length, address)
                                vec("VMUL", 2, length, ((4 + index) << 6) | (1 << 12) | (1 << 13), wide=True)
                                if not start and not index:
                                    vec("VADD", 3, length, 2 | (7 << 6) | (1 << 13), wide=True)
                                else:
                                    vec("VADD", 3, length, 3 | (2 << 6), wide=True)
                            if end == len(steps):
                                vec("VCVT", 0, length, 3 | (1 << 6))
                                if reuse_window and postprocess:
                                    vec("VMAX", 0, length, 2 << 14)
                                    if postprocess == "relu6":
                                        vec("VMIN", 0, length, (1 << 6) | (1 << 14))
                                vec("VST", 0, length, output_at + pixel * beat)
                            else:
                                vec("VST", 3, length, accumulator, wide=True)
                        computes += 1
                        program.post(VPU)
                    separate_epilogue = bool(postprocess) and not reuse_window
                    if separate_epilogue:
                        epilogue.emit(program, result, rows, cols, postprocess, first=True, last=True, coalesce=True)
                        program.post(VPU, counter=1)
                    stores += 1
                    program.wait(ST, VPU, stores if separate_epilogue else computes, counter=int(separate_epilogue))
                    dst.dma_rows(program, ST, row * out_width + x, rows, output_at, col=col * 2, size=beat)
                    program.post(ST)
        return True

    if optimized and depthwise and len(steps) >= 3 and target.vpu_regs >= 8 and depthwise_groups():
        return

    for col in range(tile.col_start, tile.col_stop, cols):
        valid = min(cols, dst.cols - col)
        seeds = weights(bias[2 * col:2 * (col + valid)].ljust(out_bytes, b"\0"))
        taps = []
        for ky, kx, channel_start, count in steps:
            data = np.zeros((count, cols if depthwise else filter_pitch // 2), "<u2")
            data[:, :valid] = filters[col:col + valid, channel_start:channel_start + count, ky, kx].T
            taps.append(weights(data.tobytes()))
        for row in range(tile.row_start // out_width, tile.row_stop // out_width):
            for x in range(0, out_width, panel_rows):
                first_output = row == tile.row_start // out_width and x == 0
                rows = min(panel_rows, out_width - x)
                for tap, (ky, kx, channel_start, count) in enumerate(steps):
                    last = tap + 1 == len(steps)
                    y = row * stride - padding + ky
                    x0 = x * stride - padding + kx
                    first = max(0, (-x0 + stride - 1) // stride)
                    stop = min(rows, (width - x0 + stride - 1) // stride)
                    live = 0 <= y < height and first < stop
                    raw = computes % slots * slot_size
                    packed, b = packed_base + raw, b_base + raw
                    program.wait(LD, compute_stream, max(0, computes + 1 - slots))
                    if tap == 0:
                        program.wait(LD, ST, stores)
                        if not stores and not depthwise:
                            program.dma(LD, WEIGHTS, identity, one, 64)
                        if first_output or not (keep_weights or resident_taps):
                            program.dma(LD, WEIGHTS, seeds, bias_at, out_bytes)
                    if depthwise:
                        if not live or first != 0 or stop != rows:
                            program.dma(LD, WEIGHTS, zero, raw, rows * beat)
                        local = raw + first * beat
                        load_size = beat
                        if not keep_weights or first_output:
                            program.dma(LD, WEIGHTS, taps[tap], b, beat)
                    else:
                        b = resident_taps.get(tap, b)
                        if not live or first != 0 or stop != rows:
                            program.dma(LD, WEIGHTS, zero, packed, count * packed_pitch)
                        local = raw + first * raw_pitch
                        load_size = align(count * 2, beat)
                        if first_output or (not keep_weights and tap not in resident_taps):
                            program.dma(LD, WEIGHTS, taps[tap], b, count * filter_pitch)
                    if live:
                        if rgb:
                            src.dma_rows(program, LD, y, 1, raw)
                        else:
                            local_pitch = beat if depthwise else raw_pitch
                            channel = 2 * (col if depthwise else channel_start)
                            load_pixels(y, x0, first, stop, local, local_pitch, load_size, channel)
                    program.post(LD)
                    loads += 1
                    program.wait(compute_stream, LD, loads)
                    if depthwise:
                        vec("VLD", 1, cols, b)
                        for pixel in range(rows):
                            accumulator = partial + 4 * cols * pixel
                            vec("VLD", 0, cols, raw + pixel * beat)
                            vec("VMUL", 2, cols, (1 << 6) | (1 << 12) | (1 << 13), wide=True)
                            if tap == 0:
                                vec("VLD", 3, cols, bias_at)
                                vec("VADD", 2, cols, 2 | (3 << 6) | (1 << 13), wide=True)
                            else:
                                vec("VLD", 3, cols, accumulator, wide=True)
                                vec("VADD", 2, cols, 3 | (2 << 6), wide=True)
                            if last:
                                vec("VCVT", 0, cols, 2 | (1 << 6))
                                vec("VST", 0, cols, result + pixel * beat)
                            else:
                                vec("VST", 2, cols, accumulator, wide=True)
                    else:
                        if live:
                            for pixel in range(first, stop):
                                source = (x0 + pixel * stride) * 8 if rgb else pixel * raw_pitch
                                leading = source % 64 // 2
                                program.mxu_shaped(raw + source // 64 * 64, one,
                                                   packed + 2 * pixel - leading * packed_pitch,
                                                   rows=count + leading, cols=1, k=1,
                                                   a_k=align((count + leading) * 2, 64),
                                                   b_k=64, c_pitch=packed_pitch)
                        program.mxu_shaped(packed, b, result if last else partial,
                                           rows=rows, cols=cols, k=count, a_k=packed_pitch, b_k=filter_pitch,
                                           c_pitch=out_bytes if last else 2 * out_bytes,
                                           initial=bias_at if tap == 0 else partial,
                                           initial_mode=1 if tap == 0 else 2, initial_pitch=2 * out_bytes,
                                           fp32=not last)
                    computes += 1
                    program.post(compute_stream)
                stores += 1
                if postprocess:
                    if not depthwise:
                        program.wait(VPU, MXU, computes)
                    epilogue.emit(program, result, rows, cols, postprocess, first=True, last=True)
                    if not depthwise:
                        program.post(VPU)
                if depthwise and postprocess:
                    program.post(VPU, counter=1)
                    program.wait(ST, VPU, stores, counter=1)
                else:
                    program.wait(ST, VPU if postprocess else compute_stream,
                                 stores if postprocess else computes)
                dst.dma_rows(program, ST, row * out_width + x, rows, result, col=col * 2, size=out_bytes)
                program.post(ST)


def _fused_window(program, weights, src, dst, tile, hw, kernel, stride, padding, cols, weight, bias,
                  postprocess, *, rgb):
    """Pack a complete spatial window to keep its accumulation on the MXU."""
    target = program.target
    height, width = hw
    out_width = (width + 2 * padding - kernel) // stride + 1
    channels = 3 if rgb else src.cols
    pixel_bytes = 8 if rgb else src.pitch(target)
    pixel_group = 64 // gcd(64, pixel_bytes)
    depth = channels * kernel * kernel
    row_bytes = 2 * cols

    def layout(rows):
        pixels = width if rgb else min(width, (rows - 1) * stride + kernel + pixel_group - 1)
        raw_pitch = align(pixel_bytes * pixels, 64)
        packed = 2 * raw_pitch + (31 * 64 if pixel_group > 1 else 0)
        filters_at = packed + depth * 64
        filters_at += (packed + 64 - filters_at) % 256
        seed = filters_at + depth * 64
        zero_pitch = max(64, channels * 2)
        output = seed + 128 + zero_pitch
        return raw_pitch, packed, filters_at, seed, zero_pitch, output

    band = next((rows for rows in (32, 16, 8, 4, 1)
                 if layout(rows)[-1] + 2 * rows * row_bytes <= target.spad_bytes), 0)
    if not band or depth > 0xffff:
        return False
    raw_pitch, packed, filters_at, seed, zero_pitch, output = layout(band)
    one, zero = seed + 64, seed + 128
    identity = weights(b"\x00\x3c" + bytes(62))
    blank = weights(bytes(zero_pitch))
    filters = np.frombuffer(weight, "<u2").reshape(dst.cols, channels, kernel, kernel)
    loads = computes = stores = 0
    for col in range(tile.col_start, tile.col_stop, cols):
        valid = min(cols, dst.cols - col)
        data = np.zeros((depth, 32), "<u2")
        data[:, :valid] = filters[col:col + valid].transpose(2, 3, 1, 0).reshape(depth, valid)
        panel = weights(data.tobytes())
        bias_panel = weights(bias[2 * col:2 * (col + valid)].ljust(row_bytes, b"\0"))
        for y in range(tile.row_start // out_width, tile.row_stop // out_width):
            for x in range(0, out_width, band):
                rows = min(band, out_width - x)
                left = 0 if rgb else max(0, x * stride - padding)
                left -= left % pixel_group
                right = min(width, (x + rows - 1) * stride - padding + kernel)
                for ky in reversed(range(kernel)):
                    raw = loads % 2 * raw_pitch
                    first_panel = y == tile.row_start // out_width and x == 0 and ky == kernel - 1
                    # The MXU publishes one event for each packed source row,
                    # plus one per product. Two raw rows cover the DMA lead.
                    program.wait(LD, MXU, max(0, computes - 1))
                    if first_panel:
                        program.wait(LD, MXU, computes)
                        program.dma(LD, WEIGHTS, panel, filters_at, depth * 64, stage=True)
                        program.dma(LD, WEIGHTS, bias_panel, seed, row_bytes)
                    if not loads:
                        program.dma(LD, WEIGHTS, identity, one, 64)
                        program.dma(LD, WEIGHTS, blank, zero, zero_pitch)
                    iy = y * stride - padding + ky
                    if 0 <= iy < height:
                        if rgb:
                            src.dma_rows(program, LD, iy, 1, raw)
                        elif right > left:
                            src.dma_rows(program, LD, iy * width + left, right - left, raw)
                    program.post(LD)
                    loads += 1
                    program.wait(MXU, LD, loads)
                    # An aligned source read may start before the desired
                    # pixel. Fill the window in reverse tap order so a
                    # subsequent tap replaces those leading writes.
                    for kx in reversed(range(kernel)):
                        tap = packed + channels * (ky * kernel + kx) * 64
                        for pixel in range(rows):
                            ix = (x + pixel) * stride - padding + kx
                            if 0 <= iy < height and 0 <= ix < width:
                                offset = (ix - left) * pixel_bytes
                                source = raw + offset // 64 * 64
                                leading = offset % 64 // 2
                            else:
                                source, leading = zero, 0
                            program.mxu_shaped(source, one, tap + 2 * pixel - leading * 64,
                                               rows=channels + leading, cols=1, k=1,
                                               a_k=64 if pixel_group > 1 else pixel_bytes, b_k=64, c_pitch=64)
                    program.post(MXU)
                    computes += 1
                result = output + stores % 2 * band * row_bytes
                program.wait(MXU, ST, max(0, stores - 1))
                program.mxu_shaped(packed, filters_at, result, rows=rows, cols=cols, k=depth,
                                   a_k=64, b_k=64, c_pitch=row_bytes, initial=seed, initial_mode=1)
                program.post(MXU)
                computes += 1
                stores += 1
                if postprocess:
                    program.wait(VPU, MXU, computes)
                    epilogue.emit(program, result, rows, cols, postprocess, first=True, last=True, coalesce=True)
                    program.post(VPU)
                program.wait(ST, VPU if postprocess else MXU, stores if postprocess else computes)
                dst.dma_rows(program, ST, y * out_width + x, rows, result, col=2 * col, size=row_bytes)
                program.post(ST)
    return True
