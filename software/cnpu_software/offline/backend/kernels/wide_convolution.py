"""Lower regular convolutions over aligned halo rows using the strided MXU."""
import math

from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align
from . import epilogue, matmul


def emit(program, weights, src, dst, *, hw, kernel, stride, padding, weight, bias, relu, tile, rgb=False):
    target = program.target
    if target.shaped:
        from . import shaped_convolution
        shaped_convolution.emit(program, weights, src, dst, hw=hw, kernel=kernel, stride=stride,
                                padding=padding, weight=weight, bias=bias, postprocess="relu" if relu else None,
                                tile=tile, rgb=rgb)
        return
    height, width = hw
    out_width = (width + 2 * padding - kernel) // stride + 1
    loaded_width = min(width, (out_width - 1) * stride + kernel - padding)
    beat = target.dma_beat
    pitch = 8 if rgb else src.pitch(target)
    bus_row = src.pitch(target) if rgb else width * pitch
    channels = 3 if rgb else src.cols
    input_at = align(padding * pitch, beat)
    window = input_at - padding * pitch
    alignment = max(target.mxu_beats)
    lanes = target.mxu_shape[1]
    cols = beat // 2
    k = kernel * (pitch // 2)
    b_size = k * cols * 2
    halo_bytes = align(input_at + (width + padding) * pitch, alignment)
    zero_row = 2 * halo_bytes
    b = zero_row + (halo_bytes if padding else 0)
    output_row = out_width * beat
    # Keep all kernel rows resident when possible. Otherwise load each weight
    # row once for a block of spatial rows, retaining FP32 partials locally.
    resident = align(b + kernel * b_size + beat, alignment) + 3 * output_row <= target.spad_bytes
    bias_at = b + (kernel if resident else 1) * b_size
    accumulator = align(bias_at + beat, alignment)
    rows_per_block = (target.spad_bytes - accumulator) // (3 * output_row)
    if rows_per_block < 1:
        raise ValueError("convolution halo, weight panel and output row exceed private Scratchpad")
    result = accumulator + 2 * rows_per_block * output_row
    dst_pitch = dst.pitch(target)

    if padding:
        right = input_at + width * pitch
        epilogue.zero_fill(program, [(zero_row, halo_bytes // 2),
                                     (0, input_at // 2), (right, (halo_bytes - right) // 2),
                                     (halo_bytes, input_at // 2),
                                     (halo_bytes + right, (halo_bytes - right) // 2)])
        program.post(VPU, counter=1)
        program.wait(MXU, VPU, 1, counter=1)

    # Convert folded OIHW to per-kernel-row weights in pixel-major order.
    import numpy as np
    taps = np.frombuffer(weight, dtype="<f2").reshape(dst.cols, channels, kernel, kernel)
    padded = np.zeros((kernel, dst.cols, kernel, pitch // 2), dtype="<f2")
    padded[:, :, :, :channels] = taps.transpose(2, 0, 3, 1)
    weights_by_row = [row.tobytes() for row in padded]

    first_y, last_y = tile.row_start // out_width, tile.row_stop // out_width
    step = finished = 0
    for col in range(tile.col_start, tile.col_stop, cols):
        valid = min(cols, dst.cols - col)
        panels = [matmul.pack_panel(row_weights, bias, k, k, col, cols, valid, lanes)[0]
                  for row_weights in weights_by_row]
        bias_data = bias[2 * col:2 * (col + valid)].ljust(beat, b"\0")
        program.wait(LD, MXU, step)
        if resident:
            packed = b"".join(panels) + bias_data
            program.dma(LD, WEIGHTS, weights(packed), b, len(packed))
        else:
            offsets = [weights(panel) for panel in panels]
            program.dma(LD, WEIGHTS, weights(bias_data), bias_at, beat)
        for start in range(first_y, last_y, rows_per_block):
            stop = min(start + rows_per_block, last_y)
            for ky in range(kernel):
                if not resident:
                    program.wait(LD, MXU, step)
                    program.dma(LD, WEIGHTS, offsets[ky], b, b_size)
                panel_at = b + ky * b_size if resident else b
                last = ky + 1 == kernel
                for y in range(start, stop):
                    iy = y * stride - padding + ky
                    a = step % 2 * halo_bytes
                    program.wait(LD, MXU, max(0, step - 1))
                    halo = zero_row
                    if 0 <= iy < height:
                        halo = a
                        program.dma(LD, src.region, src.offset + iy * bus_row,
                                    a + input_at, loaded_width * pitch)
                    program.post(LD)
                    step += 1
                    program.wait(MXU, LD, step)
                    if last and y == start:
                        program.wait(MXU, ST, finished)
                    partial = accumulator + 2 * (y - start) * output_row
                    output = result + (y - start) * output_row
                    program.mxu_run(halo + window, panel_at, output if last else partial, rows=out_width, cols=cols,
                                    k=k, a_pitch=stride * pitch, b_n=2, b_k=16,
                                    c_pitch=beat if last else 2 * beat, group_pitch=k * 16,
                                    initial=bias_at if ky == 0 else partial, initial_mode=1 if ky == 0 else 2,
                                    initial_pitch=2 * beat, fp32=not last)
                    program.post(MXU)
            pixels = (stop - start) * out_width
            finished += 1
            if relu:
                program.wait(VPU, MXU, step)
                epilogue.emit(program, result, pixels, cols, "relu", first=True, last=True, coalesce=True)
                program.post(VPU)
            program.wait(ST, VPU if relu else MXU, finished if relu else step)
            program.dma(ST, dst.region, dst.offset + start * out_width * dst_pitch + col * 2,
                        result, beat, rows=pixels, local_pitch=beat, bus_pitch=dst_pitch)
            program.post(ST)


def downsample(program, weights, src, dst, *, hw, stride, weight, bias, tile):
    """Gather sampled pixels into private SPM and reuse them across output panels."""
    if program.target.shaped:
        from . import shaped_convolution
        shaped_convolution.emit(program, weights, src, dst, hw=hw, kernel=1, stride=stride,
                                padding=0, weight=weight, bias=bias, postprocess=None, tile=tile)
        return
    target = program.target
    _, width = hw
    out_width = (width - 1) // stride + 1
    pitch, dst_pitch = src.pitch(target), dst.pitch(target)
    grain = target.dma_beat // 2
    alignment = max(target.mxu_beats)
    first, last = tile.row_start // out_width, tile.row_stop // out_width
    col_count = tile.col_stop - tile.col_start
    candidates = []
    for panel in range(grain, min(64, col_count) + 1, grain):
        for rows in range(1, last - first + 1):
            pixels = rows * out_width
            b = align(pixels * pitch, alignment)
            c = align(b + panel * (2 * src.cols + 2), alignment)
            if c + pixels * panel * 2 > target.spad_bytes:
                break
            blocks = math.ceil((last - first) / rows)
            candidates.append((blocks, math.ceil(col_count / panel), -rows, panel, b, c))
    if not candidates:
        raise ValueError("downsample input tile and weight panel exceed private Scratchpad")
    _, _, rows, panel, b, c = min(candidates)
    rows = -rows
    bias_at = b + panel * 2 * src.cols
    lanes = target.mxu_shape[1]
    panels = {}
    for col in range(tile.col_start, tile.col_stop, panel):
        cols = min(panel, tile.col_stop - col)
        data, biases = matmul.pack_panel(weight, bias, src.cols, src.cols, col, cols,
                                         min(cols, dst.cols - col), lanes)
        panels[col] = weights(data), weights(biases)
    ticket = 0
    for y in range(first, last, rows):
        count = min(rows, last - y)
        pixels = count * out_width
        program.wait(LD, ST, ticket)
        for row in range(count):
            program.dma(LD, src.region, src.offset + (y + row) * stride * width * pitch,
                        row * out_width * pitch, pitch, rows=out_width,
                        local_pitch=pitch, bus_pitch=stride * pitch)
        for col in range(tile.col_start, tile.col_stop, panel):
            cols = min(panel, tile.col_stop - col)
            packed, biases = panels[col]
            program.wait(LD, ST, ticket)
            program.dma(LD, WEIGHTS, packed, b, cols * src.cols * 2)
            program.dma(LD, WEIGHTS, biases, bias_at, cols * 2)
            program.post(LD)
            ticket += 1
            program.wait(MXU, LD, ticket)
            program.mxu_run(0, b, c, rows=pixels, cols=cols, k=src.cols,
                            a_pitch=pitch, b_n=2, b_k=2 * lanes, c_pitch=2 * cols,
                            group_pitch=src.cols * 2 * lanes, initial=bias_at, initial_mode=1)
            program.post(MXU)
            program.wait(ST, MXU, ticket)
            program.dma(ST, dst.region, dst.offset + y * out_width * dst_pitch + col * 2, c,
                        cols * 2, rows=pixels, local_pitch=cols * 2, bus_pitch=dst_pitch)
            program.post(ST)
