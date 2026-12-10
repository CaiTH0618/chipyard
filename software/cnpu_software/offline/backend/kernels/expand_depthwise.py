"""Fuse a narrow-input expansion with depthwise convolution over halo bands."""
from ..contract import VALUES

from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align
from . import convolution, epilogue, matmul


def emit(program, weights, src, dst, *, hw, stride, expand, depthwise, tile):
    target = program.target
    height, width = hw
    m, n, k_block = target.mxu_shape
    beat = target.dma_beat
    channels = beat // 2
    out_w = (width + stride - 1) // stride
    src_pitch = src.pitch(target)
    a_pitch = align(width, m) * src_pitch
    x_width = max(2 + align(width, m), (align(out_w, m) - 1) * stride + 3)
    x_pitch = align(x_width, m) * beat
    out_pitch = align(out_w, m) * beat
    k_padded = align(src.cols, k_block)
    expand_bytes = channels * k_padded * 2
    depthwise_bytes = channels // n * align(9 * n * 2, 64)
    for h_band in range(8, 0, -1):
        halo_rows = (h_band - 1) * stride + 3
        a_slot = halo_rows * a_pitch
        x_base = 2 * a_slot
        zero_row = x_base + halo_rows * x_pitch
        out_base = zero_row + x_pitch
        output_slot = h_band * out_pitch
        b = align(out_base + 2 * output_slot, target.mxu_beats[1])
        depthwise_at = align(b + expand_bytes + beat, target.mxu_beats[1])
        required = depthwise_at + depthwise_bytes + beat
        if required <= target.spad_bytes:
            break
    else:
        raise ValueError(f"expanded halo needs at least {required} private Scratchpad bytes")
    if tile.row_start % out_w or tile.row_stop % out_w:
        raise ValueError("fused spatial tile must contain whole output rows")
    y_start, y_stop = tile.row_start // out_w, tile.row_stop // out_w

    padding = [(zero_row, x_pitch // 2)]
    for slot in range(halo_rows):
        address = x_base + slot * x_pitch
        padding.extend(((address, channels),
                        (address + (width + 1) * beat, (x_pitch // beat - width - 1) * channels)))
    if width % m:
        for slot in range(2 * halo_rows):
            padding.append((slot * a_pitch + width * src_pitch, (a_pitch - width * src_pitch) // 2))
    epilogue.zero_fill(program, padding)
    program.post(VPU, counter=2)
    program.wait(MXU, VPU, 1, counter=2)
    sequence = 0

    for col in range(tile.col_start, tile.col_stop, channels):
        valid = min(channels, dst.cols - col)
        ew, eb = matmul.pack_panel(*expand, src.cols, k_padded, col, channels, valid, n)
        dw, db = convolution.pack_spatial_panel(dst.cols, *depthwise, col, valid, True, channels, n)
        packed = weights(ew + eb + bytes(depthwise_at - b - expand_bytes - beat) + dw + db)
        expanded_until = max(0, y_start * stride - 1)
        for y in range(y_start, y_stop, h_band):
            rows = min(h_band, y_stop - y)
            y0 = y * stride - 1
            top, bottom = expanded_until, min(height, y0 + (rows - 1) * stride + 3)
            a = sequence % 2 * a_slot
            output = out_base + sequence % 2 * output_slot
            program.wait(LD, MXU, max(0, sequence - 1), counter=1)
            if y == y_start:
                program.wait(LD, MXU, sequence, counter=1)
                program.dma(LD, WEIGHTS, packed, b, depthwise_at - b + depthwise_bytes + beat, stage=True)
            program.dma(LD, src.region, src.offset + top * width * src_pitch, a,
                        width * src_pitch, rows=bottom - top, local_pitch=a_pitch, bus_pitch=width * src_pitch, resident=True)
            expanded_until = bottom
            program.post(LD)
            sequence += 1
            program.wait(MXU, LD, sequence)
            for iy in range(top, bottom):
                program.mxu_run(a + (iy - top) * a_pitch, b,
                                x_base + (iy % halo_rows) * x_pitch + beat,
                                rows=width, cols=channels, k=src.cols,
                                a_pitch=src_pitch, b_n=2, b_k=n * 2, c_pitch=beat,
                                group_pitch=n * k_padded * 2, initial=b + expand_bytes,
                                initial_mode=1)
            program.post(MXU)
            program.wait(VPU, MXU, sequence)
            for iy in range(top, bottom):
                row = x_base + (iy % halo_rows) * x_pitch
                # Merge contiguous pixels within a row without touching its halo padding.
                epilogue.emit(program, row + beat, width, channels, "relu6",
                              first=True, last=True, coalesce=True)
                if width % m:
                    program.vector(VALUES["VFILL"], 0, channels, 0)
                    for pixel in range(width, align(width, m)):
                        program.vector(VALUES["VST"], 0, channels, row + (pixel + 1) * beat)
            program.post(VPU)
            program.wait(MXU, VPU, sequence)
            program.wait(MXU, ST, max(0, sequence - 2))
            for oy in range(rows):
                ys = range(y0 + oy * stride, y0 + oy * stride + 3)
                halo = [x_base + (iy % halo_rows) * x_pitch if 0 <= iy < height else zero_row
                        for iy in ys]
                convolution.spatial_run(program, halo, depthwise_at, output + oy * out_pitch,
                                        pixels=out_w, channels=channels, input_channels=channels,
                                        stride=stride, depthwise=True, bias=depthwise_at + depthwise_bytes)
            program.post(MXU, counter=1)
            program.wait(VPU, MXU, sequence, counter=1)
            for oy in range(rows):
                epilogue.emit(program, output + oy * out_pitch, out_w, channels,
                              "relu6", first=True, last=True, coalesce=True)
            program.post(VPU, counter=1)
            program.wait(ST, VPU, sequence, counter=1)
            for oy in range(rows):
                destination = dst.offset + (y + oy) * out_w * dst.pitch(target) + 2 * col
                program.dma(ST, dst.region, destination, output + oy * out_pitch, beat,
                            rows=out_w, local_pitch=beat, bus_pitch=dst.pitch(target))
            program.post(ST)
