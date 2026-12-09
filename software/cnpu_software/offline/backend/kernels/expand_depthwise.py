"""Fuse a narrow-input expansion with depthwise convolution over halo bands."""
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
    depthwise_bytes = 9 * channels * n * 2
    for h_band in range(8, 0, -1):
        halo_rows = (h_band - 1) * stride + 3
        a_slot = halo_rows * a_pitch
        x_base = 2 * a_slot
        zero_row = x_base + halo_rows * x_pitch
        out_base = zero_row + x_pitch
        output_slot = h_band * out_pitch
        b = align(out_base + 2 * output_slot, target.mxu_beats[1])
        depthwise_at = b + expand_bytes + beat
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
        dw, db = convolution.pack_panel(dst.cols, *depthwise, col, valid, True, channels, n)
        packed = weights(ew + eb + dw + db)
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
                program.dma(LD, WEIGHTS, packed, b, expand_bytes + depthwise_bytes + 2 * beat, stage=True)
            program.dma(LD, src.region, src.offset + top * width * src_pitch, a,
                        width * src_pitch, rows=bottom - top, local_pitch=a_pitch, bus_pitch=width * src_pitch, resident=True)
            expanded_until = bottom
            program.post(LD)
            sequence += 1
            program.wait(MXU, LD, sequence)
            program.mxu_strides(src_pitch, 2, b_k=n * 2)
            for iy in range(top, bottom):
                for pixel in range(0, width, m):
                    for lane in range(0, channels, n):
                        aa = a + (iy - top) * a_pitch + pixel * src_pitch
                        bb = b + lane * k_padded * 2
                        cc = x_base + (iy % halo_rows) * x_pitch + (pixel + 1) * beat + lane * 2
                        program.emit(MXU, 0x30, (b + expand_bytes + lane * 2) | 1 << 20)
                        program.emit(MXU, 0x40, aa | bb << 20 | src.cols << 40)
                        program.emit(MXU, 0x50, cc | 1 << 20 | beat << 22)
            program.post(MXU)
            program.wait(VPU, MXU, sequence)
            for iy in range(top, bottom):
                row = x_base + (iy % halo_rows) * x_pitch
                epilogue.emit(program, row + beat, width, channels, "relu6", first=True, last=True)
                if width % m:
                    program.vector(0x62, 0, channels, 0)
                    for pixel in range(width, align(width, m)):
                        program.vector(0x61, 0, channels, row + (pixel + 1) * beat)
            program.post(VPU)
            program.wait(MXU, VPU, sequence)
            program.wait(MXU, ST, max(0, sequence - 2))
            program.mxu_strides(stride * beat, n * 2)
            for oy in range(rows):
                for ox in range(0, out_w, m):
                    for lane in range(0, channels, n):
                        program.emit(MXU, 0x30, (depthwise_at + depthwise_bytes + lane * 2) | 1 << 20)
                        for ky in range(3):
                            for kx in range(3):
                                iy = y0 + oy * stride + ky
                                halo = x_base + (iy % halo_rows) * x_pitch if 0 <= iy < height else zero_row
                                aa = halo + (ox * stride + kx) * beat + lane * 2
                                bb = depthwise_at + ((ky * 3 + kx) * channels + lane) * n * 2
                                program.emit(MXU, 0x40, aa | bb << 20 | n << 40)
                        cc = output + oy * out_pitch + ox * beat + lane * 2
                        program.emit(MXU, 0x50, cc | 1 << 20 | beat << 22)
            program.post(MXU, counter=1)
            program.wait(VPU, MXU, sequence, counter=1)
            for oy in range(rows):
                epilogue.emit(program, output + oy * out_pitch, out_w, channels,
                              "relu6", first=True, last=True)
            program.post(VPU, counter=1)
            program.wait(ST, VPU, sequence, counter=1)
            for oy in range(rows):
                destination = dst.offset + (y + oy) * out_w * dst.pitch(target) + 2 * col
                program.dma(ST, dst.region, destination, output + oy * out_pitch, beat,
                            rows=out_w, local_pitch=beat, bus_pitch=dst.pitch(target))
            program.post(ST)
