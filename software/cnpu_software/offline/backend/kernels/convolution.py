"""3x3 convolution and diagonal-MXU depthwise convolution."""
from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align
from ..tiling import Tile
from . import epilogue


def pack_panel(input_channels, weight, bias, col, valid, depthwise, channels, n):
    if depthwise:
        data = bytearray(9 * channels * n * 2)
        for j in range(valid):
            for tap in range(9):
                source = ((col + j) * 9 + tap) * 2
                dest = ((tap * channels + j) * n + j % n) * 2
                data[dest:dest + 2] = weight[source:source + 2]
    else:
        data = bytearray(9 * channels * channels * 2)
        for j in range(valid):
            for ky in range(3):
                for kx in range(3):
                    for ic in range(input_channels):
                        source = (((col + j) * input_channels + ic) * 9 + ky * 3 + kx) * 2
                        dest = (((ky * channels + j) * 3 + kx) * channels + ic) * 2
                        data[dest:dest + 2] = weight[source:source + 2]
    return data, bias[col * 2:(col + valid) * 2] + bytes((channels - valid) * 2)


def emit(program, weights, src, dst, *, hw, stride, depthwise, weight, bias, postprocess, tile=None):
    target = program.target
    m, n, _ = target.mxu_shape
    beat = target.dma_beat
    channels = beat // 2
    height, width = hw
    out_w = (width + stride - 1) // stride
    tile = tile or Tile(0, dst.rows, 0, dst.pitch(target) // 2)
    if tile.row_start % out_w or tile.row_stop % out_w:
        raise ValueError("spatial partition must contain complete output rows")
    first_y, last_y = tile.row_start // out_w, tile.row_stop // out_w
    # One full-width output row keeps the sliding halo contiguous. The extra
    # stride rows let DMA refill the next window while MXU consumes this one.
    positions = align(out_w, m)
    halo_width = (positions - 1) * stride + 3
    halo_pitch = halo_width * beat
    ring_rows = 3 + stride
    zero_row = ring_rows * halo_pitch
    b_stride = n * 2 if depthwise else 3 * beat
    b_size = 9 * channels * (n * 2 if depthwise else channels * 2)
    b = align(zero_row + halo_pitch, max(target.mxu_beats))
    bias_at = b + b_size
    c = align(bias_at + beat, max(target.mxu_beats))
    required = c + 2 * positions * beat
    if required > target.spad_bytes:
        raise ValueError(f"full-row convolution needs at least {required} private Scratchpad bytes")

    # DMA touches only the middle width pixels. The border remains zero for
    # the lifetime of each physical row, even when the ring wraps.
    padding = [(zero_row, halo_width * channels)]
    for slot in range(ring_rows):
        address = slot * halo_pitch
        padding.extend(((address, channels),
                        (address + (width + 1) * beat, (halo_width - width - 1) * channels)))
    epilogue.zero_fill(program, padding)
    program.post(VPU, counter=1)
    program.wait(MXU, VPU, 1, counter=1)
    program.mxu_strides(stride * beat, b_stride)
    sequence = 0
    for col in range(tile.col_start, tile.col_stop, channels):
        packed, bias_values = pack_panel(src.cols, weight, bias, col, min(channels, dst.cols - col),
                                         depthwise, channels, n)
        panel_at = weights(packed + bias_values)
        loaded_until = max(0, first_y * stride - 1)
        for y in range(first_y, last_y):
            y0 = y * stride - 1
            out_slot = c + sequence % 2 * positions * beat
            program.wait(LD, MXU, max(0, sequence - 1))
            if y == first_y:
                program.wait(LD, MXU, sequence)
                program.dma(LD, WEIGHTS, panel_at, b, b_size + beat, stage=True)
            for iy in range(loaded_until, min(height, y0 + 3)):
                pitch = src.pitch(target)
                source = src.offset + iy * width * pitch + (col * 2 if depthwise else 0)
                local = (iy % ring_rows) * halo_pitch + beat
                if pitch == beat:
                    program.dma(LD, src.region, source, local, width * beat)
                else:
                    program.dma(LD, src.region, source, local, beat, rows=width,
                                local_pitch=beat, bus_pitch=pitch)
            loaded_until = min(height, y0 + 3)
            halo = [(iy % ring_rows) * halo_pitch if 0 <= iy < height else zero_row
                    for iy in range(y0, y0 + 3)]
            program.post(LD)
            sequence += 1
            program.wait(MXU, LD, sequence)
            program.wait(MXU, ST, max(0, sequence - 2))
            for row in range(0, out_w, m):
                for lane in range(0, channels, n):
                    program.emit(MXU, 0x30, (bias_at + lane * 2) | 1 << 20)
                    for ky in range(3):
                        a = halo[ky] + row * stride * beat
                        if depthwise:
                            for kx in range(3):
                                tap_a = a + kx * beat + lane * 2
                                tap_b = b + ((ky * 3 + kx) * channels + lane) * b_stride
                                program.emit(MXU, 0x40, tap_a | tap_b << 20 | n << 40)
                        else:
                            tap_b = b + (ky * channels + lane) * b_stride
                            program.emit(MXU, 0x40, a | tap_b << 20 | (3 * channels) << 40)
                    program.emit(MXU, 0x50, (out_slot + row * beat + lane * 2) | 1 << 20 | beat << 22)
            program.post(MXU)
            if postprocess:
                program.wait(VPU, MXU, sequence)
                epilogue.emit(program, out_slot, out_w, channels, postprocess, first=True, last=True)
                program.post(VPU)
            program.wait(ST, VPU if postprocess else MXU, sequence)
            destination = dst.offset + (y * out_w) * dst.pitch(target) + col * 2
            program.dma(ST, dst.region, destination, out_slot, beat, rows=out_w,
                        local_pitch=beat, bus_pitch=dst.pitch(target))
            program.post(ST)
