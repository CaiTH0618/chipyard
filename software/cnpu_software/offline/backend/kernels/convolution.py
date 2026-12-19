"""Compile spatial and depthwise 3x3 convolution over a rolling local halo."""
from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align
from ..tiling import Tile
from . import epilogue


def pack_spatial_panel(input_channels, weight, bias, col, valid, depthwise, channels, n):
    k = 1 if depthwise else align(input_channels, 4)
    group_pitch = align(9 * k * n * 2, 64)
    data = bytearray(channels // n * group_pitch)
    for j in range(valid):
        for tap in range(9):
            for ic in range(1 if depthwise else input_channels):
                source = (((col + j) * (1 if depthwise else input_channels) + ic) * 9 + tap) * 2
                destination = j // n * group_pitch + ((tap * k + ic) * n + j % n) * 2
                data[destination:destination + 2] = weight[source:source + 2]
    return data, bias[col * 2:(col + valid) * 2] + bytes((channels - valid) * 2)


def spatial_run(program, halo, b, c, *, pixels, channels, input_channels, stride, depthwise, bias):
    beat = program.target.dma_beat
    k = 1 if depthwise else align(input_channels, 4)
    program.mxu_run(halo[0], b, c, rows=pixels, cols=channels, k=k, a_pitch=stride * beat,
                    b_n=2, b_k=16, c_pitch=beat, group_pitch=align(9 * k * 16, 64),
                    initial=bias, initial_mode=1, geometry=2 if depthwise else 1,
                    halo=halo[1:], pixel_pitch=beat)


def emit(program, weights, src, dst, *, hw, stride, depthwise, weight, bias, postprocess, tile=None):
    target = program.target
    if target.shaped:
        from . import shaped_convolution
        shaped_convolution.emit(program, weights, src, dst, hw=hw, kernel=3, stride=stride,
                                padding=1, weight=weight, bias=bias, postprocess=postprocess,
                                tile=tile, depthwise=depthwise)
        return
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
    b_size = channels // n * align(9 * (1 if depthwise else align(src.cols, 4)) * n * 2, 64)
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
    sequence = 0
    for col in range(tile.col_start, tile.col_stop, channels):
        packed, bias_values = pack_spatial_panel(src.cols, weight, bias, col, min(channels, dst.cols - col),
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
            spatial_run(program, halo, b, out_slot, pixels=out_w, channels=channels,
                        input_channels=src.cols, stride=stride, depthwise=depthwise, bias=bias_at)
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
