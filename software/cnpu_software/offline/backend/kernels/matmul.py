"""Shared strided MXU lowering for affine layers and dynamic transforms."""
from dataclasses import dataclass

from ..program import LD, MXU, ST, VPU, WEIGHTS
from ..target import align
from ..tiling import Tile
from . import epilogue

ROW_TILE = 32


@dataclass(frozen=True)
class Tensor:
    rows: int
    cols: int
    region: int
    offset: int = 0

    def pitch(self, target):
        return align(self.cols * 2, target.dma_beat)

    def size(self, target):
        return self.rows * self.pitch(target)


def pack_panel(weight, bias, k, k_padded, col, cols, valid, lanes):
    """Pack an aligned B panel as [output group][K][lane]."""
    data = bytearray(cols * k_padded * 2)
    source_view = memoryview(weight)
    for j in range(valid):
        group, lane = divmod(j, lanes)
        source = (col + j) * k * 2
        dest = (group * k_padded * lanes + lane) * 2
        step = lanes * 2
        data[dest:dest + k * step:step] = source_view[source:source + k * 2:2].tobytes()
        data[dest + 1:dest + 1 + k * step:step] = source_view[source + 1:source + k * 2:2].tobytes()
    return data, bias[2 * col:2 * (col + valid)] + bytes((cols - valid) * 2)


def emit(program, weights, src, dst, *, postprocess=None, weight=None, bias=None,
         transform=None, residual=None, tile=None):
    target = program.target
    m, n, k_block = target.mxu_shape
    beat = target.dma_beat
    local_alignment = max(*target.mxu_beats, beat)
    k = src.cols
    tile = tile or Tile(0, dst.rows, 0, dst.pitch(target) // 2)
    wide_partial = postprocess == "relu_avg_partial"
    reduce = postprocess in ("relu_max", "relu_avg", "relu_avg_partial")
    row_start, row_stop = (0, src.rows) if reduce and tile.row_stop == 1 else (tile.row_start, tile.row_stop)
    panel = min(target.vpu_reg_bytes // 2, 64)
    panel -= panel % (beat // 2)
    a_pitch = src.pitch(target)
    k_padded = align(k, k_block)
    b_pitch = k_padded * 2 if transform is None else k * 2
    candidates = []
    for rows in (ROW_TILE, 16, 8, m):
        for cols in range(panel, 0, -(beat // 2)):
            a_size = rows * a_pitch
            a_slot = align(a_size, local_alignment)
            b = 2 * a_slot
            b_size = align(cols * b_pitch, local_alignment)
            bias_at = b + b_size
            c = align(bias_at + cols * 2, local_alignment)
            c_size = rows * cols * 2
            residual_at = c + 2 * c_size
            end = residual_at + (2 * c_size if residual is not None else 0)
            candidates.append((rows * cols, cols, rows, end, a_size, a_slot, b, b_size, bias_at, c, c_size, residual_at))
    fitting = [candidate for candidate in candidates if candidate[3] <= target.spad_bytes]
    if not fitting:
        raise ValueError(f"matmul needs at least {min(candidate[3] for candidate in candidates)} private Scratchpad bytes")
    _, panel, row_tile, _, a_size, a_slot, b, b_size, bias_at, c, c_size, residual_at = max(fitting)
    zero = weights(bytes(max(a_size, b_size, panel * 2)))

    b_n, b_k = (2, n * 2) if transform is None else (b_pitch, 2)
    program.mxu_strides(a_pitch, b_n, b_k=b_k)

    sequence = 0
    for col in range(tile.col_start, tile.col_stop, panel):
        cols = min(panel, tile.col_stop - col)
        valid = min(cols, dst.cols - col)
        if transform is None:
            b_data, bias_data = pack_panel(weight, bias, k, k_padded, col, cols, valid, n)
            weights_at = weights(b_data)
            bias_at_hbm = weights(bias_data)
        for row in range(row_start, row_stop, row_tile):
            rows = min(row_tile, row_stop - row)
            slot = sequence % 2
            a = slot * a_slot
            output = c + slot * c_size
            skip = residual_at + slot * c_size
            program.wait(LD, MXU, max(0, sequence - 1))
            if residual is not None:
                program.wait(LD, ST, max(0, sequence - 1))
            if row == row_start:
                program.wait(LD, MXU, sequence)
                if transform is None:
                    program.dma(LD, WEIGHTS, weights_at, b, cols * b_pitch, stage=True)
                    program.dma(LD, WEIGHTS, bias_at_hbm, bias_at, cols * 2)
                else:
                    program.dma(LD, WEIGHTS, zero, b, b_size)
                    program.dma(LD, transform.region, transform.offset + col * b_pitch, b,
                                align(valid * b_pitch, beat), stage=True)
                    program.dma(LD, WEIGHTS, zero, bias_at, cols * 2)
            if rows % m:
                program.dma(LD, WEIGHTS, zero, a, align(rows, m) * a_pitch)
            program.dma(LD, src.region, src.offset + row * a_pitch, a, rows * a_pitch, resident=True)
            if residual is not None:
                pitch = residual.pitch(target)
                program.dma(LD, residual.region, residual.offset + row * pitch + col * 2,
                            skip, cols * 2, rows=rows, local_pitch=cols * 2, bus_pitch=pitch)
            program.post(LD)
            sequence += 1
            program.wait(MXU, LD, sequence)
            program.wait(MXU, ST, max(0, sequence - 2))
            for i in range(0, rows, m):
                for j in range(0, cols, n):
                    program.emit(MXU, 0x30, (bias_at + 2 * j) | 1 << 20)
                    program.emit(MXU, 0x40, (a + i * a_pitch) | (b + j * b_pitch) << 20 | k << 40)
                    program.emit(MXU, 0x50, (output + 2 * (i * cols + j)) | 1 << 20 | (cols * 2) << 22)
            program.post(MXU)
            last = row + rows == row_stop
            if postprocess:
                program.wait(VPU, MXU, sequence)
                epilogue.emit(program, output, rows, cols, postprocess, first=row == row_start, last=last,
                              residual=skip if residual is not None else None, count=src.rows)
                program.post(VPU)
            program.wait(ST, VPU if postprocess else MXU, sequence)
            if not reduce:
                program.dma(ST, dst.region, dst.offset + row * dst.pitch(target) + col * 2,
                            output, cols * 2, rows=rows, local_pitch=cols * 2,
                            bus_pitch=dst.pitch(target))
            elif last:
                value_bytes = 4 if wide_partial else 2
                program.dma(ST, dst.region, dst.offset + col * value_bytes,
                            output, cols * value_bytes)
            program.post(ST)
