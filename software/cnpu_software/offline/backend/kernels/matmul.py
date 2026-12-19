"""Shared strided MXU lowering for affine layers and dynamic transforms."""
from dataclasses import dataclass

from ..program import LD, MXU, SHARED_BUS, ST, VPU, WEIGHTS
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
    shared_rows: int = 0
    shared_offset: int = 0

    def pitch(self, target):
        return align(self.cols * 2, target.dma_beat)

    def size(self, target):
        return self.rows * self.pitch(target)

    def dma_rows(self, program, stream, first, count, local, *, col=0, size=None, local_pitch=None):
        """Transfer consecutive tensor rows, splitting at the Shared SPM boundary."""
        pitch = self.pitch(program.target)
        size = pitch if size is None else size
        local_pitch = size if local_pitch is None else local_pitch
        shared = max(0, min(count, self.shared_rows - first))
        for region, base, row, address, length in (
            (SHARED_BUS, self.shared_offset, first, local, shared),
            (self.region, self.offset, first + shared, local + shared * local_pitch, count - shared),
        ):
            if not length:
                continue
            bus = base + row * pitch + col
            if size == local_pitch == pitch:
                program.dma(stream, region, bus, address, length * size)
            else:
                program.dma(stream, region, bus, address, size,
                            rows=length, local_pitch=local_pitch, bus_pitch=pitch)


def pack_panel(weight, bias, k, k_padded, col, cols, valid, lanes):
    """Pack an aligned B panel as [output group][K][lane]."""
    import numpy as np

    data = np.zeros((cols // lanes, k_padded, lanes), dtype="<u2")
    source = np.frombuffer(weight, dtype="<u2").reshape(-1, k)
    for group in range((valid + lanes - 1) // lanes):
        first = group * lanes
        count = min(lanes, valid - first)
        data[group, :k, :count] = source[col + first:col + first + count].T
    return data.tobytes(), bias[2 * col:2 * (col + valid)] + bytes((cols - valid) * 2)


def emit(program, weights, src, dst, *, postprocess=None, weight=None, bias=None,
         transform=None, residual=None, tile=None):
    target = program.target
    if target.shaped:
        from . import shaped_matmul
        tile = tile or Tile(0, dst.rows, 0, dst.pitch(target) // 2)
        shaped_matmul.emit(program, weights, src, dst, tile, weight=weight, bias=bias,
                           transform=transform, postprocess=postprocess, residual=residual)
        return
    m, n, k_block = target.mxu_shape
    beat = target.dma_beat
    local_alignment = max(*target.mxu_beats, beat)
    k = src.cols
    if weight is not None and bias is None:
        bias = bytes(2 * dst.cols)
    tile = tile or Tile(0, dst.rows, 0, dst.pitch(target) // 2)
    wide_partial = postprocess == "relu_avg_partial"
    reduce = postprocess in ("relu_max", "relu_avg", "relu_avg_partial")
    row_start, row_stop = (0, src.rows) if reduce and tile.row_stop == 1 else (tile.row_start, tile.row_stop)
    panel = min(target.vpu_reg_bytes // 2, 64)
    panel -= panel % (beat // 2)
    a_pitch = src.pitch(target)
    k_padded = align(k, k_block)
    b_pitch = k_padded * 2 if transform is None else k * 2

    def layouts(a_slots):
        for rows in (ROW_TILE, 16, 8, m):
            for cols in range(panel, 0, -(beat // 2)):
                a_size = rows * a_pitch
                a_slot = align(a_size, local_alignment)
                b = a_slots * a_slot
                b_size = align(cols * b_pitch, local_alignment)
                bias_at = b + b_size
                c = align(bias_at + cols * 2, local_alignment)
                c_size = rows * cols * 2
                residual_at = c + 2 * c_size
                end = residual_at + (2 * c_size if residual is not None else 0)
                yield (rows * cols, cols, rows, end, a_size, a_slot, b, b_size, bias_at, c, c_size, residual_at)

    a_slots = 2
    candidates = list(layouts(a_slots))
    fitting = [candidate for candidate in candidates if candidate[3] <= target.spad_bytes]
    if not fitting:
        if transform is not None or residual is not None or postprocess is not None:
            raise ValueError(f"matmul needs at least {min(candidate[3] for candidate in candidates)} private Scratchpad bytes")
        # Keep a full K weight panel across row tiles even if A cannot double-buffer.
        a_slots = 1
        fitting = [candidate for candidate in layouts(a_slots) if candidate[3] <= target.spad_bytes]
        if not fitting:
            emit_split_k(program, weights, src, dst, weight, bias, tile)
            return
    _, panel, row_tile, _, a_size, a_slot, b, b_size, bias_at, c, c_size, residual_at = max(fitting)
    zero = weights(bytes(max(a_size, b_size, panel * 2)))

    b_n, b_k = (2, n * 2) if transform is None else (b_pitch, 2)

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
            a = sequence % a_slots * a_slot
            output = c + slot * c_size
            skip = residual_at + slot * c_size
            program.wait(LD, MXU, max(0, sequence - (a_slots - 1)))
            if residual is not None:
                program.wait(LD, ST, max(0, sequence - 1))
            if row == row_start:
                if a_slots == 2:
                    program.wait(LD, MXU, sequence)
                if transform is None:
                    program.dma(LD, WEIGHTS, weights_at, b, cols * b_pitch, stage=True)
                    program.dma(LD, WEIGHTS, bias_at_hbm, bias_at, cols * 2)
                else:
                    program.dma(LD, WEIGHTS, zero, b, b_size)
                    program.dma(LD, transform.region, transform.offset + col * b_pitch, b,
                                align(valid * b_pitch, beat), stage=True)
            program.dma(LD, src.region, src.offset + row * a_pitch, a, rows * a_pitch, resident=True)
            if residual is not None:
                pitch = residual.pitch(target)
                program.dma(LD, residual.region, residual.offset + row * pitch + col * 2,
                            skip, cols * 2, rows=rows, local_pitch=cols * 2, bus_pitch=pitch)
            program.post(LD)
            sequence += 1
            program.wait(MXU, LD, sequence)
            program.wait(MXU, ST, max(0, sequence - 2))
            program.mxu_run(a, b, output, rows=rows, cols=cols, k=k,
                            a_pitch=a_pitch, b_n=b_n, b_k=b_k, c_pitch=cols * 2,
                            group_pitch=n * k_padded * 2 if transform is None else 0,
                            initial=bias_at, initial_mode=1 if transform is None else 0)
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


def emit_split_k(program, weights, src, dst, weight, bias, tile):
    """Accumulate partial affine products in FP32 when a full K panel cannot fit."""
    import numpy as np

    target = program.target
    beat = target.dma_beat
    alignment = max(target.mxu_beats)
    lanes = target.mxu_shape[1]
    cols = beat // 2
    row_tile = 16
    k_tile = min(1024, (target.spad_bytes - 2 * alignment - 3 * beat * row_tile)
                 // (2 * (row_tile + cols)))
    k_tile = k_tile // (alignment // 2) * (alignment // 2)
    if not k_tile or src.cols % (beat // 2):
        raise ValueError("split K requires beat-aligned affine inputs and a fitting tile")
    a_pitch = k_tile * 2
    b = align(row_tile * a_pitch, alignment)
    bias_at = b + cols * a_pitch
    accumulator = align(bias_at + beat, alignment)
    result = accumulator + 2 * row_tile * beat
    src_pitch, dst_pitch = src.pitch(target), dst.pitch(target)
    matrix = np.frombuffer(weight, dtype="<f2").reshape(dst.cols, src.cols)
    step = finished = 0
    for col in range(tile.col_start, tile.col_stop, cols):
        valid = min(cols, dst.cols - col)
        panels = []
        bias_data = bias[2 * col:2 * (col + valid)]
        bias_at_hbm = weights(bias_data.ljust(beat, b"\0"))
        for first in range(0, src.cols, k_tile):
            k = min(k_tile, src.cols - first)
            data = matrix[col:col + valid, first:first + k].tobytes()
            packed, _ = pack_panel(data, bias_data, k, k, 0, cols, valid, lanes)
            panels.append((first, k, weights(packed)))
        for row in range(tile.row_start, tile.row_stop, row_tile):
            rows = min(row_tile, tile.row_stop - row)
            for first, k, offset in panels:
                program.wait(LD, MXU, step)
                if first == 0:
                    program.wait(LD, ST, finished)
                    program.dma(LD, WEIGHTS, bias_at_hbm, bias_at, beat)
                program.dma(LD, WEIGHTS, offset, b, k * cols * 2)
                program.dma(LD, src.region, src.offset + row * src_pitch + 2 * first,
                            0, 2 * k, rows=rows, local_pitch=a_pitch, bus_pitch=src_pitch)
                program.post(LD)
                step += 1
                program.wait(MXU, LD, step)
                last = first + k == src.cols
                program.mxu_run(0, b, result if last else accumulator, rows=rows, cols=cols, k=k,
                                a_pitch=a_pitch, b_n=2, b_k=16, group_pitch=k * 16,
                                c_pitch=beat if last else 2 * beat, initial_pitch=2 * beat,
                                initial=bias_at if first == 0 else accumulator,
                                initial_mode=1 if first == 0 else 2, fp32=not last)
                program.post(MXU)
            finished += 1
            program.wait(ST, MXU, step)
            program.dma(ST, dst.region, dst.offset + row * dst_pitch + 2 * col,
                        result, beat, rows=rows, local_pitch=beat, bus_pitch=dst_pitch)
            program.post(ST)
