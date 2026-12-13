"""Reference VPU normalization and function-table instructions."""
import math
import struct

import numpy as np


def read_lut(raw, offset):
    grid, exponent, flags, below, above, reserved = struct.unpack_from("<hbBHHQ", raw, offset)
    table = np.frombuffer(raw, "<f2", 512, offset + 16).reshape(256, 2).copy()
    if not (-16 <= exponent <= 15 and flags < 64 and (flags >> 1 & 3) < 2
            and (flags >> 3 & 3) < 2 and not reserved and np.isfinite(table).all()):
        raise ValueError("invalid VPU function table")
    tails = np.frombuffer(struct.pack("<HH", below, above), "<f2")
    return grid, exponent, flags, tails, table


def apply_lut(lut, values):
    grid, exponent, flags, tails, table = lut
    with np.errstate(invalid="ignore"):
        coordinates = np.ldexp(values.astype(np.float64), -exponent)
        knots = np.floor(coordinates)
        indexes = knots - grid
        valid = (indexes >= 0) & (indexes < 256)
        low = indexes < 0
        result = np.where(low, values if flags & 2 else tails[0],
                          values if flags & 8 else tails[1]).astype("<f2")
        entries = table[indexes[valid].astype(np.intp)].astype(np.float32)
        left, right = entries.T
        if not flags & 1:
            fraction = np.floor((coordinates[valid] - knots[valid]) * 2**24) / 2**24
            left = (fraction * (right - left) + left).astype(np.float32)
        result[valid] = left
        result[np.isnan(values)] = np.float16(np.nan)
        if flags & 32:
            result[values == 0] = values[values == 0]
    return result


def sum_groups(values):
    count = values.shape[1]
    if count % 4:
        values = np.pad(values, ((0, 0), (0, -count % 4)))
    sums = (values[:, 0::4] + values[:, 1::4]) + (values[:, 2::4] + values[:, 3::4])
    return np.add.accumulate(sums, axis=1)[:, -1:]


def normalize(raw, offset, target, span):
    read, write = target.vpu_read_beat, target.vpu_write_beat
    span(offset, 32, read, read)
    src, dst, gamma, beta, cols, rows, pitch, eps, flags, reserved = struct.unpack_from("<IIIIHHIfHH", raw, offset)
    fmt = flags >> 2
    if fmt not in (0, 1) or reserved or not cols or not rows or not math.isfinite(eps) or eps <= 0:
        raise ValueError("invalid VPU normalization descriptor")
    dtype = np.dtype("<f4" if fmt else "<f2")
    beat = max(read, write)
    size = dtype.itemsize * cols
    if pitch % beat or pitch < size:
        raise ValueError("invalid VPU normalization stride")
    extent = (rows - 1) * pitch + size
    span(src, extent, read, read)
    span(dst, extent, write, write)
    span(gamma, size, read, read)
    if flags & 2:
        span(beta, size, read, read)
    for start, length in [(offset, 32), (gamma, size)] + ([(beta, size)] if flags & 2 else []):
        if dst < start + length and start < dst + extent:
            raise ValueError("VPU normalization output aliases the descriptor or affine weights")
    if src != dst and dst < src + extent and src < dst + extent:
        raise ValueError("VPU normalization input and output partially overlap")

    src_view = np.ndarray((rows, cols), dtype, raw, src, (pitch, dtype.itemsize))
    values = src_view.astype(np.float32)
    inverse_cols = np.float32(1 / cols)
    if flags & 1:
        values -= sum_groups(values) * inverse_cols
    scale = np.float32(1) / np.sqrt(sum_groups(values * values) * inverse_cols + np.float32(eps))
    result = (values * scale) * np.frombuffer(raw, dtype, cols, gamma)
    if flags & 2:
        result += np.frombuffer(raw, dtype, cols, beta)
    np.ndarray((rows, cols), dtype, raw, dst, (pitch, dtype.itemsize))[:] = result
