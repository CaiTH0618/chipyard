"""Split-half rotary position encoding for Llama 3."""

import math

import numpy as np

from ..contract import VALUES
from ..program import LD, ROPE, ST, VPU, WEIGHTS


def tables(head_dim, positions, theta, scaling):
    inverse = np.float32(theta) ** (-np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim))
    if scaling is not None:
        wavelength = np.float32(2 * math.pi) / inverse
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        blend = np.clip((scaling["original_max_position_embeddings"] / wavelength - low) / (high - low), 0, 1)
        inverse = inverse / scaling["factor"] * (1 - blend) + inverse * blend
    angles = np.asarray(positions, np.float32)[:, None] * inverse
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1).astype("<f4").tobytes()


def emit(program, weights, src, dst, tile, *, head_dim, coefficients):
    half = head_dim // 2
    if half * 4 > program.target.vpu_reg_bytes:
        raise ValueError("rotary half-head exceeds VPU width")
    width = head_dim * 2
    cos, sin = width, 2 * width
    table_region, table = (ROPE, 0) if coefficients is None else (WEIGHTS, weights(coefficients))

    def vector(op, reg, operands, *, wide=False):
        program.vector(VALUES[op], reg, half, operands, wide=wide)

    ticket = 0
    for row in range(tile.row_start, tile.row_stop):
        for head in range(tile.col_start, tile.col_stop, head_dim):
            program.wait(LD, ST, ticket)
            if head == tile.col_start:
                program.dma(LD, table_region, table + row * 2 * width, cos, 2 * width)
            src.dma_rows(program, LD, row, 1, 0, col=2 * head, size=width)
            program.post(LD)
            ticket += 1
            program.wait(VPU, LD, ticket)
            vector("VLD", 0, 0)
            vector("VLD", 1, width // 2)
            vector("VLD", 2, cos, wide=True)
            vector("VLD", 3, sin, wide=True)
            vector("VMUL", 4, 0 | (2 << 6) | (1 << 12), wide=True)
            vector("VMUL", 5, 1 | (3 << 6) | (1 << 12), wide=True)
            vector("VSUB", 4, 4 | (5 << 6), wide=True)
            vector("VMUL", 5, 1 | (2 << 6) | (1 << 12), wide=True)
            vector("VMUL", 6, 0 | (3 << 6) | (1 << 12), wide=True)
            vector("VADD", 5, 5 | (6 << 6), wide=True)
            vector("VCVT", 0, 4 | (1 << 6))
            vector("VCVT", 1, 5 | (1 << 6))
            vector("VST", 0, 0)
            vector("VST", 1, width // 2)
            program.post(VPU)
            program.wait(ST, VPU, ticket)
            dst.dma_rows(program, ST, row, 1, 0, col=2 * head, size=width)
            program.post(ST)
