"""VPU post-processing for row-major FP16 output panels."""
import struct


def zero_fill(program, spans, *, reg=5):
    """Zero FP16 spans with one register fill and bounded contiguous stores."""
    spans = [(address, length) for address, length in spans if length]
    if not spans:
        return
    lanes = program.target.vpu_reg_bytes // 2
    program.vector(0x62, reg, lanes, 0)
    for address, length in spans:
        for first in range(0, length, lanes):
            program.vector(0x61, reg, min(length - first, lanes), address + 2 * first)


def emit(program, offset, rows, cols, postprocess, *, first, last, residual=None, count=None):
    def vector(opcode, dst, payload):
        program.vector(opcode, dst, cols, payload)

    if postprocess in ("relu", "relu6", "add"):
        if postprocess == "relu6":
            six, = struct.unpack("<H", struct.pack("<e", 6))
            program.vector(0x62, 2, 1, six)
        for row in range(rows):
            address = offset + row * cols * 2
            vector(0x60, 0, address)
            if postprocess == "add":
                vector(0x60, 1, residual + row * cols * 2)
                vector(0x68, 0, 1 << 6)
            else:
                vector(0x6C, 0, 2 << 14)
                if postprocess == "relu6":
                    vector(0x6B, 0, (2 << 6) | (1 << 14))
            vector(0x61, 0, address)
    elif postprocess in ("relu_avg", "relu_avg_partial"):
        average(program, offset, rows, cols, first, last, count, postprocess == "relu_avg_partial")
    elif postprocess == "relu_max":
        for row in range(rows):
            if first and row == 0:
                vector(0x60, 0, offset)
            else:
                vector(0x60, 1, offset + row * cols * 2)
                vector(0x6C, 0, 1 << 6)
        if last:
            vector(0x6C, 0, 2 << 14)
            vector(0x61, 0, offset)
    else:
        raise ValueError(f"unknown post-processing operation {postprocess}")


def average(program, offset, rows, cols, first, last, count, partial):
    # A full FP16 MXU panel fits two FP32 VPU accumulators.
    max_lanes = program.target.vpu_reg_bytes // 4
    bands = [(lane, min(cols - lane, max_lanes), 1 + index)
             for index, lane in enumerate(range(0, cols, max_lanes))]
    if first:
        six, = struct.unpack("<H", struct.pack("<e", 6))
        program.vector(0x62, 3, 1, six)
        for _, length, acc in bands:
            program.vector(0x62, acc, length, 0, wide=True)
    for row in range(rows):
        for lane, length, acc in bands:
            program.vector(0x60, 0, length, offset + 2 * (row * cols + lane))
            program.vector(0x6C, 0, length, 2 << 14)
            program.vector(0x6B, 0, length, (3 << 6) | (1 << 14))
            program.vector(0x68, acc, length, acc | (1 << 13), wide=True)
    if last:
        if not partial:
            scale, = struct.unpack("<I", struct.pack("<f", 1 / count))
            program.vector(0x62, 4, 1, scale, wide=True)
        for lane, length, acc in bands:
            if partial:
                program.vector(0x61, acc, length, offset + lane * 4, wide=True)
            else:
                program.vector(0x6A, acc, length, acc | (4 << 6) | (1 << 14), wide=True)
                program.vector(0x63, 0, length, acc | (1 << 6))
                program.vector(0x61, 0, length, offset + lane * 2)
