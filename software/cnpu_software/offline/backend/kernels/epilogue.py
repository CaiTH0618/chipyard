"""VPU post-processing for row-major FP16 output panels."""
import struct

from ..contract import VALUES


def zero_fill(program, spans, *, reg=5):
    """Zero FP16 spans with one register fill and bounded contiguous stores."""
    spans = [(address, length) for address, length in spans if length]
    if not spans:
        return
    lanes = program.target.vpu_reg_bytes // 2
    program.vector(VALUES["VFILL"], reg, lanes, 0)
    for address, length in spans:
        for first in range(0, length, lanes):
            program.vector(VALUES["VST"], reg, min(length - first, lanes), address + 2 * first)


def emit(program, offset, rows, cols, postprocess, *, first, last, residual=None, count=None, coalesce=False,
         maximum_reg=0):
    def vector(opcode, dst, payload):
        program.vector(opcode, dst, cols, payload)

    if postprocess in ("relu", "relu6", "add"):
        if postprocess == "relu6":
            six, = struct.unpack("<H", struct.pack("<e", 6))
            program.vector(VALUES["VFILL"], 2, 1, six)
        elements = rows * cols
        chunk = program.target.vpu_reg_bytes // 2 if coalesce else cols
        for element in range(0, elements, chunk):
            length = min(chunk, elements - element)
            address = offset + 2 * element
            program.vector(VALUES["VLD"], 0, length, address)
            if postprocess == "add":
                program.vector(VALUES["VLD"], 1, length, residual + 2 * element)
                program.vector(VALUES["VADD"], 0, length, 1 << 6)
            else:
                program.vector(VALUES["VMAX"], 0, length, 2 << 14)
                if postprocess == "relu6":
                    program.vector(VALUES["VMIN"], 0, length, (2 << 6) | (1 << 14))
            program.vector(VALUES["VST"], 0, length, address)
    elif postprocess in ("relu_avg", "relu_avg_partial"):
        average(program, offset, rows, cols, first, last, count, postprocess == "relu_avg_partial")
    elif postprocess == "relu_max":
        for row in range(rows):
            if first and row == 0:
                vector(VALUES["VLD"], maximum_reg, offset)
            else:
                vector(VALUES["VLD"], 1, offset + row * cols * 2)
                vector(VALUES["VMAX"], maximum_reg, maximum_reg | (1 << 6))
        if last:
            vector(VALUES["VMAX"], maximum_reg, maximum_reg | (2 << 14))
            vector(VALUES["VST"], maximum_reg, offset)
    else:
        raise ValueError(f"unknown post-processing operation {postprocess}")


def average(program, offset, rows, cols, first, last, count, partial):
    # A full FP16 MXU panel fits two FP32 VPU accumulators.
    max_lanes = program.target.vpu_reg_bytes // 4
    bands = [(lane, min(cols - lane, max_lanes), 1 + index)
             for index, lane in enumerate(range(0, cols, max_lanes))]
    if first:
        six, = struct.unpack("<H", struct.pack("<e", 6))
        program.vector(VALUES["VFILL"], 3, 1, six)
        for _, length, acc in bands:
            program.vector(VALUES["VFILL"], acc, length, 0, wide=True)
    for row in range(rows):
        for lane, length, acc in bands:
            program.vector(VALUES["VLD"], 0, length, offset + 2 * (row * cols + lane))
            program.vector(VALUES["VMAX"], 0, length, 2 << 14)
            program.vector(VALUES["VMIN"], 0, length, (3 << 6) | (1 << 14))
            program.vector(VALUES["VADD"], acc, length, acc | (1 << 13), wide=True)
    if last:
        if not partial:
            scale, = struct.unpack("<I", struct.pack("<f", 1 / count))
            program.vector(VALUES["VFILL"], 4, 1, scale, wide=True)
        for lane, length, acc in bands:
            if partial:
                program.vector(VALUES["VST"], acc, length, offset + lane * 4, wide=True)
            else:
                program.vector(VALUES["VMUL"], acc, length, acc | (4 << 6) | (1 << 14), wide=True)
                program.vector(VALUES["VCVT"], 0, length, acc | (1 << 6))
                program.vector(VALUES["VST"], 0, length, offset + lane * 2)
