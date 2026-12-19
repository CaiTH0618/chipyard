"""Measure the private Scratchpad address span of a sealed core image."""
import struct

from .contract import VALUES
from .program import DMA_BASE, DMA_DIM, ENTRY, LD, MXU, ST, VPU, read_header
from .target import align
from .mxu_run import decode_run, write_config


def private_end(image, target, *, shared=False):
    count, directory = read_header(image, target.program_tag)
    if shared:
        return 0
    peak = 0
    for i in range(count):
        kind, _, start, length, _ = ENTRY.unpack_from(image, directory + i * ENTRY.size)
        stream = kind - 1
        if start + length > len(image) or length % 8:
            raise ValueError("invalid image instruction span")
        strides = [0] * (VALUES["MXU_CFG_LAST"] + 1)
        for word, in struct.iter_unpack("<Q", memoryview(image)[start:start + length]):
            op, arg = word & 255, word >> 8
            end = 0
            if stream in (LD, ST) and VALUES["DMA_COPY_FIRST"] <= op <= VALUES["DMA_COPY_LAST"]:
                _, local, size = DMA_BASE.unpack_from(image, arg)
                end = local + size
                for dim in range(op - VALUES["DMA_COPY_FIRST"]):
                    rows, steps, _ = DMA_DIM.unpack_from(image, arg + DMA_BASE.size + dim * DMA_DIM.size)
                    if not rows:
                        raise ValueError("invalid DMA dimension")
                    end += (rows - 1) * steps * target.dma_beat
            elif stream == MXU:
                if op == VALUES["MXU_CFG"]:
                    index = arg & 255
                    write_config(strides, index, arg >> 8)
                elif op == VALUES["MXU_RUN_SHAPED" if target.shaped else "MXU_RUN"]:
                    end = decode_run(target, strides, arg).end
                elif op not in (VALUES["WAIT"], VALUES["WAIT_SHARED"], VALUES["POST"], VALUES["POST_SHARED"]):
                    raise ValueError(f"invalid MXU opcode {op:#x}")
            elif stream == VPU and op in (VALUES["VLD"], VALUES["VST"]):
                width = 4 if (arg >> 22) & 3 == 1 else 2
                beat = target.vpu_read_beat if op == VALUES["VLD"] else target.vpu_write_beat
                end = align((arg >> 24) + ((arg >> 6) & 65535) * width, beat)
            elif stream == VPU and op in (VALUES["VNORM"], VALUES["VFLUT_LOAD"]):
                offset = arg >> 24
                beat = target.vpu_read_beat
                if offset % beat:
                    raise ValueError("unaligned VPU descriptor or function table")
                size = 32 if op == VALUES["VNORM"] else 1040
                end = offset + align(size, beat)
            peak = max(peak, end)
    if peak > target.spad_bytes:
        raise ValueError(f"private Scratchpad access ends at {peak} beyond software limit {target.spad_bytes}")
    return peak
