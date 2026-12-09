"""Measure the private Scratchpad address span of a sealed core image."""
import struct

from .program import DMA_BASE, DMA_DIM, ENTRY, HEADER, LD, MXU, ST, VPU
from .target import align


def private_end(image, target, *, shared=False):
    if shared:
        return 0
    _, _, count, directory, _ = HEADER.unpack_from(image)
    m, n, _ = target.mxu_shape
    a_beat, b_beat, c_read, c_write = target.mxu_beats
    peak = 0
    for i in range(count):
        kind, _, start, length, _ = ENTRY.unpack_from(image, directory + i * ENTRY.size)
        stream = kind - 1
        if start + length > len(image) or length % 8:
            raise ValueError("invalid image instruction span")
        strides = [0] * 5
        for word, in struct.iter_unpack("<Q", memoryview(image)[start:start + length]):
            op, arg = word & 255, word >> 8
            end = 0
            if stream in (LD, ST) and 0x20 <= op <= 0x24:
                _, local, size = DMA_BASE.unpack_from(image, arg)
                end = local + size
                for dim in range(op - 0x20):
                    rows, steps, _ = DMA_DIM.unpack_from(image, arg + DMA_BASE.size + dim * DMA_DIM.size)
                    if not rows:
                        raise ValueError("invalid DMA dimension")
                    end += (rows - 1) * steps * target.dma_beat
            elif stream == MXU:
                if op == 0x41:
                    index = arg & 255
                    if index >= len(strides):
                        raise ValueError("invalid MXU stride index")
                    strides[index] = arg >> 8
                elif op == 0x30:
                    if arg >> 20 != 1:
                        raise ValueError("unsupported LOAD_C addressing")
                    end = align((arg & 0xfffff) + 2 * n, c_read)
                elif op == 0x40:
                    a, b, k = arg & 0xfffff, (arg >> 20) & 0xfffff, arg >> 40
                    mode, am, ak, bn, bk = strides
                    if mode != 1 or not k:
                        raise ValueError("unsupported EXEC addressing")
                    end = max(align(a + (m - 1) * am + (k - 1) * ak + 2, a_beat),
                              align(b + (n - 1) * bn + (k - 1) * bk + 2, b_beat))
                elif op == 0x50:
                    if (arg >> 20) & 3 != 1:
                        raise ValueError("unsupported STORE_C addressing")
                    end = align((arg & 0xfffff) + (m - 1) * (arg >> 22) + 2 * n, c_write)
            elif stream == VPU and op in (0x60, 0x61):
                width = 4 if (arg >> 22) & 3 == 1 else 2
                beat = target.vpu_read_beat if op == 0x60 else target.vpu_write_beat
                end = align((arg >> 24) + ((arg >> 6) & 65535) * width, beat)
            peak = max(peak, end)
    if peak > target.spad_bytes:
        raise ValueError(f"private Scratchpad access ends at {peak} beyond software limit {target.spad_bytes}")
    return peak
