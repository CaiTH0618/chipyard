"""Stream packed weights through two private buffers and reuse input panels."""

from dataclasses import dataclass, field
from functools import lru_cache
from math import ceil

import numpy as np

from ..program import LD, MXU, SHARED_BUS, ST, WEIGHTS
from ..target import align


SHAPED_WEIGHT_PANEL = 64


@dataclass
class PackedWeight:
    matrix: np.ndarray
    offsets: dict = field(default_factory=dict, init=False)

    def address(self, weights, lanes, *, shaped=False, blocked=False):
        key = (lanes, shaped, blocked)
        if key not in self.offsets:
            cols, depth = self.matrix.shape
            if blocked:
                panel = SHAPED_WEIGHT_PANEL
                # [N panel][K][N lane] gives each streamed DMA a contiguous range.
                data = np.ascontiguousarray(self.matrix.reshape(cols // panel, panel, depth).transpose(0, 2, 1))
            elif shaped:
                data = np.zeros((depth, align(cols, 32)), dtype=self.matrix.dtype)
                data[:, :cols] = self.matrix.T
            else:
                data = np.ascontiguousarray(self.matrix.reshape(cols // lanes, lanes, depth).transpose(0, 2, 1))
            self.offsets[key] = weights(memoryview(data).cast("B"), packed=True)
        return self.offsets[key]


@dataclass(frozen=True)
class Layout:
    k: int
    panel: int
    band: int
    resident: bool
    a_pitch: int
    a_size: int
    b_size: int
    partial: int
    result: int
    result_size: int


@lru_cache(maxsize=256)
def layout(target, rows, cols, depth, hbm_rows):
    """Choose a fitting tile using DMA payload, issue overhead and MXU steps."""
    beat = target.dma_beat
    _, n, _ = target.mxu_shape
    alignment = max(beat, *target.mxu_beats)
    grain = beat // 2
    best = None
    for k in sorted({depth, *(k for k in (128, 256, 512, 1024, 2048) if depth % k == 0)}):
        chunks = depth // k
        for resident in (True, False):
            a_pitch = 2 * (depth if resident else k)
            a_size = align(rows * a_pitch, alignment)
            a_end = a_size * (1 if resident else 2)
            for panel in sorted({min(cols, size) for size in (grain, 32, 64, 128, 256, 512)}):
                b_size = align(2 * k * panel, alignment)
                partial = a_end + 2 * b_size
                bands = {panel, *(min(cols, width) for width in (128, 256, 512, 1024))}
                for band in sorted(width for width in bands if width >= panel and width % panel == 0):
                    result = partial + (align(4 * rows * band, alignment) if chunks > 1 else 0)
                    result_size = align(2 * rows * band, alignment)
                    if result + 2 * result_size > target.spad_bytes:
                        continue
                    loads = 1 if resident else ceil(cols / band)
                    # HBM sources compete with streamed weights. Shared rows still
                    # occupy the core load stream, so reuse them as well.
                    input_cost = 2 * depth * loads * (rows + 3 * hbm_rows) // beat
                    weight_steps = ceil(cols / panel) * chunks
                    issue_cost = weight_steps * (28 + (panel // n if chunks > 1 else 0))
                    input_issue = (1 if resident else loads * chunks) * (4 + rows)
                    output_issue = ceil(cols / band) * (4 + rows)
                    # A shorter first B transfer starts the MXU earlier.
                    startup = 2 * k * panel // beat
                    score = (input_cost + issue_cost + input_issue + output_issue + startup,
                             -k, -panel, -band)
                    if best is None or score < best[0]:
                        best = (score, Layout(k, panel, band, resident, a_pitch, a_size,
                                              b_size, partial, result, result_size))
    if best is None:
        raise ValueError("streamed matrix multiply exceeds private Scratchpad")
    return best[1]


def emit(program, weights, src, dst, tile, packed):
    target = program.target
    if target.shaped:
        from . import shaped_matmul
        shaped_matmul.emit(program, weights, src, dst, tile, packed=packed)
        return
    _, lanes, _ = target.mxu_shape
    rows = tile.row_stop - tile.row_start
    cols = tile.col_stop - tile.col_start
    shared_rows = rows if src.region == SHARED_BUS else max(0, min(tile.row_stop, src.shared_rows) - tile.row_start)
    plan = layout(target, rows, cols, src.cols, rows - shared_rows)
    weight_base = packed.address(weights, lanes)
    b_base = plan.a_size * (1 if plan.resident else 2)
    full_pitch = 2 * src.cols * lanes
    steps = completed = chunks = 0
    released = [0, 0]
    if plan.resident:
        src.dma_rows(program, LD, tile.row_start, rows, 0)

    for band in range(tile.col_start, tile.col_stop, plan.band):
        width = min(plan.band, tile.col_stop - band)
        result = plan.result + completed % 2 * plan.result_size
        for first in range(0, src.cols, plan.k):
            k = min(plan.k, src.cols - first)
            last = first + k == src.cols
            a_slot = chunks % 2
            a = 2 * first if plan.resident else a_slot * plan.a_size
            if not plan.resident:
                # The whole output band consumes this A panel before the slot can be reused.
                program.wait(LD, MXU, released[a_slot])
                src.dma_rows(program, LD, tile.row_start, rows, a, col=2 * first,
                             size=2 * k, local_pitch=plan.a_pitch)
            for col in range(band, band + width, plan.panel):
                count = min(plan.panel, band + width - col)
                b = b_base + steps % 2 * plan.b_size
                panel = weight_base + col // lanes * full_pitch + 2 * first * lanes
                # Reuse the B slot from two runs ago while the other slot feeds the MXU.
                program.wait(LD, MXU, steps - 1 if steps else 0)
                if k == src.cols:
                    program.dma(LD, WEIGHTS, panel, b, 2 * k * count)
                else:
                    group_pitch = 2 * k * lanes
                    program.dma(LD, WEIGHTS, panel, b, group_pitch, rows=count // lanes,
                                local_pitch=group_pitch, bus_pitch=full_pitch)
                program.post(LD)
                steps += 1
                program.wait(MXU, LD, steps)
                if last and col == band and completed >= 2:
                    # Writeback releases the corresponding FP16 result slot.
                    program.wait(MXU, ST, completed - 1)
                partial = plan.partial + 4 * (col - band)
                program.mxu_run(a, b, result + 2 * (col - band) if last else partial,
                                rows=rows, cols=count, k=k, a_pitch=plan.a_pitch, b_n=2,
                                b_k=2 * lanes, group_pitch=2 * k * lanes,
                                c_pitch=(2 if last else 4) * width,
                                initial=partial if first else 0, initial_mode=2 if first else 0,
                                initial_pitch=4 * width, fp32=not last)
                program.post(MXU)
            released[a_slot] = steps
            chunks += 1
        program.wait(ST, MXU, steps)
        dst.dma_rows(program, ST, tile.row_start, rows, result, col=2 * band, size=2 * width)
        program.post(ST)
        completed += 1
