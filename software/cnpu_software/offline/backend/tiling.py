"""Partition independent output rectangles at full DMA beats."""
from dataclasses import dataclass

from .target import align


@dataclass(frozen=True)
class Tile:
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int


def partition(rows, cols, cores, *, row_grain, col_grain, prefer_columns=False):
    row_units = align(rows, row_grain) // row_grain
    col_units = align(cols, col_grain) // col_grain
    active = min(cores, row_units * col_units)
    best = None
    for bands in range(1, min(active, row_units) + 1):
        lanes = [(active + i) // bands for i in range(bands)]
        if max(lanes) > col_units:
            continue
        tiles = []
        row_start = used = previous_units = 0
        for band, lane_count in enumerate(lanes):
            used += lane_count
            units = max(previous_units + 1, min(row_units * used // active, row_units - bands + band + 1))
            row_stop = min(rows, units * row_grain)
            for lane in range(lane_count):
                col_start = (lane * col_units // lane_count) * col_grain
                col_stop = ((lane + 1) * col_units // lane_count) * col_grain
                tiles.append(Tile(row_start, row_stop, col_start, col_stop))
            row_start = row_stop
            previous_units = units
        if any(tile.row_start == tile.row_stop for tile in tiles):
            continue
        peak = max((tile.row_stop - tile.row_start) * (tile.col_stop - tile.col_start) for tile in tiles)
        score = (peak, bands if prefer_columns else -bands)
        if best is None or score < best[0]:
            best = score, tiles
    if best is None:
        raise ValueError("could not partition output")
    return best[1]


def ring_waves(accesses, capacity, depth, beat):
    """Pack successive per-core transfers into ordered, independently reusable waves."""
    if depth < 1 or capacity < depth * beat:
        raise ValueError("invalid SharedSPM ring capacity")
    width = capacity // depth // beat * beat
    cursors = [0] * len(accesses)
    waves = []
    peak = 0
    while any(i < len(queue) for i, queue in zip(cursors, accesses)):
        offsets, consumers = {}, {}
        used = 0
        while True:
            advanced = False
            for role, queue in enumerate(accesses):
                cursor = cursors[role]
                if cursor == len(queue) or depth == 1 and role in consumers:
                    continue
                pc, data = queue[cursor]
                footprint = data[1:]
                if footprint not in offsets:
                    _, _, size, rows, _ = footprint
                    end = used + align(size * rows, beat)
                    if end > width:
                        continue
                    offsets[footprint] = used
                    used = end
                consumers.setdefault(role, []).append((pc, data))
                cursors[role] += 1
                advanced = True
            if not advanced:
                break
        if not consumers:
            raise ValueError("staged DMA does not fit one SharedSPM ring slot")
        waves.append((offsets, consumers))
        peak = max(peak, used)
    slots = min(depth, len(waves))
    return waves, peak, slots * peak
