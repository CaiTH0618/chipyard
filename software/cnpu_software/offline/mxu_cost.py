"""Fast Scratchpad-aware cost estimates for dense MXU_RUN instructions."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, gcd, lcm


@dataclass(frozen=True)
class Shape:
    name: str
    m: int
    n: int
    swap: bool = False
    shared_feed: bool = False
    narrow_rows: bool = False
    route_risk: int = 0
    hardware: str = ""


BASE = Shape("4x8", 4, 8)
BASE_RETAIN = Shape("4x8-retain", 4, 8, narrow_rows=True, route_risk=1,
                    hardware="Fixed array with row-beat retention for 8 B-aligned input.")
SHAPES = (
    BASE, BASE_RETAIN,
    Shape("8x4", 8, 4, swap=True, route_risk=1,
          hardware="Swap operand roles; retain aligned K segments of KV rows on the 64 B port."),
    Shape("8x4-narrow", 8, 4, narrow_rows=True, route_risk=1,
          hardware="Keep the existing port roles; prefetch two sets of four A rows."),
    Shape("2x16", 2, 16, route_risk=1,
          hardware="Two 2x8 halves; fill two B groups over the existing 64 B port."),
    Shape("2x16-shared", 2, 16, shared_feed=True, route_risk=2,
          hardware="Two 2x8 halves; borrow idle 32 B A-port beats for packed B."),
    Shape("16x2", 16, 2, swap=True, route_risk=2,
          hardware="Transposed wide mode; time-multiplex the 16 A vectors."),
    Shape("1x32", 1, 32, route_risk=3,
          hardware="Four 1x8 groups; four B groups and a wider broadcast."),
    Shape("1x32-shared", 1, 32, shared_feed=True, route_risk=4,
          hardware="Four 1x8 groups; split B over both ports and buffer across steps."),
    Shape("32x1", 32, 1, swap=True, route_risk=3,
          hardware="Four groups with exchanged operands and serialized C rows."),
)


@dataclass(frozen=True)
class Cost:
    cycles: int
    lower: int
    steps: int
    reads_a: int
    reads_b: int
    reads_initial: int
    writes: int
    tiles: int
    traversal: str
    bottleneck: str


def beats(address, size, width):
    return ceil((address % width + size) / width)


def tile_classes(length, tile, period):
    """Return (offset, valid lanes, repeated tiles) for beat-alignment classes."""
    full, tail = divmod(length, tile)
    for index in range(min(full, period)):
        yield index * tile, tile, 1 + (full - 1 - index) // period
    if tail:
        yield full * tile, tail, 1


@lru_cache(maxsize=65536)
def operand(base, vectors, stride, ks, k, width, retain, partial=False):
    """Aligned read requests and producer cycles for one operand tiling."""
    steps = ceil(k / 4)
    if retain and ks == 2 and ((base | stride) % width == 0 or
                               partial and (base | stride) % 8 == 0):
        # A row beat holds width/8 consecutive K steps.
        requests = sum(beats(base + row * stride, 2 * k, width) for row in range(vectors))
        return requests, requests
    period = width // gcd(width, 4 * ks)
    requests = 0
    for step, lanes, count in tile_classes(k, 4, period):
        aligned = {(base + row * stride + (step + j) * ks) // width
                   for row in range(vectors) for j in range(lanes)}
        requests += count * len(aligned)
    # The general assembler presents the next tile after the current tile issues.
    return requests, requests + 2 * steps


def share_packed_reads(a_reads, b_reads):
    # A 64 B B beat moves to the 32 B port as two reads. Balance port loads
    # within the microblock, assuming enough prefetch buffering to interleave.
    move = max(0, min(b_reads, (b_reads - a_reads) // 3))
    return min((max(a_reads + 2 * n, b_reads - n), n)
               for n in (move, min(b_reads, move + 1)))[1]


@lru_cache(maxsize=65536)
def dense(run, shape, columns_first):
    m, n = shape.m, shape.n
    a_width, b_width = (64, 32) if shape.swap else (32, 64)
    steps = ceil(run.k / 4)
    mt, nt = ceil(run.rows / m), ceil(run.cols / n)
    keep = run.k <= (256 if columns_first else 128)
    row_period = lcm(*(64 // gcd(64, m * stride)
                       for stride in (run.a_m, run.c_pitch, run.initial_pitch)))
    col_period = lcm(8 // gcd(8, n), 64 // gcd(64, n * run.b_n),
                     16 // gcd(16, n * run.output_bytes), 16 // gcd(16, n * 2))
    total = a_total = b_total = initial_total = writes = 0
    a_service = b_service = 0
    for row, rows, row_count in tile_classes(run.rows, m, row_period):
        for col, cols, col_count in tile_classes(run.cols, n, col_period):
            a, at = operand((run.a + row * run.a_m) % a_width, rows,
                            run.a_m, run.a_k, run.k, a_width, True, shape.swap or shape.narrow_rows)
            if run.packed:
                groups = ((col + cols - 1) // 8 - col // 8 + 1)
                b = groups * steps * (64 // b_width)
                bt = b
            else:
                b, bt = operand((run.b + col * run.b_n) % b_width, cols,
                                run.b_n, run.b_k, run.k, b_width, False)
            c = sum(beats(run.c + (row + i) * run.c_pitch + col * run.output_bytes,
                          cols * run.output_bytes, 16) for i in range(rows))
            initial = 0
            if run.initial_mode == 1:
                initial = beats(run.initial + col * 2, cols * 2, 16)
            elif run.initial_mode == 2:
                initial = sum(beats(run.initial + (row + i) * run.initial_pitch + col * 4,
                                    cols * 4, 16) for i in range(rows))

            count = row_count * col_count
            replay = 0
            if keep:
                replay = (row_count * (col_count - (col == 0)) if columns_first
                          else col_count * (row_count - (row == 0)))
            for count, replayed in ((count - replay, False), (replay, True)):
                if not count:
                    continue
                ar, ac = (0, 0) if replayed and columns_first else (a, at)
                br, bc = (0, 0) if replayed and not columns_first else (b, bt)
                if shape.shared_feed and run.packed:
                    moved = share_packed_reads(ac, bc)
                    ar, ac, br, bc = ar + 2 * moved, ac + 2 * moved, br - moved, bc - moved
                a_total += count * ar
                b_total += count * br
                a_service += count * ac
                b_service += count * bc
                initial_total += count * initial
                writes += count * c
                total += count * max(steps, ac, bc, initial, c)

    tiles = mt * nt
    work = steps * tiles
    lower = max(work, a_total, b_total, initial_total, writes)
    bottleneck = max(((work, "issue"), (a_service, "A"), (b_service, "B"),
                      (initial_total, "initial"), (writes, "writeback")), key=lambda item: item[0])[1]
    # Startup/drain, loader restart between tiles and a small contention allowance
    # when both operands stream. Coefficients come from the existing MXU microbenchmarks.
    cycles = total + (13 if run.packed else 12) + 3 * (tiles - 1)
    cycles += ceil(min(a_total, b_total) / 3) if run.packed else 0
    return Cost(cycles, lower, work, a_total, b_total, initial_total, writes,
                tiles, "A-first" if columns_first else "B-first", bottleneck)


def estimate(run, shape=BASE, reuse=0, *, tune=False):
    """Score a decoded RUN; tune searches resident operand/traversal without repacking."""
    if run.geometry:
        tiles = ceil(run.rows / 4) * ceil(run.cols / 8)
        steps = tiles * (36 if run.geometry == 2 else 9 * ceil(run.k / 4))
        return Cost(steps + 13 + 3 * (tiles - 1), steps, steps, 0, 0, 0, 0,
                    tiles, "fixed spatial", "spatial path")
    # Cache by alignment, not by unrelated absolute regions or footprint.
    run = replace(run, a=run.a % 64, b=run.b % 64, c=run.c % 16,
                  initial=run.initial % 16, end=0)
    columns = (reuse == 1 if reuse else
               run.cols > 8 and (run.rows <= 4 or run.k > 128 or run.cols >= 2 * run.rows))
    cost = dense(run, shape, columns)
    if tune:
        cost = min(cost, dense(run, shape, not columns), key=lambda value: value.cycles)
    return cost
