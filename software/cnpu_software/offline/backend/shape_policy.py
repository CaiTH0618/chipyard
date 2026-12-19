"""Select a shaped MXU geometry using the work issued by the narrow and wide ports."""
from functools import lru_cache

from .contract import SHAPES


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


@lru_cache(maxsize=4096)
def select_shape(rows, cols, depth, output_bytes, initial_mode):
    """Rank the compute, seed and writeback work for a single instruction.

    Each tile uses both input ports regardless of valid lanes. The 16 B
    writeback port emits one row at a time, and adjacent tiles can overlap
    their writeback with the subsequent compute.
    """
    def score(shape):
        m, n, _ = SHAPES[shape]
        mt, nt = ceil_div(rows, m), ceil_div(cols, n)
        write = rows * (nt - 1) * ceil_div(n * output_bytes, 16)
        write += rows * ceil_div((cols - (nt - 1) * n) * output_bytes, 16)
        seed = 0
        if initial_mode:
            seed_rows = mt if initial_mode == 1 else rows
            seed_bytes = 2 if initial_mode == 1 else 4
            seed = 2 * seed_rows * ((nt - 1) * ceil_div(n * seed_bytes, 16)
                                    + ceil_div((cols - (nt - 1) * n) * seed_bytes, 16))
        return mt * nt * 7 + max(mt * nt * depth, write) + seed

    return min(range(len(SHAPES)), key=score)
