"""Add per-segment memory-controller measurements to an existing Quad AXI trace."""

import argparse
from pathlib import Path

from segment_trace import ACCESS


MEM_BW_BASE = 0x10068000  # WithMemBWController in the Quad configuration
MEM_BW_ID = 0x4D425731
MAX_RATE = 64_000
COUNTERS = ("cycles", "read_bytes", "write_bytes", "read_limited", "write_limited")
COUNTER_ADDRESSES = tuple(MEM_BW_BASE + 16 + index * 8 for index in range(len(COUNTERS)))


def instrument(trace, rate):
    """Use milli-bytes per memory cycle. Rate zero measures with the limiter bypassed."""
    if not 0 <= rate <= MAX_RATE:
        raise ValueError(f"HBM rate must be in [0, {MAX_RATE}]")
    active = False
    count = 0
    yield ACCESS.pack(2, MEM_BW_BASE, MEM_BW_ID)
    yield ACCESS.pack(2, MEM_BW_BASE + 4, MAX_RATE)
    for flags, address, value in ACCESS.iter_unpack(trace):
        if flags & 0x20:
            if active:
                raise ValueError("nested timed segment")
            yield ACCESS.pack(0x0A, MEM_BW_BASE + 8, rate)
            yield ACCESS.pack(2, MEM_BW_BASE + 8, rate)
            active = True
        yield ACCESS.pack(flags, address, value)
        if flags & 0x40:
            if not active:
                raise ValueError("timed segment has no START")
            yield ACCESS.pack(0x0A, MEM_BW_BASE + 12, 1)
            for counter in COUNTER_ADDRESSES:
                yield ACCESS.pack(7, counter, 0)
            active = False
            count += 1
    if active or not count:
        raise ValueError("expected one or more complete timed segments")


def split_reads(words):
    """Separate timed memory snapshots from tensor reads in driver output."""
    outputs = []
    memory = []
    for address, value in words:
        if address not in COUNTER_ADDRESSES:
            outputs.append((address, value))
            continue
        index = len(memory) % len(COUNTERS)
        if address != COUNTER_ADDRESSES[index]:
            raise ValueError("incomplete or unordered memory snapshot")
        memory.append(value)
    if len(memory) % len(COUNTERS):
        raise ValueError("incomplete memory snapshot")
    return outputs, [dict(zip(COUNTERS, memory[first:first + len(COUNTERS)], strict=True))
                     for first in range(0, len(memory), len(COUNTERS))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rate", type=int, required=True, help="milli-bytes per memory cycle, zero bypasses")
    args = parser.parse_args()
    records = b"".join(instrument(args.trace.read_bytes(), args.rate))
    args.output.write_bytes(records)


if __name__ == "__main__":
    main()
