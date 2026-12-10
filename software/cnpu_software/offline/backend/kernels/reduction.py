"""Deterministic cross-core merges from private SharedSPM partial slots."""
import struct

from ..contract import VALUES
from ..program import LD, SHARED_BUS, ST, VPU
from ..target import align


def layout(target, destination, roles, reduction):
    value_bytes = 4 if reduction == "avg" else 2
    pitch = destination.pitch(target) // 2 * value_bytes
    return pitch, pitch * roles


def merge(cores, destination, rows, reduction):
    target = cores[0].target
    wide = reduction == "avg"
    value_bytes = 4 if wide else 2
    pitch, total = layout(target, destination, len(cores), reduction)
    event = len(cores) + 1
    for role, program in enumerate(cores):
        program.shared_event(ST, event + role)

    # Only the lead core accesses this reserved private Scratchpad span.
    lead = cores[0]
    output_bytes = destination.pitch(target)
    required = align(total + output_bytes, 64)
    if required > target.spad_bytes:
        raise ValueError(f"reduction merge needs at least {required} private Scratchpad bytes")
    local = target.spad_bytes - required
    for role in range(len(cores)):
        lead.shared_event(LD, event + role, target=1)
    lead.dma(LD, SHARED_BUS, 0, local, total)
    lead.post(LD, counter=1)
    lead.wait(VPU, LD, 1, counter=1)
    panel_bytes = target.vpu_reg_bytes
    scale, = struct.unpack("<I", struct.pack("<f", 1 / rows))
    if wide:
        lead.vector(VALUES["VFILL"], 2, 1, scale, wide=True)
    for offset in range(0, pitch, panel_bytes):
        length = min(panel_bytes, pitch - offset) // value_bytes
        lead.vector(VALUES["VLD"], 0, length, local + offset, wide=wide)
        for role in range(1, len(cores)):
            lead.vector(VALUES["VLD"], 1, length, local + role * pitch + offset, wide=wide)
            lead.vector(VALUES["VADD"] if wide else VALUES["VMAX"], 0, length, 1 << 6, wide=wide)
        if wide:
            lead.vector(VALUES["VMUL"], 0, length, (2 << 6) | (1 << 14), wide=True)
            lead.vector(VALUES["VCVT"], 1, length, 1 << 6)
        lead.vector(VALUES["VST"], 1 if wide else 0, length, local + total + offset * 2 // value_bytes)
    lead.post(VPU, counter=1)
    lead.wait(ST, VPU, 1, counter=1)
    lead.dma(ST, destination.region, destination.offset, local + total, output_bytes)
