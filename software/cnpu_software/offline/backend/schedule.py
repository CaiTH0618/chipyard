"""Build independent SharedSPM rings for staged DMA transfers."""
from collections import Counter

from .program import DMA_DIM, LD, SHARED_BUS, ST, Program
from .tiling import ring_waves


def prefer_shared(cores, dst, *, postprocess):
    """Stage kernels with substantial repeated input, preserving cheap direct paths."""
    if postprocess == "add" or dst.rows == 1 and postprocess not in ("relu_max", "relu_avg"):
        return False
    if dst.rows > 1 and dst.cols <= 64:
        return False
    if any(not core.staged_loads for core in cores):
        return False
    counts = Counter(item[1:] for core in cores for item in core.resident_loads.values())
    reusable = sum((count - 1) * size * rows
                   for (_, _, size, rows, _), count in counts.items())
    return reusable >= 128 * 1024


def lower_ring(cores, shared, direction, capacity, depth, base, event, pins=None):
    inputs = direction == LD
    accesses = [list((core.staged_loads if inputs else core.staged_stores).items()) for core in cores]
    beat = shared.target.shared_spm_beat
    waves, stride, peak = ring_waves(accesses, capacity, depth, beat)
    replacements = [{} for _ in cores]
    tickets = [0] * len(cores)
    history = []
    for wave, (offsets, participants) in enumerate(waves, 1):
        slot = base + (wave - 1) % depth * stride
        if inputs and wave > depth:
            for role, ticket in history[wave - depth - 1].items():
                shared.shared_event(LD, event + role + 1, target=ticket)
        for role in participants:
            tickets[role] += 1
            if not inputs:
                shared.shared_event(ST, event + role + 1, target=tickets[role])
        history.append({role: tickets[role] for role in participants})
        if not inputs and sum(map(len, participants.values())) != len(offsets):
            raise ValueError("duplicate SharedSPM output DMA footprint")
        for (region, bus, size, rows, pitch), local in offsets.items():
            shared.dma(direction, region, bus, slot + local, size, rows=rows,
                       local_pitch=size, bus_pitch=pitch)
        shared.shared_event(direction, event)
        for role, transfers in participants.items():
            for index, (pc, data) in enumerate(transfers):
                offset, _, _, size, rows, _ = data
                replacements[role][pc] = (wave, index == 0, index + 1 == len(transfers),
                                          offset, slot + offsets[data[1:]], size, rows)

    for role, core in enumerate(cores):
        instructions, core.streams[direction] = core.streams[direction], []
        old_events = {pc: symbol for (stream, pc), symbol in core.events.items() if stream == direction}
        core.events = {site: symbol for site, symbol in core.events.items() if site[0] != direction}
        patches = {}
        pinned_ready = 0
        pinned_reads = core.resident_loads if pins else {}
        for pc, word in enumerate(instructions):
            if pc in pinned_reads and pinned_reads[pc][1:] in pins[0]:
                offset, _, _, size, rows, _ = pinned_reads[pc]
                ticket, local = pins[0][pinned_reads[pc][1:]]
                if ticket > pinned_ready:
                    core.shared_event(direction, pins[1], target=ticket)
                    pinned_ready = ticket
                patches[offset] = (SHARED_BUS, local)
                if rows > 1:
                    pack_local_pitch(core, offset, rows, size, beat)
                core.streams[direction].append(word)
                continue
            if pc not in replacements[role]:
                if pc in old_events:
                    core.events[direction, len(core.streams[direction])] = old_events[pc]
                core.streams[direction].append(word)
                continue
            wave, first, last, offset, local, size, rows = replacements[role][pc]
            if first and (inputs or wave > depth):
                core.shared_event(direction, event, target=wave if inputs else wave - depth)
            patches[offset] = (SHARED_BUS, local)
            if rows > 1:
                pack_local_pitch(core, offset, rows, size, beat)
            core.streams[direction].append(word)
            if last:
                core.shared_event(direction, event + role + 1)
        core.relocations = [(site, *patches.get(site, (region, addend)))
                            for site, region, addend in core.relocations]
    return peak


def pack_local_pitch(core, offset, rows, size, beat):
    descriptor = offset + 16
    _, scratch_pitch, _ = DMA_DIM.unpack_from(core.descriptors, descriptor)
    DMA_DIM.pack_into(core.descriptors, descriptor, rows, scratch_pitch, size // beat)


def load_residents(cores, shared, capacity, depth, base, event):
    candidates = Counter(item[1:] for core in cores for item in core.resident_loads.values())
    ring_min = depth * max(size * rows for core in cores
                           for _, _, _, size, rows, _ in core.staged_loads.values())
    budget = min(capacity // 2, capacity - ring_min)
    cursor = 0
    pinned = {}
    for footprint, consumers in candidates.items():
        region, bus, size, rows, pitch = footprint
        length = size * rows
        if consumers < 2 or cursor + length > budget:
            continue
        pinned[footprint] = len(pinned) + 1, base + cursor
        shared.dma(LD, region, bus, base + cursor, size, rows=rows, local_pitch=size, bus_pitch=pitch)
        shared.shared_event(LD, event)
        cursor += length
    return pinned, cursor


def stage_inputs(cores, capacity, *, depth=1, reserved=0, resident_event=None):
    if not cores or any(not core.staged_loads for core in cores):
        raise ValueError("shared schedules require a staged load per participating core")
    shared = Program(cores[0].target, shared=True)
    pinned, resident = {}, 0
    if resident_event is not None:
        pinned, resident = load_residents(cores, shared, capacity - reserved, depth, reserved, resident_event)
    shared.resident_bytes = resident
    base = reserved + resident
    peak = lower_ring(cores, shared, LD, capacity - base, depth, base, 0,
                      pins=(pinned, resident_event) if pinned else None)
    return shared, base + peak


def stage_io(cores, capacity, *, depth=2):
    """Stage both directions with disjoint ring memory and event namespaces."""
    beat = cores[0].target.shared_spm_beat
    input_budget = capacity // (2 * beat) * beat
    shared, input_peak = stage_inputs(cores, input_budget, depth=depth)
    output_peak = lower_ring(cores, shared, ST, capacity - input_peak, depth, input_peak, len(cores) + 1)
    return shared, input_peak + output_peak
