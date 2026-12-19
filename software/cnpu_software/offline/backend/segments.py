"""Compose kernel stages into independently submitted segments."""
from collections import Counter
from dataclasses import replace

from .contract import VALUES
from .program import DMA_COPY_1D, DMA_COPY_2D, ST, SHARED_BUS, WORK, Program

def partition_stages(stages, cuts):
    ends = {stage.name: i + 1 for i, stage in enumerate(stages)}
    cuts = [0, *(ends[name] for name in cuts), len(stages)]
    return [stages[a:b] for a, b in zip(cuts, cuts[1:])]


def place_activations(stages, tensors, target, external, capacity):
    """First fit using inclusive producer-to-last-consumer lifetimes."""
    ends = {name: i for i, stage in enumerate(stages) for name in stage.inputs}
    live = []
    placements = {}
    peak = 0
    lifetimes = {}
    for i, stage in enumerate(stages):
        live = [entry for entry in live if entry[2] >= i]
        temporary = stage.name + ".partial"
        names = [(stage.name, ends.get(stage.name))]
        if temporary in tensors:
            names.append((temporary, i))
        for name, last in names:
            tensor = tensors[name]
            if name in external or last is None or tensor.region != WORK:
                continue
            size = tensor.size(target)
            lifetimes[name] = i, last
            if name == stage.name and getattr(stage, "reuse_input_storage", False):
                for src in stage.inputs:
                    source = placements.get(src)
                    if source is not None and source.size(target) == size and ends[src] == i:
                        live.remove((source.offset, source.offset + size, i))
                        live.append((source.offset, source.offset + size, last))
                        placements[name] = replace(tensor, region=SHARED_BUS, offset=source.offset)
                        break
                if name in placements:
                    continue
            offset = 0
            for start, stop, _ in sorted(live):
                if offset + size <= start:
                    break
                offset = stop
            if offset + size <= capacity:
                live.append((offset, offset + size, last))
                placements[name] = replace(tensor, region=SHARED_BUS, offset=offset)
                peak = max(peak, offset + size)

    # A fused MLP can address its normalization input and FP32 scratch one
    # row at a time. Keep whole-tensor placements and use their remaining gaps.
    producer = {stage.name: stage for stage in stages}
    consumers = Counter(name for stage in stages for name in stage.inputs)
    for stage in stages:
        partial = stage.name + ".partial"
        names = [stage.name] if getattr(stage, "reuse_output_rows", False) else []
        if partial in tensors:
            names.append(partial)
            src = stage.inputs[0]
            if src in producer and producer[src].kind == "layer_norm" and consumers[src] == 1:
                names.insert(0, src)
        for name in names:
            if name in placements or name not in lifetimes:
                continue
            first, last = lifetimes[name]
            tensor = tensors[name]
            pitch = tensor.pitch(target)
            occupied = sorted((other.offset, other.offset + other.size(target))
                              if not other.shared_rows else
                              (other.shared_offset, other.shared_offset + other.shared_rows * other.pitch(target))
                              for key, other in placements.items()
                              if lifetimes[key][0] <= last and first <= lifetimes[key][1])
            offset = 0
            best_rows, best_offset = 0, 0
            for start, stop in [*occupied, (capacity, capacity)]:
                rows = min(tensor.rows, (start - offset) // pitch)
                if rows > best_rows:
                    best_rows, best_offset = rows, offset
                offset = max(offset, stop)
            if best_rows:
                placements[name] = replace(tensor, shared_rows=best_rows, shared_offset=best_offset)
                peak = max(peak, best_offset + best_rows * pitch)
    return placements, peak


def append_kernel(destination, source, posts):
    """Append a kernel before sealing, preserving its local counter epochs."""
    descriptor_base = len(destination.descriptors)
    destination.descriptors.extend(source.descriptors)
    destination.relocations.extend((descriptor_base + site, symbol, addend)
                                   for site, symbol, addend in source.relocations)
    emitted = Counter()
    for stream, words in enumerate(source.streams):
        for word in words:
            opcode, payload = word & 255, word >> 8
            if opcode == VALUES["WAIT"]:
                key = (payload & 65535, (payload >> 16) & 255)
                payload += posts[key] << 24
            elif opcode == VALUES["POST"]:
                emitted[stream, payload] += 1
            elif opcode in (DMA_COPY_1D, DMA_COPY_2D):
                payload += descriptor_base
            destination.emit(stream, opcode, payload)
    posts.update(emitted)


def compose(stages, target, weight, tensors, cores, **program_options):
    programs = [Program(target, **program_options) for _ in range(cores)]
    counters = [Counter() for _ in programs]
    for index, stage in enumerate(stages):
        tiles = stage.tiles(target, cores)
        for role, (program, posts) in enumerate(zip(programs, counters, strict=True)):
            if role < len(tiles):
                kernel = Program(target, **program_options)
                try:
                    stage.emit(kernel, weight, tensors, tensors[stage.name], tiles[role])
                except ValueError as error:
                    raise ValueError(f"{stage.name}, {cores} cores: {error}") from error
                append_kernel(program, kernel, posts)
            if index + 1 == len(stages):
                continue
            # All flows stop touching this stage's private scratch before ST publishes.
            for stream in range(4):
                if stream != ST:
                    program.post(stream, counter=7)
                    posts[stream, 7] += 1
                    program.wait(ST, stream, posts[stream, 7], counter=7)
            program.shared_event(ST, role)
            for stream in range(4):
                for producer in range(cores):
                    program.shared_event(stream, producer, target=index + 1)
    return programs
