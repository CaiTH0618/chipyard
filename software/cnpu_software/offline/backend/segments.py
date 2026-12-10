"""Compose kernel stages into independently submitted segments."""
from collections import Counter
from dataclasses import replace

from .contract import VALUES
from .program import DMA_COPY_1D, DMA_COPY_2D, ST, SHARED_BUS, WORK, Program

CUTS = {
    "pointnet": ("bmm", "bmm_1", "amax_2"),
    "mobilenet_v2": ("features_2_conv_2", "add_2", "add_7"),
}


def partition_stages(model, stages):
    ends = {stage.name: i + 1 for i, stage in enumerate(stages)}
    cuts = [0, *(ends[name] for name in CUTS[model]), len(stages)]
    return [stages[a:b] for a, b in zip(cuts, cuts[1:])]


def place_activations(stages, tensors, target, external, capacity):
    """First fit using inclusive producer-to-last-consumer lifetimes."""
    ends = {name: i for i, stage in enumerate(stages) for name in stage.inputs}
    live = []
    placements = {}
    peak = 0
    for i, stage in enumerate(stages):
        name = stage.name
        tensor = tensors[name]
        if name in external or name not in ends or tensor.region != WORK:
            continue
        size = tensor.size(target)
        live = [entry for entry in live if entry[2] >= i]
        offset = 0
        for start, stop, _ in sorted(live):
            if offset + size <= start:
                break
            offset = stop
        if offset + size <= capacity:
            live.append((offset, offset + size, ends[name]))
            placements[name] = replace(tensor, region=SHARED_BUS, offset=offset)
            peak = max(peak, offset + size)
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


def compose(stages, target, weight, tensors, cores):
    programs = [Program(target) for _ in range(cores)]
    counters = [Counter() for _ in programs]
    for index, stage in enumerate(stages):
        tiles = stage.tiles(target, cores)
        for role, (program, posts) in enumerate(zip(programs, counters, strict=True)):
            if role < len(tiles):
                kernel = Program(target)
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
