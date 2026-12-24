"""Build a Quad AXI trace for compiled model segments and their expected output."""

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np

from offline.backend.binder import Lease
from offline.backend.contract import VALUES as REG
from offline.backend.program import SHARED_BUS
from offline.backend.target import Target
from offline.bundle import load_bundle
from offline.check import bind_variant, choose_variant, load_bindings
from offline.models import MODELS, export
from offline.sim.interpreter import Interpreter
from online.host.wire import require_quad_runtime


ACCESS = struct.Struct(">BQQ")
CORES = 4
CAPACITY = 512 * 1024
SEGMENT = "features_2_conv_2"
HBM_BEAT = 32
PRELOAD_BYTES = 2 << 30


def merge_spans(spans):
    end = 0
    start = 0
    for left, right in sorted(spans):
        if left > end:
            if end:
                yield start, end
            start = left
        end = max(end, right)
    if end:
        yield start, end


def make_trace(package, data, destination, physical, model="mobilenet_v2", segment_index=0,
               cores=CORES, capacity=CAPACITY, *, segment_count=1, sample_index=0, separate=False):
    require_quad_runtime(physical)
    adapter = MODELS[model]
    manifest = adapter.read_manifest(data)
    bundle, binaries, _, limits, _ = load_bundle(
        package, model=model, source=data, expected_target=physical)
    target = limits.effective_target(physical)
    tensors = bundle["tensors"]
    sample = export.read_sample(data, manifest, "inputs", sample_index)
    if cache := bundle.get("kv_cache"):
        if cache["prefix"]:
            raise ValueError("segment replay requires an initial Llama window")
        sample = sample[:2 * cache["append"] * tensors[bundle["input"]]["cols"]]
    packed_input = export.pack_input(adapter, sample, tensors[bundle["input"]])
    logits = tensors[bundle["output"]]
    # Poison HBM work and output, as in the model-wide interpreter validation.
    work = bytearray(b"\x00\x7e" * (bundle["work_bytes"] // 2))
    output = bytearray(b"\x00\x7e" * (logits["rows"] * logits["pitch"] // 2))
    regions = (binaries["weights.bin"], packed_input, work, output)
    machine = Interpreter(target, regions)
    bindings = load_bindings(machine, binaries["programs.bin"], binaries["relocations.bin"],
                             bundle["images"], bundle["bindings"])
    stages = bundle["segments"]
    if not 0 <= segment_index < len(stages):
        raise ValueError("invalid model segment index")
    end = len(stages) if segment_count is None else segment_index + segment_count
    if not segment_index < end <= len(stages):
        raise ValueError("invalid model segment range")
    if bundle["segment_layout"] not in ("resident", "hbm"):
        raise ValueError("segment replay requires a resident or HBM-layout model package")
    if model == "mobilenet_v2" and end == 1 and not bundle.get("service_subgraphs") and stages[0]["name"] != SEGMENT:
        raise ValueError(f"unexpected MobileNetV2 first segment, expected {SEGMENT}")
    lease = Lease(target.shared_spm_base, capacity) if capacity else None

    for earlier in stages[:segment_index]:
        earlier_variant = choose_variant(earlier, cores, capacity)
        earlier_group, earlier_shared = bind_variant(machine, bindings, earlier_variant, range(cores), lease)
        machine.execute_group(earlier_group, shared=earlier_shared)

    jobs = []
    for segment in stages[segment_index:end]:
        variant = choose_variant(segment, cores, capacity)
        group, shared = bind_variant(machine, bindings, variant, range(cores), lease)
        images = {core: bytes(bindings[role["binding"]].image) for core, role in enumerate(variant["roles"])}
        if shared is not None:
            images["shared"] = bytes(bindings[variant["shared_binding"]].image)
        jobs.append((group, shared, images, variant["event_count"]))
    if separate:
        destination.mkdir(parents=True, exist_ok=True)
        for index, job in enumerate(jobs, segment_index):
            stage = stages[index]
            trace = destination / f"{index:02d}-{stage['name']}.bin"
            write_trace_jobs(trace, machine, [job], tensors[stage["output"]], stage["name"], capacity)
    else:
        last = stages[end - 1]
        write_trace_jobs(destination, machine, jobs, tensors[last["output"]], last["name"], capacity)


def write_trace(destination, machine, group, shared, images, tensor, name, capacity, events, *, capture=False):
    write_trace_jobs(destination, machine, [(group, shared, images, events)], tensor, name, capacity,
                     capture=capture)


def write_trace_jobs(destination, machine, jobs, tensor, name, capacity, *, capture=False):
    target = machine.target
    regions = machine.regions
    mmio = target.mmio_base
    core_base = mmio + REG["CORE_WINDOW_BASE"]
    context = core_base + target.cores * REG["CORE_WINDOW_STRIDE"]
    # Preload only the HBM intervals reachable by the replayed jobs. The jobs
    # share this memory, so an intermediate result is produced by RTL once.
    # Simulation preloads are separate from the AXI trace and the timed interval.
    spans = [[] for _ in regions]
    for group, shared, _, _ in jobs:
        for program in machine.group_members(group, shared).values():
            for region, bus, _, size, rows, _, pitch in program.copies.values():
                if region == SHARED_BUS:
                    continue
                if rows == 1 or pitch == size:
                    spans[region].append((bus, bus + size * rows))
                else:
                    spans[region].extend((bus + row * pitch, bus + row * pitch + size)
                                         for row in range(rows))

    with destination.open("wb") as stream, destination.with_suffix(".hbm").open("wb") as hbm:
        def csr(address, value, flags=0x08):
            stream.write(ACCESS.pack(flags | 2, address, value))

        def ctx(register, value, flags=0x08):
            csr(context + REG[register], value, flags)

        def check_words(address, values):
            if address % 8 or len(values) % 8:
                raise ValueError("unaligned AXI data transfer")
            for offset, (value,) in enumerate(struct.iter_unpack("<Q", values)):
                stream.write(ACCESS.pack(7 if capture else 3, address + offset * 8, value))

        def preload(address, values):
            if address % HBM_BEAT or len(values) % HBM_BEAT:
                raise ValueError("unaligned HBM preload")
            start = (address - target.hbm_base) // HBM_BEAT
            if start < 0 or start + len(values) // HBM_BEAT > PRELOAD_BYTES // HBM_BEAT:
                raise ValueError("Quad preload is limited to the first 2 GiB of HBM")
            # Vectorize the sparse preload file encoding for large model weights.
            for offset in range(0, len(values), 1 << 20):
                data = np.frombuffer(values[offset:offset + (1 << 20)], "u1").reshape(-1, HBM_BEAT)
                records = np.empty(len(data), dtype=[("index", ">u4"), ("beat", "u1", HBM_BEAT)])
                index = start + offset // HBM_BEAT
                records["index"] = np.arange(index, index + len(data), dtype="u4")
                records["beat"] = data[:, ::-1]
                hbm.write(records.tobytes())

        def set_program(address, image):
            nonlocal next_program
            cursor = next_program
            preload(cursor, bytes(image) + bytes(-len(image) % HBM_BEAT))
            next_program = (cursor + len(image) + 63) & -64
            return address, cursor, len(image)

        for region, base, intervals in zip(regions, machine.bases, spans, strict=True):
            for first, last in merge_spans(intervals):
                preload(base + first, region[first:last])

        next_program = (machine.bases[-1] + len(regions[-1]) + 63) & -64
        csr(mmio + REG["CONTRACT_LO_OFFSET"], target.contract_tag & 0xffffffff, flags=0)
        csr(mmio + REG["CONTRACT_HI_OFFSET"], target.contract_tag >> 32, flags=0)
        for token, (group, shared, images, events) in enumerate(jobs, 1):
            programs = [set_program(core_base + core * REG["CORE_WINDOW_STRIDE"] + REG["JOB_BASE_LO_OFFSET"],
                                    images[core]) for core in group]
            if shared is not None:
                programs.append(set_program(context + REG["CTX_DMA_BASE_LO"], images["shared"]))
            else:
                ctx("CTX_DMA_BYTES", 0)
            core_mask = sum(1 << core for core in group)
            ctx("CTX_LEASE_MASK_BASE", core_mask)
            ctx("CTX_SPM_OFFSET", 0)
            ctx("CTX_SPM_BYTES", capacity)
            ctx("CTX_EVENT_BASE", 0)
            ctx("CTX_EVENT_COUNT", events)
            ctx("CTX_COMMAND", REG["CTX_COMMIT_LEASE"])
            ctx("CTX_RESULT", 0, flags=0)
            for address, cursor, size in programs:
                csr(address, cursor & 0xffffffff)
                csr(address + 4, cursor >> 32)
                csr(address + 8, size)
            ctx("CTX_RUN_MASK_BASE", core_mask)
            ctx("CTX_TOKEN", token)
            ctx("CTX_COMMAND", REG["JOB_START"], flags=0x28)
            ctx("CTX_STATUS", REG["JOB_DONE"], flags=0x50)
            ctx("CTX_ACTIVE_TOKEN", token, flags=0)
            ctx("CTX_FAULT_CAUSE", 0, flags=0)
            ctx("CTX_COMMAND", REG["JOB_ACK"])
            ctx("CTX_STATUS", REG["JOB_IDLE"], flags=0)
            machine.execute_group(group, shared=shared)

        packed = memoryview(regions[tensor["region"]])[tensor["offset"]:]
        result = np.ndarray((tensor["rows"], tensor["cols"]), dtype="<f2",
                            buffer=packed, strides=(tensor["pitch"], 2))
        if not np.isfinite(result).all():
            raise ValueError("interpreter did not produce a finite segment output")
        # Check the row including the final AXI word when the tensor has a tail.
        for row in range(tensor["rows"]):
            first = row * tensor["pitch"]
            address = machine.bases[tensor["region"]] + tensor["offset"] + first
            check_words(address, packed[first:first + ((2 * tensor["cols"] + 7) & ~7)])
        stream.write(ACCESS.pack(0x80, 0, 0))
    destination.with_suffix(".fp16").write_bytes(result.tobytes())
    print(f"{name}: {result.size} FP16 elements, "
          f"sha256={hashlib.sha256(result.tobytes()).hexdigest()}, "
          f"trace bytes={destination.stat().st_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default="mobilenet_v2")
    parser.add_argument("--segment-index", type=int, default=0)
    span = parser.add_mutually_exclusive_group()
    span.add_argument("--segment-count", type=int, default=1)
    span.add_argument("--all-segments", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--separate", action="store_true",
                        help="use trace as a directory and preload each stage from its interpreted prefix")
    parser.add_argument("--cores", type=int, choices=range(1, CORES + 1), default=CORES)
    parser.add_argument("--shared-kib", type=int, default=CAPACITY // 1024)
    args = parser.parse_args()
    make_trace(args.package, args.data, args.trace, Target.load(args.target), args.model, args.segment_index,
               args.cores, args.shared_kib * 1024,
               segment_count=None if args.all_segments else args.segment_count, sample_index=args.sample,
               separate=args.separate)
