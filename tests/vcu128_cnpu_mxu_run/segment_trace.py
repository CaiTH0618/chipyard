"""Build a Quad AXI trace for the first MobileNetV2 segment and its expected output."""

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


ACCESS = struct.Struct(">BQQ")
CORES = 4
PRIVATE_SPAD = 128 * 1024
CAPACITY = 512 * 1024
SEGMENT = "features_2_conv_2"
HBM_BEAT = 32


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


def make_trace(package, data, destination, physical):
    adapter = MODELS["mobilenet_v2"]
    manifest = adapter.read_manifest(data)
    bundle, binaries, _, limits, _ = load_bundle(
        package, model="mobilenet_v2", source=data, expected_target=physical)
    if limits.private_spad_bytes_per_core != PRIVATE_SPAD:
        raise ValueError("benchmark requires a 128 KiB private Scratchpad budget per core")
    target = limits.effective_target(physical)
    mmio = target.mmio_base
    core_base = mmio + REG["CORE_WINDOW_BASE"]
    context = core_base + CORES * REG["CORE_WINDOW_STRIDE"]
    tensors = bundle["tensors"]
    sample = export.read_sample(data, manifest, "inputs", 0)
    packed_input = export.pack_sample(sample, tensors[bundle["input"]])
    logits = tensors[bundle["output"]]
    # Poison HBM work and output, as in the model-wide interpreter validation.
    work = bytearray(b"\x00\x7e" * (bundle["work_bytes"] // 2))
    output = bytearray(b"\x00\x7e" * (logits["rows"] * logits["pitch"] // 2))
    regions = (binaries["weights.bin"], packed_input, work, output)
    machine = Interpreter(target, regions)
    bindings = load_bindings(machine, binaries["programs.bin"], binaries["relocations.bin"],
                             bundle["images"], bundle["bindings"])
    segment = bundle["segments"][0]
    if bundle["segment_layout"] != "resident" or segment["name"] != SEGMENT:
        raise ValueError(f"benchmark requires the resident long segment {SEGMENT}")
    variant = choose_variant(segment, CORES, CAPACITY)
    if len(variant["roles"]) != CORES:
        raise ValueError("benchmark requires all four cores in the first segment")
    group, shared = bind_variant(machine, bindings, variant, range(CORES),
                                 Lease(target.shared_spm_base, CAPACITY))

    # Only preload HBM intervals actually reachable from this segment's DMA descriptors.
    # Simulation preloads are separate from the AXI trace and the timed interval.
    spans = [[] for _ in regions]
    for program in machine.group_members(group, shared).values():
        for region, bus, _, size, rows, _, pitch in program.copies.values():
            if region != SHARED_BUS:
                spans[region].extend((bus + row * pitch, bus + row * pitch + size)
                                     for row in range(rows))

    core_mask = (1 << CORES) - 1
    with destination.open("wb") as stream, destination.with_suffix(".hbm").open("wb") as hbm:
        def csr(address, value, flags=0x08):
            stream.write(ACCESS.pack(flags | 2, address, value))

        def ctx(name, value, flags=0x08):
            csr(context + REG[name], value, flags)

        def check_words(address, values):
            if address % 8 or len(values) % 8:
                raise ValueError("unaligned AXI data transfer")
            for offset, (value,) in enumerate(struct.iter_unpack("<Q", values)):
                stream.write(ACCESS.pack(3, address + offset * 8, value))

        def preload(address, values):
            if address % HBM_BEAT or len(values) % HBM_BEAT:
                raise ValueError("unaligned HBM preload")
            start = (address - target.hbm_base) // HBM_BEAT
            for offset in range(0, len(values), HBM_BEAT):
                index = start + offset // HBM_BEAT
                hbm.write(struct.pack(">I", index))
                hbm.write(values[offset:offset + HBM_BEAT][::-1])

        def set_program(address, image):
            nonlocal next_program
            cursor = next_program
            preload(cursor, bytes(image) + bytes(-len(image) % HBM_BEAT))
            next_program = (cursor + len(image) + 63) & -64
            return address, cursor, len(image)

        for region, base, intervals in zip(regions, machine.bases, spans, strict=True):
            for first, last in merge_spans(intervals):
                preload(base + first, bytes(memoryview(region)[first:last]))

        next_program = (machine.bases[-1] + len(output) + 63) & -64
        programs = [set_program(core_base + core * REG["CORE_WINDOW_STRIDE"] + REG["JOB_BASE_LO_OFFSET"],
                                bindings[role["binding"]].image)
                    for core, role in enumerate(variant["roles"])]
        if shared is not None:
            programs.append(set_program(context + REG["CTX_DMA_BASE_LO"], bindings[variant["shared_binding"]].image))

        csr(mmio + REG["CONTRACT_LO_OFFSET"], target.contract_tag & 0xffffffff, flags=0)
        csr(mmio + REG["CONTRACT_HI_OFFSET"], target.contract_tag >> 32, flags=0)
        ctx("CTX_LEASE_MASK_BASE", core_mask)
        ctx("CTX_SPM_OFFSET", 0)
        ctx("CTX_SPM_BYTES", CAPACITY)
        ctx("CTX_EVENT_BASE", 0)
        ctx("CTX_EVENT_COUNT", variant["event_count"])
        ctx("CTX_COMMAND", REG["CTX_COMMIT_LEASE"])
        ctx("CTX_RESULT", 0, flags=0)
        for address, cursor, size in programs:
            csr(address, cursor & 0xffffffff)
            csr(address + 4, cursor >> 32)
            csr(address + 8, size)
        ctx("CTX_RUN_MASK_BASE", core_mask)
        ctx("CTX_TOKEN", 1)
        ctx("CTX_COMMAND", REG["JOB_START"], flags=0x28)
        ctx("CTX_STATUS", REG["JOB_DONE"], flags=0x50)
        ctx("CTX_ACTIVE_TOKEN", 1, flags=0)
        ctx("CTX_FAULT_CAUSE", 0, flags=0)

        machine.execute_group(group, shared=shared)
        tensor = tensors[segment["output"]]
        packed = memoryview(regions[tensor["region"]])[tensor["offset"]:]
        result = np.ndarray((tensor["rows"], tensor["cols"]), dtype="<f2",
                            buffer=packed, strides=(tensor["pitch"], 2))
        if not np.isfinite(result).all():
            raise ValueError("interpreter did not produce a finite segment output")
        # Check every output element. The selected segment has an 8-byte-aligned row payload.
        for row in range(tensor["rows"]):
            first = row * tensor["pitch"]
            address = machine.bases[tensor["region"]] + tensor["offset"] + first
            check_words(address, packed[first:first + 2 * tensor["cols"]])
        ctx("CTX_COMMAND", REG["JOB_ACK"])
        ctx("CTX_STATUS", REG["JOB_IDLE"], flags=0)
        stream.write(ACCESS.pack(0x80, 0, 0))
    destination.with_suffix(".fp16").write_bytes(result.tobytes())
    print(f"{segment['name']}: {result.size} FP16 elements, "
          f"sha256={hashlib.sha256(result.tobytes()).hexdigest()}, "
          f"trace bytes={destination.stat().st_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    make_trace(args.package, args.data, args.trace, Target.load(args.target))
