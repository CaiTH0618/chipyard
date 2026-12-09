"""Count bound traffic and compute a contention-free weighted instruction critical path."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .backend.binder import Lease
from .backend.program import LD, MXU, SHARED_BUS, ST, VPU, WEIGHTS
from .backend.resources import Limits, MIB, mib_bytes
from .backend.target import Target
from .check import bind_variant, choose_variant, load_bindings
from .sim.interpreter import Interpreter


def measure(target, programs, sizes, *, weights=None):
    flow_map = {(member, stream): instructions for member, program in programs.items()
                for stream, instructions in enumerate(program.streams) if instructions}
    pcs = dict.fromkeys(flow_map, 0)
    time = dict.fromkeys(flow_map, 0)
    published = {}
    result = Counter(program_bytes=sum(sizes),
                     dma_descriptors=sum(len(program.copies) for program in programs.values()))
    dma_beat = target.dma_beat
    while flow_map:
        progressed = False
        for flow, instructions in list(flow_map.items()):
            member, stream = flow
            pc = pcs[flow]
            if pc == len(instructions):
                del flow_map[flow]
                progressed = True
                continue
            opcode, payload = instructions[pc]
            duration = 1
            if opcode in (0x10, 0x11):
                count = payload >> 24
                key = (member, payload & 65535, payload >> 16 & 255) if opcode == 0x10 else (payload & 65535,)
                releases = published.get(key, ())
                if count > len(releases):
                    continue
                if count:
                    time[flow] = max(time[flow], releases[count - 1])
            elif opcode in (0x18, 0x19):
                key = (member, stream, payload) if opcode == 0x18 else (payload,)
                published.setdefault(key, []).append(time[flow] + duration)
            elif opcode in (0x20, 0x21):
                program = programs[member]
                region, bus, _, size, rows, _, pitch = program.copies[stream, opcode, payload]
                transferred = size * rows
                if region != SHARED_BUS:
                    result["hbm_read" if stream == LD else "hbm_write"] += transferred
                if (weights is not None and stream == LD and region == WEIGHTS
                        and all(weights.count(0, start, start + size) == size
                                for start in (bus + row * pitch for row in range(rows)))):
                    result["zero_dma_bytes"] += transferred
                    result["zero_dma_descriptors"] += 1
                if region == SHARED_BUS or program.shared:
                    shared_read = (stream == ST) if program.shared else (stream == LD)
                    result["shared_read" if shared_read else "shared_write"] += transferred
                duration = 4 + rows + transferred // dma_beat
            elif stream == MXU:
                if opcode == 0x40:
                    k, block = payload >> 40, target.mxu_shape[2]
                    duration = (k + block - 1) // block + 2
                elif opcode in (0x30, 0x50):
                    duration = target.mxu_shape[0]
            elif stream == VPU:
                length, wide = payload >> 6 & 65535, payload >> 22 & 1
                duration = 1 + (length * (4 if wide else 2) + 31) // 32
            if opcode in (0x11, 0x19):
                result["global_sync"] += 1
            time[flow] += duration
            pcs[flow] += 1
            progressed = True
        if not progressed:
            raise ValueError("instruction timing dependencies did not resolve")
    result["critical_path"] = max(time.values(), default=0)
    return result


COLUMNS = ("hbm_read", "hbm_write", "shared_read", "shared_write", "dma_descriptors",
           "program_bytes", "global_sync", "critical_path", "zero_dma_bytes", "zero_dma_descriptors")


def analyze(package, configs, names, spatial):
    bundle = json.loads((package / "bundle.json").read_text())
    target = Limits.from_bundle(bundle).effective_target(Target.from_record(bundle["target"]))
    tensors = bundle["tensors"]

    def size(name):
        tensor = tensors[bundle[name]]
        return tensor["rows"] * tensor["pitch"]

    weights = (package / "weights.bin").read_bytes()
    machine = Interpreter(target, (weights, bytes(size("input")),
                                   bytearray(bundle["work_bytes"]), bytearray(size("output"))))
    bindings = load_bindings(machine, (package / "programs.bin").read_bytes(),
                             (package / "relocations.bin").read_bytes(), bundle["images"], bundle["bindings"])
    for cores, capacity in configs:
        total = Counter()
        for segment in bundle["segments"]:
            variant = choose_variant(segment, cores, capacity, spatial)
            lease = Lease(target.shared_spm_base, capacity) if capacity else None
            programs, shared = bind_variant(machine, bindings, variant, range(cores), lease)
            indexes = [role["binding"] for role in variant["roles"]]
            if shared is not None:
                programs["shared"] = shared
                indexes.append(variant["shared_binding"])
            try:
                stats = measure(target, programs, [len(bindings[i].image) for i in indexes], weights=weights)
            except ValueError as error:
                raise ValueError(f"{segment['name']}: {error}") from error
            total.update(stats)
            if segment["name"] in names:
                yield cores, capacity / MIB, segment["name"], stats
        yield cores, capacity / MIB, "model", total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--resources", nargs="+", default=None)
    parser.add_argument("--segments", nargs="*", default=[])
    parser.add_argument("--spatial-reduction", action="store_true")
    args = parser.parse_args()
    limits = Limits.from_bundle(json.loads((args.package / "bundle.json").read_text()))
    configs = ([(int(core), mib_bytes(size)) for core, size in (case.split(":") for case in args.resources)]
               if args.resources else [(1, 0), (4, 0), (4, max(limits.shared_spm_lease_sizes_bytes))])
    print("cores\tMiB\tsegment\t" + "\t".join(COLUMNS), flush=True)
    for cores, mib, segment, counts in analyze(args.package, configs, args.segments, args.spatial_reduction):
        print(cores, f"{mib:g}", segment, *(counts[name] for name in COLUMNS), sep="\t", flush=True)


if __name__ == "__main__":
    main()
