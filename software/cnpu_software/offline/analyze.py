"""Count bound traffic and compute a contention-free weighted instruction critical path."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .backend.binder import Lease
from .backend.contract import VALUES
from .backend.mxu_run import decode_run, write_config
from .backend.program import DMA_COPY_1D, DMA_COPY_2D, LD, MXU, SHARED_BUS, ST, VPU, WEIGHTS
from .backend.resources import MIB, mib_bytes
from .backend.target import Target, align
from .bundle import load_bundle
from .check import bind_variant, choose_variant, load_bindings
from .sim.interpreter import Interpreter


def overlap(left, right):
    """Intersect two ordered lists of nonoverlapping time intervals."""
    total = i = j = 0
    while i < len(left) and j < len(right):
        start, end = left[i]
        other_start, other_end = right[j]
        total += max(0, min(end, other_end) - max(start, other_start))
        if end <= other_end:
            i += 1
        else:
            j += 1
    return total


def measure(target, programs, sizes, *, weights=None):
    flow_map = {(member, stream): instructions for member, program in programs.items()
                for stream, instructions in enumerate(program.streams) if instructions}
    pcs = dict.fromkeys(flow_map, 0)
    time = dict.fromkeys(flow_map, 0)
    published = {}
    activity = defaultdict(list)
    configs = {flow: [0] * (VALUES["MXU_CFG_LAST"] + 1) for flow in flow_map if flow[1] == MXU}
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
            if opcode in (VALUES["WAIT"], VALUES["WAIT_SHARED"]):
                count = payload >> 24
                key = (member, payload & 65535, payload >> 16 & 255) if opcode == VALUES["WAIT"] else (payload & 65535,)
                releases = published.get(key, ())
                if count > len(releases):
                    continue
                if count:
                    time[flow] = max(time[flow], releases[count - 1])
            elif opcode in (VALUES["POST"], VALUES["POST_SHARED"]):
                key = (member, stream, payload) if opcode == VALUES["POST"] else (payload,)
                published.setdefault(key, []).append(time[flow] + duration)
            elif opcode in (DMA_COPY_1D, DMA_COPY_2D):
                program = programs[member]
                region, bus, _, size, rows, _, pitch = program.copies[stream, opcode, payload]
                transferred = size * rows
                if region != SHARED_BUS:
                    result["hbm_read" if stream == LD else "hbm_write"] += transferred
                if (weights is not None and stream == LD and region == WEIGHTS
                        and all(weights[start:start + size].count(0) == size
                                for start in (bus + row * pitch for row in range(rows)))):
                    result["zero_dma_bytes"] += transferred
                    result["zero_dma_descriptors"] += 1
                if region == SHARED_BUS or program.shared:
                    shared_read = (stream == ST) if program.shared else (stream == LD)
                    result["shared_read" if shared_read else "shared_write"] += transferred
                duration = 4 + rows + transferred // dma_beat
                if stream == LD and not program.shared:
                    activity[member, LD].append((time[flow], time[flow] + duration))
            elif stream == MXU:
                m, n, block = target.mxu_shape
                if opcode == VALUES["MXU_CFG"]:
                    write_config(configs[flow], payload & 255, payload >> 8)
                    result["mxu_cfg"] += 1
                elif opcode == VALUES["MXU_RUN"]:
                    run = decode_run(target, configs[flow], payload)
                    result["mxu_run"] += 1
                    taps = 9 if run.geometry else 1
                    result["mxu_run_macs"] += run.rows * run.cols * run.k * taps
                    tiles = align(run.rows, m) // m * (align(run.cols, n) // n)
                    steps = tiles * (align(run.k, block) // block) * taps
                    kind = ("matmul", "conv", "depthwise")[run.geometry]
                    result[f"mxu_{kind}_runs"] += 1
                    result[f"mxu_{kind}_steps"] += steps
                    duration = steps + 2
                    activity[member, MXU].append((time[flow], time[flow] + duration))
            elif stream == VPU:
                length, wide = payload >> 6 & 65535, payload >> 22 & 1
                duration = 1 + (length * (4 if wide else 2) + 31) // 32
            if opcode in (VALUES["WAIT_SHARED"], VALUES["POST_SHARED"]):
                result["global_sync"] += 1
            time[flow] += duration
            pcs[flow] += 1
            progressed = True
        if not progressed:
            raise ValueError("instruction timing dependencies did not resolve")
    result["critical_path"] = max(time.values(), default=0)
    for member in programs:
        loads, runs = activity[member, LD], activity[member, MXU]
        result["load_time"] += sum(end - start for start, end in loads)
        result["mxu_time"] += sum(end - start for start, end in runs)
        result["load_mxu_overlap"] += overlap(loads, runs)
    return result


COLUMNS = ("hbm_read", "hbm_write", "shared_read", "shared_write", "dma_descriptors",
           "program_bytes", "global_sync", "critical_path", "zero_dma_bytes", "zero_dma_descriptors",
           "mxu_cfg", "mxu_run", "mxu_run_macs",
           "mxu_matmul_runs", "mxu_conv_runs", "mxu_depthwise_runs",
           "mxu_matmul_steps", "mxu_conv_steps", "mxu_depthwise_steps",
           "load_time", "mxu_time", "load_mxu_overlap")


def analyze(loaded, configs, names, spatial):
    bundle, payloads, physical, limits, _ = loaded
    target = limits.effective_target(physical)
    tensors = bundle["tensors"]

    def size(name):
        tensor = tensors[bundle[name]]
        return tensor["rows"] * tensor["pitch"]

    weights = payloads["weights.bin"]
    machine = Interpreter(target, (weights, bytes(size("input")),
                                   bytearray(bundle["work_bytes"]), bytearray(size("output"))))
    bindings = load_bindings(machine, payloads["programs.bin"], payloads["relocations.bin"],
                             bundle["images"], bundle["bindings"])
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
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--resources", nargs="+", default=None)
    parser.add_argument("--segments", nargs="*", default=[])
    parser.add_argument("--spatial-reduction", action="store_true")
    args = parser.parse_args()
    loaded = load_bundle(args.package, expected_target=Target.load(args.target))
    limits = loaded[3]
    configs = ([(int(core), mib_bytes(size)) for core, size in (case.split(":") for case in args.resources)]
               if args.resources else [(1, 0), (4, 0), (4, max(limits.shared_spm_lease_sizes_bytes))])
    print("cores\tMiB\tsegment\t" + "\t".join(COLUMNS), flush=True)
    for cores, mib, segment, counts in analyze(loaded, configs, args.segments, args.spatial_reduction):
        print(cores, f"{mib:g}", segment, *(counts[name] for name in COLUMNS), sep="\t", flush=True)


if __name__ == "__main__":
    main()
