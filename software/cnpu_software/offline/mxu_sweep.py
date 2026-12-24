"""Replay model packages and Rocket attention images with candidate MXU costs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import asdict
from itertools import combinations
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from .analyze import bound_segments, measure, prepare_programs
from .backend.contract import write_c_header
from .backend.program import DMA_COPY_1D, DMA_COPY_2D, ENTRY, WEIGHTS, WORK, read_header
from .backend.resources import Limits, mib_bytes
from .backend.target import Target
from .bundle import load_bundle
from .mxu_cost import BASE, BASE_RETAIN, SHAPES, estimate
from .sim.interpreter import Interpreter


def attention_segments(physical, windows):
    """Compile the actual Rocket generator for host-side instruction extraction."""
    from online.host.wire import write_header, require_quad_runtime

    require_quad_runtime(physical)

    class Image(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p), ("bytes", ctypes.c_uint32)]

    source = Path(__file__).resolve().parents[1] / "online/rocket/serve_llama_attention.c"
    target = Limits().effective_target(physical)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_c_header(root / "cnpu_contract.h")
        write_header(root / "cnpu_wire.h")
        (root / "assets.h").touch()
        library = root / "attention.so"
        subprocess.run([os.environ.get("HOST_CC", "cc"), "-shared", "-fPIC", "-O2",
                        "-I", tmp, str(source), "-o", str(library)], check=True)
        lib = ctypes.CDLL(str(library))
        lib.llama_attention_prepare.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_size_t,
                                                ctypes.POINTER(Image)]
        lib.llama_attention_bind.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
        lib.llama_attention_bind.restype = None
        for prefix, rows in windows:
            keys = prefix + rows
            if prefix < 0 or not 1 <= rows <= 32 or keys > 1024:
                raise ValueError(f"unsupported Rocket attention window {prefix}:{rows}")
            q = rows * 4096
            kv = keys * 1024
            machine = Interpreter(target, (bytes(1056), b"", bytearray(2 * q + 2 * kv)))
            images = (Image * target.cores)()
            if lib.llama_attention_prepare(prefix, rows, machine.bases[WEIGHTS], images):
                raise ValueError(f"unsupported Rocket attention window {prefix}:{rows}")
            lib.llama_attention_bind(machine.bases[WORK],
                                     (ctypes.c_uint32 * 4)(0, q, q + kv, q + 2 * kv))
            programs = {}
            for core, record in enumerate(images):
                image = ctypes.string_at(record.data, record.bytes)
                count, directory = read_header(image)
                sites = {}
                for index in range(count):
                    _, _, start, size, _ = ENTRY.unpack_from(image, directory + index * ENTRY.size)
                    for word, in struct.iter_unpack("<Q", image[start:start + size]):
                        if word & 255 in (DMA_COPY_1D, DMA_COPY_2D):
                            site = word >> 8
                            address, = struct.unpack_from("<Q", image, site)
                            sites[site] = WEIGHTS if address == machine.bases[WEIGHTS] else WORK
                programs[core] = machine.decode(image, sites)
            yield f"attention-{prefix}-{rows}", target, programs, [image.bytes for image in images]


def options(slowdown):
    yield "fixed", (BASE,), False, 1.0
    yield "tuned-base", (BASE,), True, 1.0
    yield "retention-control", (BASE_RETAIN,), True, 1.0
    for shape in SHAPES[2:]:
        yield shape.name, (BASE, shape), True, 1.0
        yield shape.name + "-timing", (BASE, shape), True, slowdown
    pairs = list(combinations((shape for shape in SHAPES[2:] if shape.route_risk <= 2), 2))
    by_name = {shape.name: shape for shape in SHAPES}
    pairs.append((by_name["8x4"], by_name["1x32"]))
    for left, right in pairs:
        if (left.m, left.n) == (right.m, right.n):
            continue
        group = (BASE, left, right)
        name = "+".join(shape.name for shape in group)
        yield name, group, True, 1.0
        yield name + "-timing", group, True, slowdown


def evaluate(segments, scenarios):
    totals = {name: Counter() for name, _, _, _ in scenarios}
    runs = {}
    active = [scenario for scenario in scenarios if not scenario[0].endswith("-timing")]
    for segment, target, programs, sizes in segments:
        segment_runs = Counter()
        results = {}

        def cost_options(run, reuse):
            key = (run, reuse)
            if key not in results:
                results[key] = (estimate(run, reuse=reuse),
                                {shape.name: estimate(run, shape, reuse, tune=True) for shape in SHAPES})
            return results[key]

        for name, shapes, tune, _ in active:
            wins = Counter()

            def duration(run, reuse):
                fixed, tuned = cost_options(run, reuse)
                if name == "fixed":
                    segment_runs[run, reuse] += 1
                shape = min(shapes, key=lambda shape: tuned[shape.name].cycles)
                wins[shape.name] += 1
                return tuned[shape.name].cycles if tune else fixed.cycles

            stats = measure(target, programs, sizes, mxu_cost=duration)
            totals[name].update(critical_cycles=stats["critical_path"],
                                equivalent_time=stats["critical_path"],
                                mxu_cycles=stats["mxu_time"], runs=stats["mxu_run"],
                                **{f"uses_{mode}": count for mode, count in wins.items()})
        for (run, reuse), count in segment_runs.items():
            key = (segment, run.rows, run.cols, run.k, run.geometry, run.packed, run.output_bytes)
            if key not in runs:
                runs[key] = (Counter(), {})
            counts, detail = runs[key]
            fixed, tuned = cost_options(run, reuse)
            counts.update(calls=count, fixed=fixed.cycles * count,
                          **{name: cost.cycles * count for name, cost in tuned.items()})
            fingerprint = (run.a_m, run.a_k, run.b_n, run.b_k, run.c_pitch, run.group_pitch,
                           run.initial_mode, run.initial_pitch, reuse, run.a % 64, run.b % 64,
                           run.c % 16, run.initial % 16)
            if fingerprint not in detail:
                detail[fingerprint] = {"calls": 0, "fixed": asdict(fixed),
                                       "tuned": {name: asdict(cost) for name, cost in tuned.items()}}
            detail[fingerprint]["calls"] += count
    for name, _, _, clock_ratio in scenarios:
        if name.endswith("-timing"):
            totals[name] = totals[name.removesuffix("-timing")].copy()
            totals[name]["equivalent_time"] = round(totals[name]["critical_cycles"] * clock_ratio)
    return totals, [
        {"segment": key[0], "mnk": key[1:4], "geometry": key[4], "packed": key[5],
         "output_bytes": key[6], "totals": counts,
         "layouts": [{"strides_and_alignment": layout, **record} for layout, record in detail.items()]}
        for key, (counts, detail) in runs.items()
    ]


def bundle_case(label, path, target, cores, capacity, scenarios):
    print(f"Replay {label}: {path}", flush=True)
    loaded = load_bundle(Path(path), expected_target=target)
    return evaluate(bound_segments(prepare_programs(loaded), cores, capacity), scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--bundle", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--attention", action="append", default=[], metavar="PREFIX:ROWS")
    parser.add_argument("--jobs", type=int, default=1, help="parallel model package replays")
    parser.add_argument("--cores", type=int)
    parser.add_argument("--lease-mib", default="1")
    parser.add_argument("--clock-period-increase", type=float, default=.03)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = Target.load(args.target)
    if args.cores is None:
        args.cores = target.cores
    if (not (args.bundle or args.attention) or args.jobs < 1 or not 1 <= args.cores <= target.cores
            or not 0 <= args.clock_period_increase < 1):
        parser.error("supply a workload, a supported core count and a clock-period increase in [0, 1)")
    scenarios = list(options(1 + args.clock_period_increase))
    cases = {}
    bundles = {}
    for spec in args.bundle:
        label, separator, path = spec.partition("=")
        if not separator or not label or not path or label in bundles:
            parser.error(f"invalid or duplicate workload {spec}")
        bundles[label] = (label, path, target, args.cores, mib_bytes(args.lease_mib), scenarios)
    if args.jobs > 1 and bundles:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(bundles))) as pool:
            pending = {label: pool.submit(bundle_case, *params) for label, params in bundles.items()}
            cases = {label: task.result() for label, task in pending.items()}
    else:
        cases = {label: bundle_case(*params) for label, params in bundles.items()}
    windows = [tuple(map(int, key.split(":"))) for key in args.attention]
    for segment in attention_segments(target, windows) if windows else ():
        if segment[0] in cases:
            parser.error(f"duplicate workload {segment[0]}")
        print(f"Replay {segment[0]}", flush=True)
        cases[segment[0]] = evaluate([segment], scenarios)

    volumes = [{"name": name, "modes": [shape.name for shape in shapes],
                "hardware_risk": sum(shape.route_risk for shape in shapes),
                "mean_reduction": 1 - sum(totals[name]["equivalent_time"] / totals["tuned-base"]["equivalent_time"]
                                          for totals, _ in cases.values()) / len(cases)}
               for name, shapes, _, _ in scenarios]
    report = {"core_count": args.cores, "lease_mib": args.lease_mib,
              "clock_period_increase": args.clock_period_increase,
              "shape_profiles": [asdict(shape) for shape in SHAPES],
              "scenarios": sorted(volumes, key=lambda row: -row["mean_reduction"]),
              "workloads": {label: {"totals": totals, "operators": runs}
                            for label, (totals, runs) in cases.items()}}
    with args.output.open("w") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
