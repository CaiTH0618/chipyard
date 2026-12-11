"""Build and run synthetic MemBWController cases through CFOS."""
import argparse
import csv
import json
from pathlib import Path
import random
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOFTWARE = HERE.parents[1]
ROOT = SOFTWARE.parents[1]
sys.path.insert(0, str(SOFTWARE))

from offline.backend.contract import write_c_header
from offline.backend.program import DMA_COPY_1D, ENTRY, INPUT, LD, ST, WORK, Program, read_header
from offline.backend.target import Target, align

MAGIC = 0x3157424D
MAX_JOBS = 6
MAX_ROUNDS = 64
TILE = 32768
CORE_REGION = 2 << 20
WRITE_REGION = CORE_REGION // 2
STORE_LOCAL = 4 * TILE
SEED = 0x13579BDF2468ACE0
HEADER = struct.Struct("<12I")
JOB = struct.Struct("<20I")
PATCH = struct.Struct("<II")
REPORT_WORDS = 7 + 2 * (1 + MAX_ROUNDS + MAX_JOBS)
REPORT = struct.Struct(f"<{REPORT_WORDS}Q")
DEFAULT_BUILD = ROOT / "build/cnpu_software"
CFOS = ROOT / "software/cfos/cfos.py"


def emit_header(target, out):
    write_c_header(out.with_name("cnpu_contract.h"))
    with out.open("w") as f:
        f.write("#ifndef MEMBW_TARGET_H\n#define MEMBW_TARGET_H\n")
        for key, value in {
            "PLAN_MAGIC": MAGIC, "MAX_JOBS": MAX_JOBS, "MAX_ROUNDS": MAX_ROUNDS,
            "TILE": TILE, "ARENA_BYTES": target.cores * CORE_REGION, "CORE_COUNT": target.cores,
            "CONTEXT_COUNT": target.contexts, "SPAD_BYTES": target.spad_bytes,
            "SEED_WORD": SEED, "MMIO_BASE": target.mmio_base, "CONTRACT_TAG": target.contract_tag,
        }.items():
            f.write(f"#define MEMBW_{key} UINT64_C({value})\n")
        f.write("#endif\n")


class Plan:
    def __init__(self, target):
        self.target = target
        self.streams = [[], []]
        self.read = [0, 0]
        self.write = [0, 0]
        self.checks = set()

    def add(self, context, programs, *, gap=0, overlap=False, prep=False, writes=(), flush=()):
        self.streams[context].append((programs, gap, overlap, tuple(sorted(set(flush)))))
        if not prep:
            for program in programs.values():
                image, relocations = program.seal()
                stores = self.store_fields(image)
                for field, region, _ in relocations:
                    if region == INPUT:
                        raise ValueError("seed transfer must be in the preparation job")
                    # Each one-dimensional descriptor has a 64-bit address and two 32-bit fields.
                    _, _, size = struct.unpack_from("<QII", image, field)
                    if field in stores:
                        self.write[context] += size
                    else:
                        self.read[context] += size
        for offset, size in writes:
            self.checks.update((offset, offset + size - 8))

    @staticmethod
    def store_fields(image):
        count, directory = read_header(image)
        for i in range(count):
            kind, _, start, size, _ = ENTRY.unpack_from(image, directory + i * ENTRY.size)
            if kind == ST + 1:
                return {word >> 8 for word, in struct.iter_unpack("<Q", image[start:start + size])
                        if word & 0xff == DMA_COPY_1D}
        return set()

    def seed(self, context, cores):
        programs = {}
        for core in cores:
            program = Program(self.target)
            program.dma(LD, INPUT, 0, STORE_LOCAL, TILE)
            programs[core] = program
        self.add(context, programs, prep=True)

    def encode(self, rounds, offset=0, nodes=0):
        counts = [len(stream) for stream in self.streams]
        if not 1 <= rounds <= MAX_ROUNDS or any(n > MAX_JOBS + 1 for n in counts):
            raise ValueError("too many rounds or jobs")
        payload = bytearray(HEADER.size + JOB.size * sum(counts))

        def append(data, alignment):
            start = align(len(payload), alignment)
            payload.extend(bytes(start - len(payload)))
            payload.extend(data)
            return start

        if nodes:
            indices = list(range(1, nodes))
            random.Random(71).shuffle(indices)
            chain = bytearray(nodes * 64)
            for a, b in zip([0] + indices, indices + [0]):
                struct.pack_into("<I", chain, a * 64, b)
            pointer = append(chain, 64)
        else:
            pointer = 0

        job_offset = HEADER.size
        for stream in self.streams:
            for programs, gap, overlap, flush in stream:
                fields = [gap, int(overlap)]
                fields.extend((append(b"".join(struct.pack("<I", offset) for offset in flush), 4), len(flush)))
                for core in range(4):
                    if core not in programs:
                        fields.extend((0, 0, 0, 0))
                        continue
                    image, relocations = programs[core].seal()
                    patches = b"".join(PATCH.pack(field, address | (0x80000000 if region == INPUT else 0))
                                       for field, region, address in relocations)
                    fields.extend((append(image, 8), len(image), append(patches, 4), len(relocations)))
                JOB.pack_into(payload, job_offset, *fields)
                job_offset += JOB.size
        checks = append(b"".join(struct.pack("<I", value) for value in sorted(self.checks)), 4)
        seed = append(struct.pack("<Q", SEED) * (TILE // 8), 64) if sum(counts) else 0
        HEADER.pack_into(payload, 0, MAGIC, len(payload), rounds, *counts, offset, pointer, nodes,
                         checks, len(self.checks), seed, 0)
        return payload


def locations(count, size, address, seed):
    if address not in {"linear", "stride", "random"} or not 0 < size <= TILE or TILE % size or size % 32:
        raise ValueError("unsupported DMA size or address pattern")
    slots = WRITE_REGION // size
    if address == "random":
        order = list(range(slots))
        random.Random(seed).shuffle(order)
        return [order[i % slots] * size for i in range(count)]
    stride = 4096 if address == "stride" else size
    return [i * stride % WRITE_REGION for i in range(count)]


def transfer(plan, context, cores, read, write, *, size=TILE, address="linear", gap=0,
             overlap=False, spill=False, reload=False, evict=False, write_offset=0):
    programs, checks, flush = {}, [], []

    def evict_lines(base, length):
        first = base & ~63
        flush.extend(range(first, base + length, 64))

    for core in cores:
        program = Program(plan.target)
        base = core * CORE_REGION
        sink = base + WRITE_REGION
        for loc in locations(read, size, address, core):
            program.dma(LD, WORK, base + loc, 0, size)
            if evict:
                evict_lines(base + loc, size)
        if reload:
            program.dma(LD, WORK, sink, STORE_LOCAL, TILE)
            program.post(LD)
            program.wait(ST, LD, 1)
        if spill:
            program.dma(ST, WORK, sink, STORE_LOCAL, TILE)
            checks.append((sink, TILE))
            evict_lines(sink, TILE)
        destinations = locations(write, size, address, core + 17)
        for loc in destinations:
            dst = sink + loc + write_offset
            if dst + size > base + CORE_REGION:
                raise ValueError("write exceeds the core's arena")
            program.dma(ST, WORK, dst, STORE_LOCAL, size)
            if evict:
                evict_lines(dst, size)
        if write:
            first, last = destinations[0], destinations[-1]
            checks.extend((sink + loc + write_offset, size) for loc in {first, last})
        programs[core] = program
    plan.add(context, programs, gap=gap, overlap=overlap, writes=checks, flush=flush)


def compile_case(case, target):
    plan = Plan(target)
    rounds = case["rounds"]
    kind = case["kind"]
    if kind == "pointer":
        return plan, plan.encode(rounds, nodes=case["nodes"])
    if kind == "dual":
        for context, (cores, r, w) in enumerate(((range(2), 24, 4), (range(2, 4), 8, 8))):
            plan.seed(context, cores)
            transfer(plan, context, cores, r, w, gap=case.get("gap", 0), overlap=True)
        return plan, plan.encode(rounds, offset=case.get("offset", 0))

    count = case.get("cores", 4)
    if not 1 <= count <= target.cores:
        raise ValueError("invalid core count")
    cores = range(count)
    plan.seed(0, cores)
    if kind == "stream":
        transfer(plan, 0, cores, case["read"], case["write"], size=case.get("size", TILE),
                 address=case.get("address", "linear"), gap=case.get("gap", 0), evict=case.get("evict", False))
    elif kind == "alternating":
        transfer(plan, 0, cores, case["read"], 0)
        transfer(plan, 0, cores, 0, case["write"])
    elif kind == "weight":
        transfer(plan, 0, cores, case["read"], 0, gap=case["gap"], overlap=case["overlap"])
    elif kind == "activation":
        transfer(plan, 0, cores, case["read"], 0, spill=case["spill"])
        transfer(plan, 0, cores, 0, 1, gap=case["gap"], reload=case["spill"], evict=True, write_offset=TILE)
    elif kind == "layer":
        if case["overlap"]:
            transfer(plan, 0, cores, case["read"], case["write"], gap=case["gap"], overlap=True)
        else:
            transfer(plan, 0, cores, case["read"], 0)
            transfer(plan, 0, cores, 0, case["write"], gap=case["gap"])
    else:
        raise ValueError(f"unknown case kind {kind!r}")
    return plan, plan.encode(rounds)


COUNTERS = re.compile(
    r"^MemBW cap=(off|[0-9]+ B/kcycle), observed=[0-9.]+ B/kcycle, mbus_cycles=(\d+), "
    r"read_bytes=(\d+), write_bytes=(\d+), read_limit_cycles=(\d+), write_limit_cycles=(\d+)$", re.M)


def report_row(log, result, case, plan, rate):
    match = COUNTERS.search(log)
    if not match or match[1] != ("off" if rate == 0 else f"{rate} B/kcycle"):
        raise RuntimeError("CFOS did not return counters for the requested limit")
    cycles, read, write, read_limited, write_limited = map(int, match.groups()[1:])
    magic, error, fault, elapsed, pointer_sum, checked, flush_cycles, *streams = REPORT.unpack(result.read_bytes())
    rounds = case["rounds"]
    nodes = case.get("nodes", 0)
    if (magic != MAGIC or error or fault or not cycles or not elapsed or checked != len(plan.checks)
            or pointer_sum != rounds * nodes * (nodes - 1) // 2):
        raise RuntimeError(f"invalid experiment report: error={error}, fault={fault}")
    # A data beat already admitted in bypass can carry into the measurement on either channel.
    if rate and 1000 * max(0, read + write - 64) > rate * cycles:
        raise RuntimeError("CFOS counters exceeded the configured shared budget")
    app_read = (sum(plan.read) * rounds if not nodes else 0)
    app_write = sum(plan.write) * rounds
    # The CPU and CNPU use the inclusive L2. DMA payload and downstream AXI
    # traffic may differ through cache hits, fills, writebacks and instruction fetches.
    if ((nodes and read < nodes * rounds * 32)
            or (case["sweep"] == "full" and ((app_read and not read) or (app_write and not write)))):
        raise RuntimeError("expected HBM traffic was not observed")
    row = dict(rocket_cycles=elapsed, mbus_cycles=cycles, read_bytes=read, write_bytes=write,
               axi_b_per_kcycle=1000 * (read + write) / cycles, dma_read_bytes=app_read,
               dma_write_bytes=app_write, pointer_loads=nodes * rounds,
               rocket_cycles_per_pointer_load=elapsed / (nodes * rounds) if nodes else None,
               read_limit_cycles=read_limited,
               write_limit_cycles=write_limited, checks=checked, cache_flush_rocket_cycles=flush_cycles)
    for i in range(2):
        width = 1 + MAX_ROUNDS + MAX_JOBS
        count, *timings = streams[i * width:(i + 1) * width]
        if count != (rounds if plan.streams[i] or i == 0 and nodes else 0):
            raise RuntimeError(f"stream {i} did not complete the requested rounds")
        ordered = sorted(timings[:count])
        row.update({f"stream{i}_rounds": count,
                    f"stream{i}_p50_cycles": ordered[(count - 1) // 2] if count else "",
                    f"stream{i}_p95_cycles": ordered[(95 * count + 99) // 100 - 1] if count else "",
                    f"stream{i}_stage_cycles": json.dumps(timings[MAX_ROUNDS:]),
                    f"stream{i}_dma_read_bytes": plan.read[i] * rounds,
                    f"stream{i}_dma_write_bytes": plan.write[i] * rounds})
    return row


def run(args, target):
    matrix = json.loads(args.matrix.read_text())
    cases = matrix["cases"]
    names = {case["name"] for case in cases}
    if len(names) != len(cases) or set(args.case) - names or any(not re.fullmatch(r"[a-z0-9-]+", name) for name in names):
        raise ValueError("case names must be unique, valid directory names, and selected cases must exist")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = args.out / "summary.csv"
    if summary.exists():
        raise ValueError(f"choose a fresh output directory; {summary} already exists")
    summary.touch(exist_ok=False)
    for case in cases:
        if args.case and case["name"] not in args.case:
            continue
        plan, payload = compile_case(case, target)
        base = args.out / case["name"]
        base.mkdir(exist_ok=True)
        inputs = base / "input.bin"
        inputs.write_bytes(payload)
        rates = args.rate or matrix["sweeps"][case["sweep"]]
        if not rates or any(type(rate) is not int or not 0 <= rate <= 64000 for rate in rates):
            raise ValueError("rate must be between 0 and 64000 B/kcycle")
        for rep in range(args.repeats):
            baseline = None
            for index, rate in enumerate(rates):
                tag = f"{rep:02d}-{index:02d}-{rate}"
                log = base / f"{tag}.log"
                result = base / f"{tag}.bin"
                command = [str(args.python), str(CFOS), "--device", args.device, "--timeout", str(args.timeout),
                           "run", str(args.elf), "--harts", "1", "--input", str(inputs),
                           "--output", str(result), "--output-bytes", str(REPORT.size),
                           "--mem-bw-bytes-per-kcycle", str(rate)]
                if not args.board:
                    command.append("--dry-run")
                process = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                log.write_text(process.stdout)
                if process.returncode:
                    raise RuntimeError(f"{case['name']} failed at {rate} B/kcycle; see {log}")
                row = dict(case=case["name"], repeat=rep, index=index, cap_b_per_kcycle=rate,
                           mode="board" if args.board else "dry-run", log=str(log))
                if args.board:
                    row.update(report_row(process.stdout, result, case, plan, rate))
                    observed = row["axi_b_per_kcycle"]
                    if rate == 0 and baseline is None:
                        baseline = observed
                    reference = min(baseline, rate) if baseline is not None and rate else baseline
                    row.update(reference_b_per_kcycle=reference,
                               fraction_of_reference=observed / reference if reference else None)
                with summary.open("a", newline="") as file:
                    writer = csv.DictWriter(file, row)
                    if not rows:
                        writer.writeheader()
                    writer.writerow(row)
                rows.append(row)
    print(f"{len(rows)} runs recorded in {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_BUILD / "target.json")
    modes = parser.add_subparsers(dest="mode", required=True)
    header = modes.add_parser("header")
    header.add_argument("output", type=Path)
    sweep = modes.add_parser("sweep")
    sweep.add_argument("--matrix", type=Path, default=HERE / "cases.json")
    sweep.add_argument("--elf", type=Path, default=DEFAULT_BUILD / "mem_bw/experiment.elf")
    sweep.add_argument("--out", type=Path, required=True)
    sweep.add_argument("--case", action="append", default=[])
    sweep.add_argument("--rate", type=int, action="append")
    sweep.add_argument("--repeats", type=int, default=3)
    sweep.add_argument("--timeout", type=float, default=120)
    sweep.add_argument("--device", default="/dev/xdma0")
    sweep.add_argument("--python", type=Path, default=ROOT / "software/cfos/.venv/bin/python")
    sweep.add_argument("--board", action="store_true", help="submit to a running CFOS session; default is local dry run")
    args = parser.parse_args()
    try:
        target = Target.load(args.target)
        if args.mode == "header":
            emit_header(target, args.output)
        elif args.repeats >= 1 and args.timeout > 0:
            run(args, target)
        else:
            parser.error("repeats and timeout must be positive")
    except (OSError, RuntimeError, ValueError, struct.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
