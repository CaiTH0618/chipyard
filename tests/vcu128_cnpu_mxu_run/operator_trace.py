"""Replay a real exported operator with reproducible input activations in Verilator."""

import argparse
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import re
import struct

import numpy as np

from offline.analyze import measure
from offline.backend.audit import private_end
from offline.backend.binder import ImageBinder, Lease, write_relocations
from offline.backend.kernels.matmul import Tensor
from offline.backend.program import OUTPUT, WORK, Program
from offline.backend.resources import KIB, Limits
from offline.backend.schedule import stage_inputs
from offline.backend.target import Target, align
from offline.models import MODELS
from offline.sim.interpreter import Interpreter
from online.host.wire import require_quad_runtime
from segment_trace import ACCESS, write_trace


def make_operator(args):
    physical = Target.load(args.target)
    require_quad_runtime(physical)
    capacity = args.shared_kib * KIB
    target = Limits(args.private_kib * KIB, capacity, (0, capacity) if capacity else (0,)).effective_target(physical)
    if not target.shaped:
        raise ValueError("operator replay requires the shaped Quad configuration")
    adapter = MODELS[args.model]
    manifest = adapter.read_manifest(args.data)
    extra = {}
    if args.model == "llama_3_2_1b":
        extra = {"validation_layers": 1, "window": adapter.Window(0, args.tokens)}
    stages = adapter.lower(args.data, manifest, fuse=False, **extra)
    stage = next((stage for stage in stages if stage.name == args.operator), None)
    if stage is None:
        raise ValueError(f"{args.operator!r} is not an exported stage in {args.model}")
    geometry = {layer.name: (layer.rows, layer.cols) for layer in stages}
    geometry[manifest["graph_input"]] = adapter.input_geometry(manifest)
    if args.rows:
        if getattr(stage, "reduction", None):
            raise ValueError("cannot crop a reduction output")
        rows = min(stage.rows, args.rows)
        if getattr(stage, "kind", None) in ("spatial", "rgb_stem", "downsample", "maxpool"):
            width = (stage.hw[1] + 2 * stage.padding - stage.kernel) // stage.stride + 1
            rows = min(stage.rows, align(rows, width))
        elif getattr(stage, "kernel", None) in ("depthwise", "spatial"):
            rows = min(stage.rows, align(rows, (stage.hw[1] + stage.stride - 1) // stage.stride))
        stage = replace(stage, rows=rows)

    rng = np.random.default_rng(42)
    work = bytearray()
    tensors = {}
    for name in dict.fromkeys(stage.inputs):
        rows, cols = geometry[name]
        tensor = tensors[name] = Tensor(rows, cols, WORK, len(work))
        data = np.zeros((rows, tensor.pitch(target) // 2), "<f2")
        data[:, :cols] = rng.uniform(-0.5, 0.5, (rows, cols))
        work.extend(data.tobytes())
    dst = Tensor(stage.rows, stage.cols, OUTPUT)
    weight_data = bytearray()
    offsets = {}

    def weights(data, *, packed=False):
        data = bytes(data)
        if data not in offsets:
            offset = align(len(weight_data), 64)
            weight_data.extend(bytes(offset - len(weight_data)))
            weight_data.extend(data)
            offsets[data] = offset
        return offsets[data]

    programs = []
    for tile in stage.tiles(target, args.cores):
        program = Program(target, shape_policy=args.shape_policy, shaped_pipeline=not args.serial)
        stage.emit(program, weights, tensors, dst, tile)
        programs.append(program)
    lease = Lease(target.shared_spm_base, capacity) if capacity else None
    shared_program = None
    shared_peak = 0
    if lease:
        shared_program, shared_peak = stage_inputs(programs, capacity, depth=2)
    event_count = len(programs) + 1 if shared_program is not None else 0
    machine = Interpreter(target, (weight_data, bytes(), work, bytearray(dst.size(target))))
    images, peaks = {}, []

    def bind(member, program):
        image, relocations = program.seal()
        if not program.shared:
            peaks.append(private_end(image, target))
        table = BytesIO()
        groups = write_relocations(table, relocations)
        binder = ImageBinder(image, table.getvalue(), groups)
        binder.bind(dict(enumerate(machine.bases)))
        if lease:
            binder.bind_lease(target, lease, 0, event_count)
        images[member] = binder.image
        return machine.decode(binder.image, binder.hbm_sites, lease=lease, shared=program.shared,
                              local_sites=binder.local_sites, event_sites=binder.event_sites,
                              event_range=(0, event_count))

    decoded = {core: bind(core, program) for core, program in enumerate(programs)}
    shared = bind("shared", shared_program) if shared_program is not None else None
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    write_trace(args.trace, machine, decoded, shared, images,
                {"rows": dst.rows, "cols": dst.cols, "pitch": dst.pitch(target), "region": OUTPUT, "offset": 0},
                stage.name, capacity, event_count, capture=True)
    stats = measure(target, machine.group_members(decoded, shared), [len(image) for image in images.values()])
    args.trace.with_suffix(".json").write_text(json.dumps({
        "model": args.model, "operator": args.operator, "rows": dst.rows, "cols": dst.cols,
        "cores": len(decoded), "private_kib": args.private_kib, "shared_kib": args.shared_kib,
        "shape_policy": args.shape_policy, "pipeline": not args.serial,
        "peak_private_bytes": max(peaks), "peak_shared_bytes": shared_peak,
        "instruction_metrics": dict(stats),
    }, indent=2) + "\n")


def check(trace, log):
    from replay_bandwidth import split_reads

    contents = log.read_text()
    cycles = re.findall(r"START to DONE poll\):\s+(\d+)", contents)
    words, memory = split_reads((int(address, 16), int(value, 16)) for address, value in
                                re.findall(r"Quad output ([\da-f]+) ([\da-f]+)", contents, re.IGNORECASE))
    if (len(cycles) != 1 or "*** PASSED ***" not in contents
            or "Quad segment output and ACK checks passed" not in contents):
        raise ValueError(f"RTL did not complete operator and ACK: {log}")
    expected_addresses = [address for flags, address, _ in ACCESS.iter_unpack(trace.read_bytes()) if flags == 7]
    if [address for address, _ in words] != expected_addresses:
        raise ValueError("RTL output reads differ from the trace")
    metrics_path = trace.with_suffix(".json")
    metrics = json.loads(metrics_path.read_text())
    rows, cols = metrics["rows"], metrics["cols"]
    expected = np.fromfile(trace.with_suffix(".fp16"), dtype="<f2")
    actual = np.frombuffer(b"".join(struct.pack("<Q", data) for _, data in words), "<f2")
    actual = actual.reshape(rows, align(cols, 4))[:, :cols].ravel()
    np.testing.assert_allclose(actual, expected, atol=0.0003, rtol=0.02)
    metrics.update(cycles=int(cycles[0]), max_abs_error=float(np.max(np.abs(actual.astype("f4") - expected))))
    if memory:
        if len(memory) != 1:
            raise ValueError("expected one memory snapshot for operator replay")
        metrics["memory_controller"] = memory[0]
        metrics_path = log.with_suffix(".json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"{metrics['operator']}: {metrics['cycles']} cycles, max error {metrics['max_abs_error']:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--check-log", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--operator")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--cores", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--private-kib", type=int, default=128)
    parser.add_argument("--shared-kib", type=int, default=0,
                        help="stage marked weight loads through a Shared SPM ring of this size")
    parser.add_argument("--shape-policy", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--no-shaped-pipeline", "--serial", dest="serial", action="store_true")
    args = parser.parse_args()
    if args.check_log:
        check(args.trace, args.check_log)
    elif not all((args.data, args.model, args.target, args.operator)):
        parser.error("trace generation requires --data, --model, --target and --operator")
    else:
        make_operator(args)
