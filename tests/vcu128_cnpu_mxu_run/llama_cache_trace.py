"""Replay scripted four-core Llama KV appends and attention through the Quad RTL harness."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np

from offline.backend.binder import Lease
from offline.backend.contract import VALUES as REG
from offline.backend.kernels.attention import causal_grouped
from offline.backend.kernels.matmul import Tensor
from offline.backend.kernels.rotary import tables
from offline.backend.program import INPUT, LD, OUTPUT, ST, WORK, Program
from offline.backend.resources import Limits
from offline.backend.target import Target, align
from offline.backend.tiling import Tile
from offline.models import llama_3_2_1b as llama
from offline.models.llama_3_2_1b import CACHE_PITCH, CACHE_TOKENS, HEAD_DIM, HEADS, KV_HEADS
from offline.sim.interpreter import Interpreter
from online.host.wire import require_quad_runtime
from segment_trace import ACCESS


def first_layer_projection(source):
    manifest = llama.read_manifest(source)
    nodes = {node["name"]: node for node in manifest["layers"]}
    combined = nodes["logits"]
    embedding = llama.weight(source, combined, (llama.VOCAB, llama.HIDDEN))
    rms = nodes["layer_0_attention_norm"]
    gamma = llama.weight(source, rms, (llama.HIDDEN,)).astype(np.float32)
    weights = [
        llama.weight(source, nodes[f"layer_0_{name}"], (heads * HEAD_DIM, llama.HIDDEN)).astype(np.float32)
        for name, heads in (("q", HEADS), ("k", KV_HEADS), ("v", KV_HEADS))
    ]
    spec = manifest["llama"]

    def project(ids, prefix):
        rows = embedding[ids].astype(np.float32)
        normalized = (rows / np.sqrt((rows * rows).mean(-1, keepdims=True) + rms["eps"]) * gamma)
        normalized = normalized.astype("<f2").astype(np.float32)
        q, k, v = [(normalized @ matrix.T).astype("<f2") for matrix in weights]
        coeffs = tables(HEAD_DIM, range(prefix, prefix + len(ids)), spec["rope_theta"], spec["rope_scaling"])
        cosine, sine = np.split(np.frombuffer(coeffs, "<f4").reshape(len(ids), 1, HEAD_DIM), 2, axis=-1)

        def rotate(array):
            left, right = np.split(array.reshape(len(ids), -1, HEAD_DIM).astype(np.float32), 2, -1)
            return np.concatenate((left * cosine - right * sine, right * cosine + left * sine), -1).astype("<f2")

        return rotate(q), rotate(k), v

    return project


def replay(destination, scenario, target, limits, tokenizer, *, last_query_only=False, source=None, responses=None):
    require_quad_runtime(target)
    target = limits.effective_target(target)
    lease = Lease(target.shared_spm_base, limits.shared_spm_pool_bytes)
    tokens = []
    turns = scenario["turns"]
    if responses is not None and len(responses) != len(turns):
        raise ValueError("the response transcript does not cover the scenario")
    for index, turn in enumerate(turns):
        ids = tokenizer.encode(f"User: {turn['user']}\nAssistant:", add_special_tokens=False)
        if not tokens:
            ids.insert(0, tokenizer.bos_token_id)
        tokens.extend(ids[first:first + llama.TOKENS] for first in range(0, len(ids), llama.TOKENS))
        if responses is not None:
            response = responses[index]
            if response["user"] != turn["user"] or len(response["token_ids"]) > turn["max_new_tokens"]:
                raise ValueError("the response transcript does not match its scenario turn")
            tokens.extend([token] for token in response["token_ids"])

    width = HEAD_DIM * 2
    span = CACHE_TOKENS * CACHE_PITCH
    query_pitch = HEADS * width
    initial_input = bytearray()
    windows = []
    steps = []
    cache = bytearray(2 * span)
    output = bytearray(sum(map(len, tokens)) * query_pitch)
    weights = bytearray()
    constants = {}

    def weight(data):
        if data not in constants:
            constants[data] = align(len(weights), target.dma_beat)
            weights.extend(bytes(constants[data] - len(weights)))
            weights.extend(data)
        return constants[data]

    prefix = 0
    project = first_layer_projection(source) if source is not None else None
    for ids in tokens:
        count = len(ids)
        if not count or prefix + count > CACHE_TOKENS:
            raise ValueError("invalid scripted turn length")
        query = Tensor(count, HEADS * HEAD_DIM, INPUT, len(initial_input))
        if project is not None:
            for rows in project(ids, prefix):
                initial_input.extend(rows.tobytes())
        else:
            for kind, head_count in enumerate((HEADS, KV_HEADS, KV_HEADS)):
                rows = np.stack([np.random.default_rng(token * 8192 + (prefix + row) * 3 + kind)
                                 .normal(0, .08, head_count * HEAD_DIM) for row, token in enumerate(ids)])
                initial_input.extend(rows.astype("<f2").tobytes())
        k_in = Tensor(count, KV_HEADS * HEAD_DIM, INPUT, query.offset + count * query_pitch)
        v_in = Tensor(count, KV_HEADS * HEAD_DIM, INPUT, k_in.offset + count * CACHE_PITCH)
        k = Tensor(prefix + count, KV_HEADS * HEAD_DIM, WORK)
        v = Tensor(prefix + count, KV_HEADS * HEAD_DIM, WORK, span)
        out = Tensor(count, HEADS * HEAD_DIM, OUTPUT, prefix * query_pitch)

        append = []
        attend = []
        for role in range(target.cores):
            program = Program(target)
            size = CACHE_PITCH // target.cores
            col = role * size
            for ticket, (source, history) in enumerate(((k_in, k), (v_in, v)), 1):
                program.wait(LD, ST, ticket - 1)
                source.dma_rows(program, LD, 0, count, 0, col=col, size=size)
                program.post(LD)
                program.wait(ST, LD, ticket)
                history.dma_rows(program, ST, prefix, count, 0, col=col, size=size)
                program.post(ST)
            append.append(program)
            program = Program(target)
            cols = HEADS * HEAD_DIM // target.cores
            tile = Tile(count - 1 if last_query_only else 0, count, role * cols, (role + 1) * cols)
            causal_grouped(program, weight, query, k, v, out, tile, head_dim=HEAD_DIM,
                           group_size=HEADS // KV_HEADS, prefix=prefix)
            attend.append(program)
        first = count - 1 if last_query_only else 0
        steps.extend(((append, ()), (attend, ((OUTPUT, out.offset + first * query_pitch,
                                              (count - first) * query_pitch),))))
        prefix += count
        windows.append(prefix)

    regions = (weights, initial_input, cache, output)
    machine = Interpreter(target, regions)
    context = target.mmio_base + REG["CORE_WINDOW_BASE"] + target.cores * REG["CORE_WINDOW_STRIDE"]
    next_address = align(machine.bases[OUTPUT] + len(output), 64)

    with destination.open("wb") as trace, destination.with_suffix(".hbm").open("wb") as memory:
        def preload(address, data):
            for offset in range(0, len(data), target.dma_beat):
                index = (address + offset - target.hbm_base) // target.dma_beat
                memory.write(struct.pack(">I", index))
                memory.write(data[offset:offset + target.dma_beat].ljust(target.dma_beat, b"\0")[::-1])

        def reg(name, value, flags=8):
            trace.write(ACCESS.pack(flags | 2, context + REG[name], value))

        def check(region, offset, size):
            data = memoryview(regions[region])[offset:offset + size]
            for i, (value,) in enumerate(struct.iter_unpack("<Q", data)):
                trace.write(ACCESS.pack(3, machine.bases[region] + offset + 8 * i, value))

        preload(machine.bases[0], weights)
        preload(machine.bases[INPUT], initial_input)
        mask = (1 << target.cores) - 1
        reg("CTX_LEASE_MASK_BASE", mask)
        reg("CTX_SPM_OFFSET", 0)
        reg("CTX_SPM_BYTES", lease.size)
        reg("CTX_EVENT_BASE", 0)
        reg("CTX_EVENT_COUNT", 0)
        reg("CTX_COMMAND", REG["CTX_COMMIT_LEASE"])
        reg("CTX_RESULT", 0, flags=0)

        for token, (programs, checks) in enumerate(steps, 1):
            group = {}
            for core, program in enumerate(programs):
                image, relocations = program.seal()
                sites = {}
                for offset, region, addend in relocations:
                    struct.pack_into("<Q", image, offset, machine.bases[region] + addend)
                    sites[offset] = region
                group[core] = machine.decode(image, sites)
                address = (target.mmio_base + REG["CORE_WINDOW_BASE"] + core * REG["CORE_WINDOW_STRIDE"]
                           + REG["JOB_BASE_LO_OFFSET"])
                for i, value in enumerate((next_address & 0xffffffff, next_address >> 32, len(image))):
                    trace.write(ACCESS.pack(10, address + 4 * i, value))
                preload(next_address, image)
                next_address = align(next_address + len(image), 64)
            machine.execute_group(group)
            reg("CTX_RUN_MASK_BASE", mask)
            reg("CTX_TOKEN", token)
            reg("CTX_COMMAND", REG["JOB_START"], flags=0x2a)
            reg("CTX_RESULT", 0, flags=0)
            reg("CTX_STATUS", REG["JOB_DONE"], flags=0x50)
            reg("CTX_ACTIVE_TOKEN", token, flags=0)
            reg("CTX_FAULT_CAUSE", 0, flags=0)
            for region, offset, size in checks:
                check(region, offset, size)
            reg("CTX_COMMAND", REG["JOB_ACK"])
            reg("CTX_STATUS", REG["JOB_IDLE"], flags=0)
        check(WORK, 0, prefix * CACHE_PITCH)
        check(WORK, span, prefix * CACHE_PITCH)
        trace.write(ACCESS.pack(0x80, 0, 0))
    print(f"RTL trace: {len(turns)} turns, {len(tokens)} windows, committed KV lengths {windows}, four cores")


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--last-query-only", action="store_true")
    parser.add_argument("--data", type=Path, help="use real Llama first-layer Q/K/V projections")
    parser.add_argument("--responses", type=Path, help="append the Validator's emitted tokens as decode windows")
    args = parser.parse_args()
    replay(args.trace, json.loads(args.scenario.read_text()), Target.load(args.target),
           Limits.load(args.limits), AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True),
           last_query_only=args.last_query_only, source=args.data,
           responses=json.loads(args.responses.read_text()) if args.responses else None)


if __name__ == "__main__":
    main()
