"""Run the Rocket attention generator and export its production images for Quad RTL replay."""

import argparse
import ctypes as C
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from offline.backend.contract import VALUES, write_c_header
from offline.backend.kernels.attention import function_table
from offline.backend.program import DMA_COPY_1D, DMA_COPY_2D, ENTRY, HEADER
from offline.backend.target import Target, align
from offline.sim.interpreter import Interpreter
from online.host.wire import write_header, require_quad_runtime
from segment_trace import ACCESS


class Image(C.Structure):
    _fields_ = [("data", C.c_void_p), ("bytes", C.c_uint32)]


def make_trace(directory, target, prefix, rows, shapes, prefetch, fuse, rocket, warm_cache):
    require_quad_runtime(target)
    if not target.shaped:
        raise ValueError("the trace requires the QuadShapedCNPUConfig software target")
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[2] / "software/cnpu_software/online/rocket/serve_llama_attention.c"
    write_header(directory / "cnpu_wire.h")
    write_c_header(directory / "cnpu_contract.h", shaped=True)
    (directory / "assets.h").write_text("")
    library = directory / "attention.so"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-DCNPU_ATTENTION_TRACE",
                    f"-DCNPU_ATTENTION_SHAPES={shapes}", f"-DCNPU_ATTENTION_PREFETCH={int(prefetch)}",
                    f"-DCNPU_ATTENTION_FUSE_DECODE={int(fuse)}",
                    "-I", directory, source, "-o", library], check=True)
    lib = C.CDLL(str(library.resolve()))
    prepare = lib.llama_attention_prepare
    prepare.argtypes = [C.c_uint, C.c_uint, C.c_size_t, C.POINTER(Image)]
    bind = lib.llama_attention_bind_cached
    bind.argtypes = [C.c_size_t, C.POINTER(C.c_uint32), C.c_void_p, C.POINTER(C.c_uint)]
    packed = lib.llama_attention_packed
    packed.argtypes = [C.POINTER(C.c_void_p), C.POINTER(C.c_uint)] * 2
    bind.restype = packed.restype = None

    rng = np.random.default_rng(2026)
    keys = prefix + rows
    q = rng.normal(0, 0.22, (rows, 8, 4, 64)).astype("<f2")
    k = rng.normal(0, 0.22, (keys, 8, 64)).astype("<f2")
    v = rng.normal(0, 0.22, k.shape).astype("<f2")
    lut = function_table(-256, -4, np.exp, above=0x3c00).ljust(1056, b"\0")
    work = bytearray(q.tobytes() + k.tobytes() + v.tobytes() + bytes(q.nbytes))
    offsets = (C.c_uint32 * 4)(0, q.nbytes, q.nbytes + k.nbytes, len(work) - q.nbytes)
    work_address = C.addressof(C.c_char.from_buffer(work))
    programs = (Image * 4)()
    lut_address = 0x40
    if prepare(prefix, rows, lut_address, programs):
        raise ValueError("attention window exceeds the Rocket generator limits")
    q_address, k_address = C.c_void_p(), C.c_void_p()
    q_bytes, k_bytes = C.c_uint(), C.c_uint()
    packed(C.byref(q_address), C.byref(q_bytes), C.byref(k_address), C.byref(k_bytes))
    cache = C.create_string_buffer(k_bytes.value)
    cached = C.c_uint()
    bind(work_address, offsets, C.addressof(cache), C.byref(cached))
    if cached.value != keys:
        raise ValueError("Rocket generator did not commit all packed K rows")
    k_address = C.c_void_p(C.addressof(cache))
    weights = lut + bytes(-len(lut) % 64)
    q_offset = len(weights)
    weights += C.string_at(q_address, q_bytes.value)
    k_offset = len(weights)
    weights += C.string_at(k_address, k_bytes.value)
    machine = Interpreter(target, (weights, b"", work))
    mapped = ((lut_address, len(lut), 0, 0), (q_address.value, q_bytes.value, 0, q_offset),
              (k_address.value, k_bytes.value, 0, k_offset), (work_address, len(work), 2, 0))

    memory, trace = bytearray(), bytearray()
    context = target.mmio_base + VALUES["CORE_WINDOW_BASE"] + target.cores * VALUES["CORE_WINDOW_STRIDE"]

    def preload(address, data):
        for index in range(0, len(data), 32):
            memory.extend(struct.pack(">I", (address + index - target.hbm_base) // 32))
            memory.extend(bytes(data[index:index + 32]).ljust(32, b"\0")[::-1])

    def reg(name, value, flags=8):
        trace.extend(ACCESS.pack(flags | 2, context + VALUES[name], value))

    initial_work = bytes(work)
    preload(machine.bases[0], weights)
    preload(machine.bases[2], work)
    next_address = align(machine.bases[2] + len(work), 64)
    decoded = {}
    shape_counts = [0] * 3
    for role, core in enumerate(programs):
        image = bytearray(C.string_at(core.data, core.bytes))
        sites = {}
        for entry in range(HEADER.size, HEADER.size + 4 * ENTRY.size, ENTRY.size):
            _, _, start, length, _ = ENTRY.unpack_from(image, entry)
            for word, in struct.iter_unpack("<Q", image[start:start + length]):
                opcode = word & 255
                if opcode == VALUES["MXU_RUN_SHAPED"]:
                    shape_counts[word >> 62] += 1
                if opcode not in (DMA_COPY_1D, DMA_COPY_2D):
                    continue
                site = word >> 8
                pointer, = struct.unpack_from("<Q", image, site)
                for address, size, region, offset in mapped:
                    if address <= pointer < address + size:
                        struct.pack_into("<Q", image, site, machine.bases[region] + offset + pointer - address)
                        sites[site] = region
                        break
                else:
                    raise ValueError(f"unmapped DMA pointer {pointer:#x}")
        decoded[role] = machine.decode(image, sites)
        preload(next_address, image)
        address = target.mmio_base + VALUES["CORE_WINDOW_BASE"] + role * VALUES["CORE_WINDOW_STRIDE"]
        for name, value in (("JOB_BASE_LO_OFFSET", next_address & 0xffffffff),
                            ("JOB_BASE_HI_OFFSET", next_address >> 32), ("JOB_BYTES_OFFSET", len(image))):
            trace.extend(ACCESS.pack(10, address + VALUES[name], value))
        next_address = align(next_address + len(image), 64)
    machine.execute_group(decoded)
    result = np.frombuffer(work, "<f2", offset=offsets[3]).reshape(q.shape)
    scores = np.einsum("rghd,kgd->rghk", q.astype("f4"), k.astype("f4")) / 8
    scores[np.broadcast_to(np.arange(keys) >= (prefix + 1 + np.arange(rows))[:, None, None, None],
                           scores.shape)] = -np.inf
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    expected = np.einsum("rghk,kgd->rghd", prob, v.astype("f4"))
    np.testing.assert_allclose(result, expected, atol=0.0003, rtol=0.02)
    reg("CTX_LEASE_MASK_BASE", 15)
    reg("CTX_SPM_OFFSET", 0)
    reg("CTX_SPM_BYTES", 0)
    reg("CTX_EVENT_BASE", 0)
    reg("CTX_EVENT_COUNT", 0)
    reg("CTX_COMMAND", VALUES["CTX_COMMIT_LEASE"])
    reg("CTX_RESULT", 0, flags=0)
    reg("CTX_RUN_MASK_BASE", 15)
    reg("CTX_TOKEN", 1)
    reg("CTX_COMMAND", VALUES["JOB_START"], flags=0x28)
    reg("CTX_STATUS", VALUES["JOB_DONE"], flags=0x50)
    reg("CTX_FAULT_CAUSE", 0, flags=0)
    for index, (word,) in enumerate(struct.iter_unpack("<Q", result.tobytes())):
        trace.extend(ACCESS.pack(7, machine.bases[2] + offsets[3] + 8 * index, word))
    reg("CTX_COMMAND", VALUES["JOB_ACK"])
    reg("CTX_STATUS", VALUES["JOB_IDLE"], flags=0)
    trace.extend(ACCESS.pack(0x80, 0, 0))
    (directory / "expected.fp16").write_bytes(expected.astype("<f2").tobytes())
    if rocket:
        build_rocket(directory, source, prefix, rows, shapes, prefetch, fuse, warm_cache)
        memory.clear()
        trace.clear()
        preload(0x201000000, (directory / "app.bin").read_bytes())
        preload(0x200100000, initial_work)
        preload(0x200000100, lut)
        if warm_cache:
            history = np.frombuffer(weights[k_offset:], "<u2").copy().reshape(8, 8, 64, 128)
            for key in range(prefix, keys):
                history[:, key // 128, :, key % 128] = 0x7e00
            preload(0x200400000, history.tobytes())
        preload(0x200000040, bytes(64))
        boot = (directory / "boot.bin").read_bytes()
        boot += bytes(-len(boot) % 8)
        for index, (word,) in enumerate(struct.iter_unpack("<Q", boot)):
            trace.extend(ACCESS.pack(11, 0x08000000 + index * 8, word))
        trace.extend(ACCESS.pack(11, 0x1000, 0x08000000))
        trace.extend(ACCESS.pack(10, 0x02000000, 1))
        trace.extend(ACCESS.pack(0x13, 0x200000040, 1))
        trace.extend(ACCESS.pack(3, 0x200000068, 0))
        for offset in range(8, 40, 8):
            trace.extend(ACCESS.pack(7, 0x200000040 + offset, 0))
        for offset in range(0, expected.size * 2, 8):
            trace.extend(ACCESS.pack(7, 0x200100000 + offsets[3] + offset, 0))
        trace.extend(ACCESS.pack(0x80, 0, 0))
    (directory / "memory.bin").write_bytes(memory)
    (directory / "trace.bin").write_bytes(trace)
    print(f"Verified golden for {rows} queries at prefix {prefix}, issued shapes {shape_counts}")


def build_rocket(directory, source, prefix, rows, shapes, prefetch, fuse, warm_cache):
    tests = Path(__file__).resolve().parent
    firmware = tests.parents[1] / "software/cfos/firmware"
    cross = os.environ.get("CROSS", "riscv64-unknown-elf-")
    image = directory / "app.elf"
    subprocess.run([cross + "gcc", "-nostdlib", "-ffreestanding", "-fno-builtin",
                    "-march=rv64ima_zicsr_zifencei", "-mabi=lp64", "-mcmodel=medany",
                    "-msmall-data-limit=0", "-mno-relax", "-O2", "-I", directory,
                    "-I", source.parent, "-I", firmware, "-Wall", "-Wextra", "-Werror",
                    "-T", tests / "rocket_attention.ld", f"-DPREFIX={prefix}", f"-DROWS={rows}",
                    f"-DWARM_CACHE={int(warm_cache)}",
                    f"-DCNPU_ATTENTION_SHAPES={shapes}", f"-DCNPU_ATTENTION_PREFETCH={int(prefetch)}",
                    f"-DCNPU_ATTENTION_FUSE_DECODE={int(fuse)}", "-o", image,
                    tests / "rocket_attention.S", tests / "rocket_attention.c",
                    source, firmware / "string.c"], check=True)
    for sections, output in ((["-j", ".boot"], "boot.bin"), (["-R", ".boot"], "app.bin")):
        subprocess.run([cross + "objcopy", *sections, "-O", "binary", image, directory / output], check=True)


def check_rtl(directory, log):
    text = log.read_text()
    cycles = re.findall(r"Quad segment cycles \(START to DONE poll\):\s+(\d+)", text)
    words = re.findall(r"^Quad output ([0-9a-f]+) ([0-9a-f]+)$", text, re.M)
    rocket = words and int(words[0][0], 16) == 0x200000048
    if "*** PASSED ***" not in text or (not rocket and
            (len(cycles) != 1 or "output and ACK checks passed" not in text)):
        raise ValueError("RTL did not complete its checked four-core job")
    if rocket:
        prepare, bind, device, total = [int(value, 16) for _, value in words[:4]]
        words = words[4:]
        print(f"Rocket rdcycle: prepare {prepare}, bind {bind}, submit through ACK {device}, total {total}")
    expected = np.fromfile(directory / "expected.fp16", dtype="<f2")
    addresses = [int(address, 16) for address, _ in words]
    if not addresses or addresses != list(range(addresses[0], addresses[0] + expected.nbytes, 8)):
        raise ValueError("missing or out-of-order RTL output")
    actual = np.frombuffer(b"".join(struct.pack("<Q", int(data, 16)) for _, data in words), "<f2")
    np.testing.assert_allclose(actual, expected, atol=0.0003, rtol=0.02)
    (directory / "actual.fp16").write_bytes(actual.tobytes())
    timing = f", START to DONE {cycles[0]} cycles" if cycles else ""
    print(f"Verilator output and ACK verified{timing}, "
          f"max error {np.max(np.abs(actual.astype('f4') - expected)):.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--check-log", type=Path)
    parser.add_argument("--prefix", type=int, default=127)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--shapes", type=int, choices=range(4), default=0)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument("--rocket", action="store_true")
    parser.add_argument("--warm-cache", action="store_true")
    args = parser.parse_args()
    if args.check_log:
        check_rtl(args.directory, args.check_log)
    else:
        if not args.target:
            parser.error("--target is required to generate a trace")
        make_trace(args.directory, Target.load(args.target), args.prefix, args.rows, args.shapes, not args.serial, not args.unfused, args.rocket, args.warm_cache)
