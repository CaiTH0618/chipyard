"""Offline tests for the packer and compiled instruction streams."""
from array import array
import json
import math
from pathlib import Path
from itertools import product
import os
import struct
import tempfile
import unittest

from build_assets import pack_input, packed_parameters
from compile_model import INPUT, OUTPUT, SPAD, WEIGHTS, WORK, ZERO, Program, Tensor, avgpool, conv, elementwise, maxpool
from reference import fp32, mxu_dot

HALF = struct.Struct("<e")
QWORD = struct.Struct("<Q")


def bundle_dir(model):
    root = os.environ.get("CNPU_TEST_BUNDLES")
    return Path(root) / model if root else Path(__file__).resolve().parents[1] / f"vcu128_cnpu_{model}" / "build"


def has_v2_bundle(bundle):
    if not (bundle / "model.json").is_file():
        return False
    with (bundle / "programs.bin").open("rb") as stream:
        return stream.read(6) == b"CNPU\x02\x00"


def entries(image):
    magic, version, count, directory, reserved = struct.unpack_from("<4sHHII", image)
    assert (magic, version, count, directory, reserved) == (b"CNPU", 2, 4, 16, 0)
    return [struct.unpack_from("<HHIII", image, directory + i * 16) for i in range(count)]


def run_reference(program, memory):
    """Execute generated words serially within each stream, respecting WAIT/POST."""
    image, _, _ = program.seal()
    offsets = [[start, start + size] for _, _, start, size, _ in entries(image)]
    counters = [[0] * 8 for _ in offsets]
    spad = bytearray(SPAD)
    cfg = [0] * 5
    registers = {}
    tables = {}
    c = [[0] * 4 for _ in range(4)]
    acc = []

    def read(base, count):
        return [x[0] for x in HALF.iter_unpack(spad[base:base + count * 2])]

    def write(base, values):
        for i, value in enumerate(values):
            HALF.pack_into(spad, base + i * 2, value)

    while any(pc < end for pc, end in offsets):
        made_progress = False
        for i, (pc, end) in enumerate(offsets):
            if pc == end:
                continue
            instruction, = QWORD.unpack_from(image, pc)
            op, p = instruction & 255, instruction >> 8
            if op == 0x10:
                if counters[p & 0xffff][(p >> 16) & 255] < p >> 24:
                    continue
            elif op == 0x18:
                counters[i][p] += 1
            elif 0x20 <= op <= 0x24:
                token, local, size = struct.unpack_from("<QII", image, p)
                region, bus = token >> 56, token & ((1 << 56) - 1)
                dims = [struct.unpack_from("<HHI", image, p + 16 + 8 * j)
                        for j in range(op - 0x20)]
                for indices in product(*(range(dim[0]) for dim in reversed(dims))):
                    l = local + sum(j * ss * 16 for j, (_, ss, _) in zip(reversed(indices), dims))
                    b = bus + sum(j * bs * 16 for j, (_, _, bs) in zip(reversed(indices), dims))
                    assert l + size <= len(spad) and b + size <= len(memory[region])
                    if i == 0:
                        spad[l:l + size] = memory[region][b:b + size]
                    else:
                        memory[region][b:b + size] = spad[l:l + size]
            elif op == 0x41:
                cfg[p & 255] = p >> 8
            elif op == 0x30:
                c = [read((p & 0xfffff) + (0 if (p >> 20) == 1 else row * 8), 4)
                     for row in range(4)]
            elif op == 0x40:
                a, b, k = p & 0xfffff, (p >> 20) & 0xfffff, p >> 40
                for row in range(4):
                    for col in range(4):
                        for start in range(0, k, 4):
                            if cfg[0] == 1:
                                av = [read(a + row * cfg[1] + j * cfg[2], 1)[0]
                                      for j in range(start, min(k, start + 4))]
                                bv = [read(b + col * cfg[3] + j * cfg[4], 1)[0]
                                      for j in range(start, min(k, start + 4))]
                            else:
                                valid = min(4, k - start)
                                av = read(a + start * 8 + row * 8, valid)
                                bv = read(b + start * 8 + col * 8, valid)
                            values = [fp32(x * y) for x, y in zip(av, bv, strict=True)]
                            left = fp32(sum(values[:2]))
                            right = fp32(sum(values[2:]))
                            c[row][col] = fp32(c[row][col] + fp32(left + right))
            elif op == 0x50:
                for row in range(4):
                    write((p & 0xfffff) + row * ((p >> 22) if (p >> 20) & 1 else 8), c[row])
            elif op == 0x78:
                base = p >> 24
                tables[p & 1] = spad[base:base + 1040]
            elif op == 0x80:
                x, y, gamma, beta, cols, rows, stride, eps, flags, _ = struct.unpack_from(
                    "<IIIIHHIfHH", spad, p >> 24)
                assert flags == 3
                for row in range(rows):
                    values = read(x + row * stride, cols)
                    mean = fp32(sum(values) / cols)
                    centered = [fp32(value - mean) for value in values]
                    variance = fp32(sum(fp32(value * value) for value in centered) / cols)
                    inv = fp32(1 / fp32(math.sqrt(fp32(variance + eps))))
                    write(y + row * stride, [fp32(fp32(fp32(value * inv) * g) + b)
                                             for value, g, b in zip(centered, read(gamma, cols),
                                                                    read(beta, cols), strict=True)])
            else:
                dst, vl, wide = p & 63, (p >> 6) & 0xffff, (p >> 22) & 1
                upper = p >> 24
                a, b, rhs_mode = upper & 63, (upper >> 6) & 63, (upper >> 14) & 3
                if op == 0x60:
                    registers[dst] = list(struct.unpack_from(f"<{vl}{'f' if wide else 'e'}", spad, upper))
                elif op == 0x61:
                    struct.pack_into(f"<{vl}{'f' if wide else 'e'}", spad, upper, *registers[dst][:vl])
                elif op == 0x62:
                    value, = struct.unpack("<f" if wide else "<e",
                                           struct.pack("<I" if wide else "<H", upper))
                    registers[dst] = [value] * vl
                elif op == 0x63:
                    registers[dst] = [fp32(x) if wide else struct.unpack("<e", struct.pack("<e", x))[0]
                                      for x in registers[a][:vl]]
                elif op == 0x79:
                    table = tables[(upper >> 6) & 1]
                    lo, step, flags, below, above = struct.unpack_from("<hbBHH", table)
                    values = []
                    for value in registers[a][:vl]:
                        q = math.ldexp(value, -step)
                        segment = math.floor(q) - lo
                        if value == 0 and flags & 32:
                            result = value
                        elif segment < 0:
                            result = value if flags & 2 else HALF.unpack(struct.pack("<H", below))[0]
                        elif segment >= 256:
                            result = value if flags & 8 else HALF.unpack(struct.pack("<H", above))[0]
                        else:
                            left, right = struct.unpack_from("<ee", table, 16 + 4 * segment)
                            frac = math.floor((q - math.floor(q)) * 2**24) / 2**24
                            result = left if flags & 1 else fp32(left + frac * (right - left))
                        values.append(HALF.unpack(HALF.pack(result))[0])
                    registers[dst] = values
                elif op == 0x7a:
                    registers[dst] = [fp32(1 / fp32(math.sqrt(value))) for value in registers[a][:vl]]
                elif op in (0x68, 0x69, 0x6a, 0x6b, 0x6c):
                    combine = {0x68: lambda x,y: x+y, 0x69: lambda x,y: x-y,
                               0x6a: lambda x,y: x*y, 0x6b: min, 0x6c: max}[op]
                    rhs = ([0.0]*vl if rhs_mode == 2 else
                           registers[b]*vl if rhs_mode == 1 else registers[b][:vl])
                    registers[dst] = [fp32(combine(x,y)) if wide else combine(x,y)
                                      for x,y in zip(registers[a][:vl], rhs, strict=True)]
                else:
                    raise AssertionError(f"unexpected opcode {op:#x}")
            offsets[i][0] += 8
            made_progress = True
        assert made_progress, "WAIT cycle"
    return memory[OUTPUT]


def flat_half(values):
    return b"".join(HALF.pack(x) for x in values)


class CompilerTests(unittest.TestCase):
    def test_stem_input_layout(self):
        source = struct.pack("<6H", 1, 2, 3, 4, 5, 0x8000)
        expected = (1, 3, 5, 0, 0, 0, 0, 0, 2, 4, 0x8000, 0, 0, 0, 0, 0)
        self.assertEqual(struct.unpack("<16H", pack_input(source, 2)), expected)

    def test_conv_stride2_padding_and_tail(self):
        src, dst = Tensor(3, 9, 3, INPUT), Tensor(2, 5, 16, OUTPUT)
        layer = {"name": "mock", "type": "conv2d", "parameters": {
            "weight": {"file": "w", "shape": [16, 3, 3, 3], "dtype": "float16"},
            "bias": {"file": "b", "shape": [16], "dtype": "float16"}}}
        weight = lambda n, c, y, x: (n + c + y + x) % 5 - 2
        activation = lambda y, x, c: (y + x * 2 + c) % 5 - 2 if 0 <= y < 3 and 0 <= x < 9 else 0
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "w").write_bytes(flat_half(weight(n, c, y, x) for n in range(16)
                                                     for c in range(3) for y in range(3) for x in range(3)))
            (directory / "b").write_bytes(flat_half(range(16)))
            packed = bytearray()
            offsets = []
            for b, bias in packed_parameters(directory, layer, 3, 3, 3, 16):
                offsets.append((len(packed), len(packed) + len(b)))
                packed.extend(b + bias[:8] + bytes(8) + bias[8:] + bytes(8))
        p = Program()
        conv(p, src, dst, (3, 3), (2, 2), (1, 1), offsets)
        x = flat_half(activation(y, x, c) if c < 3 else 0
                      for y in range(src.h) for x in range(src.w) for c in range(8))
        target = bytearray(b"\xaa" * (dst.size + 16))
        actual = run_reference(p, {WEIGHTS: packed, ZERO: bytes(SPAD), INPUT: x, OUTPUT: target})
        expected = [n + sum(activation(y*2 + r - 1, x*2 + s - 1, c) * weight(n, c, r, s)
                            for r in range(3) for s in range(3) for c in range(3))
                    for y in range(dst.h) for x in range(dst.w) for n in range(16)]
        self.assertEqual(actual, flat_half(expected) + b"\xaa" * 16)

    def test_max_padding_and_fp32_average(self):
        src, dst = Tensor(3, 5, 8, INPUT), Tensor(2, 3, 8, OUTPUT)
        p = Program()
        maxpool(p, src, dst, (3, 3), (2, 2), (1, 1))
        x = flat_half(-pixel - c - 1 for pixel in range(15) for c in range(8))
        output = run_reference(p, {INPUT: x, OUTPUT: bytearray(dst.size)})
        self.assertEqual(output, flat_half(-max(0, 2*y-1)*5 - max(0, 2*x-1)-c-1
                                           for y in range(2) for x in range(3) for c in range(8)))
        src, dst = Tensor(7, 7, 40, INPUT), Tensor(1, 1, 40, OUTPUT)
        p = Program()
        avgpool(p, src, dst)
        output = run_reference(p, {INPUT: flat_half([2000] * (src.size // 2)), OUTPUT: bytearray(dst.size)})
        self.assertEqual(output, flat_half([2000] * 40))

    def test_elementwise_chunk_and_tail(self):
        a = Tensor(1, 521, 8, INPUT)
        b = Tensor(1, 521, 8, INPUT, a.size)
        c = Tensor(1, 521, 8, WORK)
        out = Tensor(1, 521, 8, OUTPUT)
        values = [-3.0, 1.0] * (a.size // 4)
        memory = {INPUT: flat_half(values + [2.0] * len(values)),
                  WORK: bytearray(c.size), OUTPUT: bytearray(out.size)}
        for src, dst, op in (([a, b], c, 0x68), ([c], out, 0x6c)):
            p = Program()
            elementwise(p, src, dst, op)
            run_reference(p, memory)
        self.assertEqual(memory[OUTPUT], flat_half([0, 3] * (a.size // 4)))

    def test_reference_accumulates_in_fp32(self):
        self.assertEqual(mxu_dot(0, [[2000] * 49], [[1 / 64] * 49]), 1531.0)

    def test_full_bundle_descriptors(self):
        bundle = bundle_dir("resnet50")
        if not has_v2_bundle(bundle):
            self.skipTest("build the exported model with program format 2 to audit generated descriptors")
        model = json.loads((bundle / "model.json").read_text())
        weights = (bundle / "weights.bin").stat().st_size
        relocs = array("I")
        with (bundle / "relocations.bin").open("rb") as offsets:
            relocs.frombytes(offsets.read())
        with (bundle / "programs.bin").open("rb") as programs:
            for op in model["operations"]:
                programs.seek(op["offset"])
                image = programs.read(op["bytes"])
                directory = entries(image)
                descriptor_start = max(start + size for _, _, start, size, _ in directory)
                found = set()
                for stream, (_, _, start, size, _) in enumerate(directory):
                    for (instruction,) in QWORD.iter_unpack(image[start:start + size]):
                        opcode, offset = instruction & 255, instruction >> 8
                        if opcode not in (0x20, 0x21):
                            continue
                        found.add(offset)
                        self.assertGreaterEqual(offset, descriptor_start)
                        token, local, length = struct.unpack_from("<QII", image, offset)
                        region, bus = token >> 56, token & ((1 << 56) - 1)
                        count, ss, bs = (1, 0, 0)
                        if opcode == 0x21:
                            count, ss, bs = struct.unpack_from("<HHI", image, offset + 16)
                        self.assertEqual((bus | local | length) % 16, 0)
                        self.assertLessEqual(local + length + (count - 1) * ss * 16, SPAD)
                        self.assertLessEqual(bus + length + (count - 1) * bs * 16,
                                             [weights, SPAD, model["input_bytes"], 2000, model["work_bytes"]][region])
                        if stream == 3:
                            self.assertIn(region, (WORK, OUTPUT))
                first = op["relocation"]
                self.assertEqual(found, set(relocs[first:first + op["relocations"]]), op["name"])


if __name__ == "__main__":
    unittest.main()
