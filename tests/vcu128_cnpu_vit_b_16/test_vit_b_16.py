"""Offline checks of host packing, generated attention words and full-bundle DMA."""
import array
import io
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from compile_vit_b_16 import row_norm
from layout import IMAGE, IMAGE_BYTES, PATCH, PATCH_WIDTH, PATCHES, pack_patches
from attention import attention, exp_table
from kernels import Buffer, INPUT, OUTPUT, SPAD, WEIGHTS, WORK, ZERO, Program
from test_resnet50 import QWORD, bundle_dir, entries, flat_half, has_v2_bundle, run_reference


class ViTTests(unittest.TestCase):
    def test_patch_input_permutation(self):
        values = array.array("H", (i % 65521 for i in range(IMAGE_BYTES // 2)))
        packed = array.array("H")
        packed.frombytes(pack_patches(values.tobytes()))
        self.assertEqual(len(packed), PATCHES * PATCH_WIDTH)
        for i in (0, 13, 14, PATCHES - 1):
            y, x = divmod(i, IMAGE // PATCH)
            for c in range(3):
                for dy in range(PATCH):
                    src = (c * IMAGE + y * PATCH + dy) * IMAGE + x * PATCH
                    dst = i * PATCH_WIDTH + (c * PATCH + dy) * PATCH
                    self.assertEqual(packed[dst:dst + PATCH], values[src:src + PATCH])
        with self.assertRaises(ValueError):
            pack_patches(b"")

    def test_attention_two_heads_and_query_tail(self):
        rows, dim, heads = 35, 8, 2
        channels = dim * heads
        matrices = [[[(r * (lane + 1) + i * lane + i * r) % 17 / 4 - 2
                      for lane in range(channels)] for r in range(rows)] for i in (1, 2, 3)]
        src = Buffer(rows, channels, INPUT)
        buffers = [Buffer(rows, channels, INPUT, i * src.size) for i in range(3)]
        dst = Buffer(rows, channels, OUTPUT)
        p = Program()
        attention(p, *buffers, dst, 0, heads, dim)
        output = run_reference(p, {INPUT: flat_half(x for matrix in matrices for row in matrix for x in row),
                                   OUTPUT: bytearray(dst.size), WEIGHTS: exp_table(), ZERO: bytes(SPAD)})
        q, k, v = matrices
        expected = []
        for row in q:
            for head in range(0, channels, dim):
                lanes = range(head, head + dim)
                scores = [sum(row[i] * key[i] for i in lanes) / 8 for key in k]
                maximum = max(scores)
                exps = [math.exp(score - maximum) for score in scores]
                expected.extend(sum(weight * value[i] for weight, value in zip(exps, v)) /
                                sum(exps) for i in lanes)
        errors = [abs(a - b) for (a,), b in zip(struct.iter_unpack("<e", output), expected, strict=True)]
        self.assertLess(max(errors), 0.003)

    def test_norm_descriptor_and_in_place_spm(self):
        cols = 8
        src, dst = Buffer(2, cols, INPUT), Buffer(2, cols, OUTPUT)
        layer = {"name": "norm", "eps": 1e-6, "parameters": {
            "weight": {"file": "gamma"}, "bias": {"file": "beta"}}}
        p = Program()
        with TemporaryDirectory() as temp:
            b = SimpleNamespace(directory=Path(temp), weights=io.BytesIO())
            (b.directory / "gamma").write_bytes(flat_half([2] * cols))
            (b.directory / "beta").write_bytes(flat_half([1] * cols))
            row_norm(p, b, layer, src, dst)
        actual = run_reference(p, {INPUT: flat_half([4] * cols + [-2, 2] * (cols // 2)),
                                   OUTPUT: bytearray(dst.size), WEIGHTS: b.weights.getvalue()})
        self.assertEqual(actual, flat_half([1] * cols + [-1, 3] * (cols // 2)))

    def test_full_export_bundle(self):
        bundle = bundle_dir("vit_b_16")
        if not has_v2_bundle(bundle):
            self.skipTest("build the real ViT export to audit the full program")
        model = json.loads((bundle / "model.json").read_text())
        relocations = array.array("I", (i for (i,) in struct.iter_unpack(
            "<I", (bundle / "relocations.bin").read_bytes())))
        bounds = [(bundle / "weights.bin").stat().st_size, SPAD,
                  model["input_bytes"], model["logits_bytes"], model["work_bytes"]]
        self.assertEqual(sum(op["kind"] == "scaled_dot_product_attention" for op in model["operations"]), 12)
        self.assertEqual(model["input_bytes"], IMAGE_BYTES)
        with (bundle / "programs.bin").open("rb") as programs:
            for op in model["operations"]:
                programs.seek(op["offset"])
                image = programs.read(op["bytes"])
                descs = set()
                directory = entries(image)
                desc_start = max(start + size for _, _, start, size, _ in directory)
                for stream, (_, _, start, size, _) in enumerate(directory):
                    for (instruction,) in QWORD.iter_unpack(image[start:start + size]):
                        opcode, desc = instruction & 255, instruction >> 8
                        if opcode not in (0x20, 0x21):
                            continue
                        self.assertGreaterEqual(desc, desc_start)
                        descs.add(desc)
                        token, local, size = struct.unpack_from("<QII", image, desc)
                        region, bus = token >> 56, token & ((1 << 56) - 1)
                        count, ss, bs = struct.unpack_from("<HHI", image, desc + 16) if opcode == 0x21 else (1, 0, 0)
                        self.assertEqual((local | size | bus) % 16, 0)
                        self.assertLessEqual(local + size + 16 * ss * (count - 1), SPAD)
                        self.assertLessEqual(bus + size + 16 * bs * (count - 1), bounds[region], op["name"])
                        if stream == 3:
                            self.assertIn(region, (OUTPUT, WORK))
                first = op["relocation"]
                self.assertEqual(descs, set(relocations[first:first + op["relocations"]]))


if __name__ == "__main__":
    unittest.main()
