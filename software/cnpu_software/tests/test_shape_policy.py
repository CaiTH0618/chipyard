"""Shaped instruction selection and bank-reuse correctness on constrained targets."""
from dataclasses import replace
import unittest

import numpy as np

from cnpu_fixtures import decode, quad
from offline.analyze import measure
from offline.backend.contract import SHAPED_PROGRAM_TAG, SHAPES
from offline.backend.kernels.attention import causal_grouped, shaped_attention
from offline.backend.kernels.matmul import Tensor, emit
from offline.backend.kernels.streamed_matmul import PackedWeight, emit as streamed
from offline.backend.program import INPUT, OUTPUT, WORK, Program
from offline.backend.target import align
from offline.backend.tiling import Tile
from offline.sim.interpreter import Interpreter


def shaped(spad):
    return replace(quad(), config="QuadShapedCNPUConfig", mxu_shape=SHAPES[0],
                   program_tag=SHAPED_PROGRAM_TAG, spad_bytes=spad)


class ShapePolicyTest(unittest.TestCase):
    def test_streamed_projection_shares_packed_input_between_output_panels(self):
        target = shaped(128 << 10)
        rows, cols, depth = 7, 192, 1024
        rng = np.random.default_rng(31)
        inputs = rng.uniform(-1, 1, (rows, depth)).astype("<f2")
        filters = rng.uniform(-1, 1, (cols, depth)).astype("<f2")
        src, dst = Tensor(rows, depth, INPUT), Tensor(rows, cols, OUTPUT)
        outputs, packing = [], []
        for policy in ("fixed", "adaptive"):
            weights, output = bytearray(), bytearray(dst.size(target))

            def append(data, *, packed=False):
                offset = align(len(weights), 64)
                weights.extend(bytes(offset - len(weights)))
                weights.extend(data)
                return offset

            program = Program(target, shape_policy=policy)
            streamed(program, append, src, dst, Tile(0, rows, 0, cols), PackedWeight(filters))
            machine = Interpreter(target, (weights, inputs.tobytes(), bytearray(), output))
            decoded = decode(machine, program)
            machine.execute(decoded)
            outputs.append(output)
            packing.append(measure(target, {0: decoded}, [len(program.seal()[0])])["mxu_single_col_k1_steps"])
        self.assertEqual(*outputs)
        self.assertEqual(packing[1], rows * depth // 32)
        self.assertLess(packing[1], packing[0])

    def test_resident_projection_keeps_separate_pool_maxima(self):
        target = shaped(128 << 10)
        rows, cols, depth = 67, 144, 64
        rng = np.random.default_rng(29)
        inputs = rng.uniform(-1, 1, (rows, depth)).astype("<f2")
        filters = rng.uniform(-1, 1, (cols, depth)).astype("<f2")
        src, dst = Tensor(rows, depth, INPUT), Tensor(1, cols, OUTPUT)
        outputs, packing = [], []
        for policy in ("fixed", "adaptive"):
            weights, output = bytearray(), bytearray(dst.size(target))

            def append(data):
                offset = align(len(weights), 64)
                weights.extend(bytes(offset - len(weights)))
                weights.extend(data)
                return offset

            program = Program(target, shape_policy=policy)
            emit(program, append, src, dst, weight=filters.tobytes(), postprocess="relu_max")
            machine = Interpreter(target, (weights, inputs.tobytes(), bytearray(), output))
            decoded = decode(machine, program)
            machine.execute(decoded)
            outputs.append(output)
            packing.append(measure(target, {0: decoded}, [len(program.seal()[0])])["mxu_single_col_k1_steps"])
        self.assertEqual(*outputs)
        self.assertLess(packing[1], packing[0])

    def test_matmul_reuse_and_split_k_preserve_output(self):
        for rows, cols, k in ((1, 128, 85), (43, 64, 67), (1, 128, 523), (43, 64, 320), (7, 128, 320),
                              (65, 144, 96), (65, 192, 768), (65, 192, 1536)):
            with self.subTest(rows=rows, cols=cols, k=k):
                outputs, footprints = [], []
                postprocess = "relu" if k <= 512 or rows == 1 else None
                for spad, policy, enabled in ((64 << 10, "fixed", False),
                                                (64 << 10, "fixed", True),
                                                (128 << 10, "fixed", True),
                                                (128 << 10, "adaptive", True),
                                                (256 << 10, "adaptive", True)):
                    target = shaped(spad)
                    rng = np.random.default_rng(18)
                    src, dst = Tensor(rows, k, INPUT), Tensor(rows, cols, OUTPUT)
                    raw = np.zeros((rows, src.pitch(target) // 2), dtype="<f2")
                    raw[:, :k] = rng.uniform(-1, 1, (rows, k))
                    w = rng.uniform(-0.5, 0.5, (cols, k)).astype("<f2")
                    program = Program(target, shape_policy=policy, shaped_pipeline=enabled)
                    weights = bytearray()

                    def append(data):
                        offset = align(len(weights), 64)
                        weights.extend(bytes(offset - len(weights)))
                        weights.extend(data)
                        return offset

                    emit(program, append, src, dst, weight=w.tobytes(), postprocess=postprocess)
                    out = bytearray(dst.size(target))
                    machine = Interpreter(target, (weights, raw.tobytes(), bytearray(), out))
                    decoded = decode(machine, program)
                    machine.execute(decoded)
                    outputs.append(bytes(out))
                    metrics = measure(target, {0: decoded}, [len(program.seal()[0])])
                    footprints.append(metrics)
                for actual in outputs[1:]:
                    self.assertEqual(outputs[0], actual)
                self.assertEqual(footprints[2]["shape_1_runs"] + footprints[2]["shape_2_runs"], 0)
                if rows == 1:
                    self.assertGreater(footprints[3]["shape_1_runs"], 0)
                    self.assertGreater(footprints[3]["shape_2_runs"], 0)
                if k < 256:
                    self.assertLess(footprints[1]["hbm_read"], footprints[0]["hbm_read"])
                elif rows == 1:
                    self.assertGreater(footprints[1]["load_mxu_overlap"], 0)
                    self.assertGreater(footprints[2]["load_mxu_overlap"], 0)
                    self.assertLess(footprints[4]["hbm_read"], footprints[2]["hbm_read"])
                elif cols <= 64 or rows <= 32:
                    self.assertLess(footprints[2]["hbm_read"], footprints[0]["hbm_read"])
                if rows > 32 and postprocess:
                    self.assertGreater(footprints[3]["mxu_vpu_overlap"], 0)
                if rows > 32 and cols > 64:
                    self.assertLess(footprints[4]["hbm_read"], footprints[2]["hbm_read"])
                if 1 < rows < 32 and k > 256:
                    self.assertGreater(footprints[3]["hbm_load_mxu_overlap"], 0)

    def test_streamed_weights_use_contiguous_dma_per_output_tile(self):
        target = shaped(128 << 10)
        rng = np.random.default_rng(24)
        k, n = 513, 192
        src, dst = Tensor(1, k, INPUT), Tensor(1, n, OUTPUT)
        raw = np.zeros(src.pitch(target) // 2, "<f2")
        raw[:k] = rng.uniform(-1, 1, k)
        matrix = rng.uniform(-1, 1, (n, k)).astype("<f2")
        outputs = []
        for enabled in (False, True):
            weights = bytearray()

            def append(data, *, packed=False):
                offset = align(len(weights), 64)
                weights.extend(bytes(offset - len(weights)))
                weights.extend(data)
                return offset

            program = Program(target, shape_policy="adaptive", shaped_pipeline=enabled)
            streamed(program, append, src, dst, Tile(0, 1, 64, 192), PackedWeight(matrix))
            out = bytearray(dst.size(target))
            machine = Interpreter(target, (weights, raw.tobytes(), bytearray(), out))
            decoded = decode(machine, program)
            machine.execute(decoded)
            self.assertTrue(program.staged_loads)
            self.assertEqual(all(rows == 1 for _, _, _, _, rows, _ in program.staged_loads.values()), enabled)
            outputs.append(bytes(out))
        self.assertEqual(*outputs)

    def test_dynamic_transform_is_packed_once_per_output_panel(self):
        for width in (3, 64):
            with self.subTest(width=width):
                self.check_dynamic_transform(width)

    def check_dynamic_transform(self, width):
        target = shaped(64 << 10)
        rows = 65
        src, transform, dst = Tensor(rows, width, INPUT), Tensor(1, width * width, WORK), Tensor(rows, width, OUTPUT)
        raw = np.arange(rows * width, dtype="<f2").reshape(rows, width)
        matrix = np.eye(width, dtype="<f2")[::-1].copy()
        input_data = np.zeros((rows, src.pitch(target) // 2), "<f2")
        input_data[:, :width] = raw
        transform_data = matrix.tobytes().ljust(transform.pitch(target), b"\0")
        for policy, pipeline in (("fixed", False), ("fixed", True), ("adaptive", True)):
            weights, out = bytearray(), bytearray(dst.size(target))

            def append(data):
                offset = align(len(weights), 64)
                weights.extend(bytes(offset - len(weights)))
                weights.extend(data)
                return offset

            program = Program(target, shape_policy=policy, shaped_pipeline=pipeline)
            emit(program, append, src, dst, transform=transform)
            machine = Interpreter(target, (weights, input_data.tobytes(), transform_data, out))
            decoded = decode(machine, program)
            machine.execute(decoded)
            actual = np.frombuffer(out, "<f2").reshape(rows, dst.pitch(target) // 2)
            np.testing.assert_array_equal(actual[:, :width], raw[:, ::-1])
            np.testing.assert_array_equal(actual[:, width:], 0)
            self.assertEqual(sum(region == WORK for region, *_ in decoded.copies.values()), 1 if pipeline else 3)

    def test_full_attention_prefetch_preserves_multihead_outputs(self):
        rng = np.random.default_rng(32)
        queries, keys, head = 35, 37, 32
        cols = 2 * head
        q = rng.normal(0, 0.3, (queries, cols)).astype("<f2")
        k, v = (rng.normal(0, 0.3, (keys, cols)).astype("<f2") for _ in range(2))
        outputs = []
        for budget, pipeline in ((24 << 10, False), (24 << 10, True), (16 << 10, True)):
            target = shaped(budget)
            weights = bytearray()

            def append(data):
                offset = len(weights)
                weights.extend(data)
                return offset

            dst = Tensor(queries, cols, OUTPUT)
            program = Program(target, shaped_pipeline=pipeline, shape_policy="adaptive")
            shaped_attention(program, append, Tensor(queries, cols, INPUT), Tensor(keys, cols, WORK),
                             Tensor(keys, cols, WORK, k.nbytes), dst, Tile(0, queries, 0, cols), head)
            out = bytearray(dst.size(target))
            machine = Interpreter(target, (weights, q.tobytes(), k.tobytes() + v.tobytes(), out))
            decoded = decode(machine, program)
            machine.execute(decoded)
            metrics = measure(target, {0: decoded}, [len(program.seal()[0])])
            self.assertEqual(metrics["mxu_vpu_overlap"] > 0, pipeline and budget == 24 << 10)
            outputs.append(bytes(out))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_grouped_attention_masks_across_kv_panels(self):
        prefix, queries, heads, width = 133, 5, 4, 64
        target = shaped(128 << 10)
        rng = np.random.default_rng(16)
        q = rng.normal(0, 0.4, (queries, heads * width)).astype("<f2")
        k, v = (rng.normal(0, 0.4, (prefix + queries, width)).astype("<f2") for _ in range(2))
        work = k.tobytes() + v.tobytes()

        def append(data):
            offset = len(weights)
            weights.extend(data)
            return offset

        destination = Tensor(queries, heads * width, OUTPUT)
        results, traffic = [], []
        for pipeline in (False, True):
            weights = bytearray()
            program = Program(target, shape_policy="adaptive", shaped_pipeline=pipeline)
            causal_grouped(program, append, Tensor(queries, heads * width, INPUT),
                           Tensor(len(k), width, WORK), Tensor(len(v), width, WORK, k.nbytes),
                           destination, Tile(0, queries, 0, heads * width),
                           head_dim=width, group_size=heads, prefix=prefix)
            out = bytearray(destination.size(target))
            machine = Interpreter(target, (weights, q.tobytes(), work, out))
            decoded = decode(machine, program)
            machine.execute(decoded)
            results.append(out)
            traffic.append(measure(target, {0: decoded}, [len(program.seal()[0])])["hbm_read"])
        self.assertEqual(*results)
        self.assertLess(traffic[1], traffic[0])
        actual = np.frombuffer(out, "<f2").reshape(queries, heads, width)
        for i, query in enumerate(q.astype("f4").reshape(queries, heads, width)):
            stop = prefix + i + 1
            scores = query @ k[:stop].astype("f4").T / np.sqrt(width)
            probs = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(actual[i], probs @ v[:stop].astype("f4"), atol=0.0003, rtol=0.015)


if __name__ == "__main__":
    unittest.main()
