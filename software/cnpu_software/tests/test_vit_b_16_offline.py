from dataclasses import replace
import math
import unittest

import numpy as np

from cnpu_fixtures import bind, decode, quad
from offline.backend.binder import Lease
from offline.backend.kernels import attention, feed_forward, matmul
from offline.backend.program import INPUT, OUTPUT, SHARED_BUS, WEIGHTS, WORK, Program
from offline.backend.segments import place_activations
from offline.backend.tiling import Tile
from offline.models import vit_b_16
from offline.sim.interpreter import Interpreter


class ViTB16Kernels(unittest.TestCase):
    def setUp(self):
        self.weights = bytearray()

    def append(self, data):
        start = len(self.weights)
        self.weights.extend(data)
        self.weights.extend(bytes(-len(data) % 64))
        return start

    def test_mlp_input_fills_a_lease_smaller_than_one_tensor(self):
        target = quad()
        norm = vit_b_16.Stage("norm", [], ["src"], 197, 768, "layer_norm")
        mlp = vit_b_16.Stage("mlp", [], ["norm"], 197, 768, "mlp")
        tensors = {
            "norm": matmul.Tensor(197, 768, WORK),
            "mlp": matmul.Tensor(197, 768, OUTPUT),
            "mlp.partial": matmul.Tensor(197, 1536, WORK, offset=197 * 1536),
        }
        placements, peak = place_activations([norm, mlp], tensors, target, {"mlp"}, 256 * 1024)
        self.assertEqual(placements["norm"].shared_rows, 170)
        self.assertEqual(peak, 170 * 1536)
        self.assertNotIn("mlp.partial", placements)

    def test_patch_order_matches_folded_convolution_weights(self):
        image = np.arange(3 * 224 * 224, dtype=np.int32).reshape(3, 224, 224)
        image = (image % 953).astype("<f2")
        expected = np.stack([image[:, y:y + 16, x:x + 16].ravel()
                             for y in range(0, 224, 16) for x in range(0, 224, 16)])
        np.testing.assert_array_equal(vit_b_16.patch_rows(image.tobytes()), expected)

    def test_split_k_keeps_accumulator_wide_across_panels(self):
        target = replace(quad(), spad_bytes=16 * 1024)
        src, dst = matmul.Tensor(3, 768, INPUT), matmul.Tensor(3, 17, OUTPUT)
        values = np.zeros((src.rows, src.cols), "<f2")
        values[:, [0, 1, -1]] = [2048, 1, -2048]
        weight = np.ones((dst.cols, src.cols), "<f2")
        bias = np.arange(dst.cols, dtype="<f2")
        program = Program(target)
        matmul.emit(program, self.append, src, dst, weight=weight.tobytes(), bias=bias.tobytes())
        output = bytearray(dst.size(target))
        machine = Interpreter(target, (self.weights, values.tobytes(), b"", output))
        machine.execute(decode(machine, program))
        expected = values.astype(np.float32) @ weight.astype(np.float32).T + bias
        np.testing.assert_array_equal(np.frombuffer(output, "<f2").reshape(dst.rows, -1)[:, :dst.cols], expected)

    def test_full_k_weight_panels_are_loaded_once_with_128_kib(self):
        target = replace(quad(), spad_bytes=128 * 1024)
        src, dst = matmul.Tensor(9, 3072, INPUT), matmul.Tensor(9, 32, OUTPUT)
        rng = np.random.default_rng(12)
        values = rng.integers(-2, 3, size=(src.rows, src.cols)).astype("<f2")
        weight = rng.integers(-2, 3, size=(dst.cols, src.cols)).astype("<f2")
        bias = np.arange(dst.cols, dtype="<f2")
        program = Program(target)
        matmul.emit(program, self.append, src, dst, weight=weight.tobytes(), bias=bias.tobytes())
        output = bytearray(dst.size(target))
        machine = Interpreter(target, (self.weights, values.tobytes(), b"", output))
        image = decode(machine, program)
        weight_bytes = sum(size * rows for region, _, _, size, rows, _, _ in image.copies.values()
                           if region == WEIGHTS)
        self.assertEqual(weight_bytes, weight.nbytes + bias.nbytes)
        machine.execute(image)
        expected = values.astype(np.float32) @ weight.astype(np.float32).T + bias
        np.testing.assert_array_equal(np.frombuffer(output, "<f2").reshape(expected.shape), expected)

    def test_attention_two_heads_with_partial_query_tile(self):
        target = quad()
        keys, heads, dim = 35, 2, 64
        x = np.random.default_rng(23).uniform(-0.5, 0.5, (3, keys, heads * dim)).astype("<f2")
        q, k, v = (matmul.Tensor(keys, heads * dim, INPUT, index * x[0].nbytes) for index in range(3))
        dst = matmul.Tensor(keys, heads * dim, OUTPUT)
        program = Program(target)
        attention.emit(program, self.append, q, k, v, dst, Tile(0, keys, 0, heads * dim), head_dim=dim)
        output = bytearray(dst.size(target))
        machine = Interpreter(target, (self.weights, x.tobytes(), b"", output))
        machine.execute(decode(machine, program))
        q_values, k_values, v_values = x.reshape(3, keys, heads, dim).transpose(0, 2, 1, 3).astype(np.float32)
        scores = q_values @ k_values.transpose(0, 2, 1) / 8
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        expected = (prob @ v_values).transpose(1, 0, 2).ravel()
        np.testing.assert_allclose(np.frombuffer(output, "<f2"), expected, atol=0.0005, rtol=0)

    def test_fused_mlp_keeps_expansion_local_with_private_and_shared_partials(self):
        target = replace(quad(), spad_bytes=16 * 1024)
        rows, cols, hidden = 37, 64, 384
        src = matmul.Tensor(rows, cols, INPUT)
        dst = matmul.Tensor(rows, cols, OUTPUT)
        rng = np.random.default_rng(27)
        values = rng.uniform(-0.5, 0.5, (rows, cols)).astype("<f2")
        up = rng.uniform(-0.2, 0.2, (hidden, cols)).astype("<f2")
        down = rng.uniform(-0.2, 0.2, (cols, hidden)).astype("<f2")
        up_bias = rng.uniform(-0.2, 0.2, hidden).astype("<f2")
        down_bias = rng.uniform(-0.2, 0.2, cols).astype("<f2")
        expanded = (values.astype(np.float32) @ up.astype(np.float32).T + up_bias).astype("<f2")
        activated = np.fromiter((0.5 * x * math.erfc(-x / math.sqrt(2)) for x in expanded.flat),
                                dtype="<f2", count=expanded.size).reshape(expanded.shape)
        expected = activated.astype(np.float32) @ down.astype(np.float32).T + down_bias
        for region in (WORK, SHARED_BUS):
            with self.subTest(region=region):
                self.weights = bytearray()
                partial = matmul.Tensor(rows, 2 * cols, region)
                program = Program(target)
                feed_forward.emit(program, self.append, src, dst, partial, Tile(0, rows, 0, cols),
                                  up=(up.tobytes(), up_bias.tobytes()), down=(down.tobytes(), down_bias.tobytes()))
                output = bytearray(dst.size(target))
                scratch = bytearray(partial.size(target))
                machine = Interpreter(target, (self.weights, values.tobytes(), scratch, output))
                if region == SHARED_BUS:
                    binary, relocations = program.seal()
                    bound = bind(binary, relocations, dict(enumerate(machine.bases)))
                    lease = Lease(target.shared_spm_base, len(scratch))
                    bound.bind_lease(target, lease, 0, 0)
                    image = machine.decode(bound.image, bound.hbm_sites, lease=lease, local_sites=bound.local_sites)
                else:
                    image = decode(machine, program)
                accesses_partial = any(actual == region for actual, *_ in image.copies.values())
                self.assertEqual(accesses_partial, region == SHARED_BUS)
                temporary = [(WORK, 0, len(scratch))] if region == WORK else []
                machine.audit_group({0: image}, OUTPUT, 0, len(output),
                                    inputs=[(WEIGHTS, 0, len(self.weights)), (INPUT, 0, values.nbytes), *temporary],
                                    temporaries=temporary)
                machine.execute(image)
                np.testing.assert_allclose(np.frombuffer(output, "<f2").reshape(rows, cols), expected,
                                           atol=0.003, rtol=0)
