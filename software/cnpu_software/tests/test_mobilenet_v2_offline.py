import unittest

import numpy as np

from offline.backend.kernels import convolution, matmul, pooling
from offline.backend.program import INPUT, OUTPUT, WEIGHTS, WORK, Program
from cnpu_fixtures import decode, quad
from offline.sim.interpreter import Interpreter


class MobileNetV2Programs(unittest.TestCase):
    def setUp(self):
        self.target = quad()
        self.weights = bytearray()

    def append_weights(self, data):
        offset = len(self.weights)
        self.weights.extend(data)
        self.weights.extend(bytes(-len(data) % self.target.dma_beat))
        return offset

    def pack(self, tensor, values):
        physical = np.zeros((tensor.rows, tensor.pitch(self.target) // 2), dtype="<f2")
        physical[:, :tensor.cols] = values.reshape(tensor.rows, tensor.cols)
        return physical.tobytes()

    def run_program(self, program, src, dst, values, work=b""):
        output = bytearray(dst.size(self.target))
        machine = Interpreter(self.target, (self.weights, self.pack(src, values), work, output))
        machine.execute(decode(machine, program))
        return np.frombuffer(output, dtype="<f2").reshape(dst.rows, -1)[:, :dst.cols]

    def test_spatial_and_depthwise_borders_and_channel_tail(self):
        h, w = 5, 7
        for depthwise in (False, True):
            for stride in (1, 2):
                with self.subTest(depthwise=depthwise, stride=stride):
                    ic, oc = (24, 24) if depthwise else (3, 16)
                    shape = ((h + stride - 1) // stride, (w + stride - 1) // stride)
                    src = matmul.Tensor(h * w, ic, INPUT)
                    dst = matmul.Tensor(shape[0] * shape[1], oc, OUTPUT)
                    values = (np.arange(h * w * ic).reshape(h, w, ic) % 11 - 5).astype("<f2")
                    filters = (np.arange(oc * (1 if depthwise else ic) * 9) % 7 - 3).astype("<f2")
                    filters = filters.reshape(oc, -1, 3, 3)
                    bias = (np.arange(oc) % 5 - 2).astype("<f2")
                    program = Program(self.target)
                    convolution.emit(program, self.append_weights, src, dst, hw=(h, w), stride=stride,
                                     depthwise=depthwise, weight=filters.tobytes(), bias=bias.tobytes(),
                                     postprocess="relu6")
                    panels = dst.pitch(self.target) // self.target.dma_beat
                    self.assertEqual(sum(kind == WEIGHTS for _, kind, _ in program.relocations), panels)
                    self.assertEqual(sum(kind == INPUT for _, kind, _ in program.relocations), panels * h)
                    windows = np.lib.stride_tricks.sliding_window_view(
                        np.pad(values, ((1, 1), (1, 1), (0, 0))), (3, 3), axis=(0, 1))
                    windows = windows[::stride, ::stride].astype(np.float32)
                    if depthwise:
                        expected = np.einsum("hwcij,cij->hwc", windows, filters[:, 0])
                    else:
                        expected = np.einsum("hwcij,ocij->hwo", windows, filters)
                    expected = np.clip(expected + bias, 0, 6).reshape(dst.rows, oc)
                    np.testing.assert_array_equal(self.run_program(program, src, dst, values), expected)

    def test_k_major_panel_preserves_feature_and_output_tails(self):
        k, padded, lanes, cols, valid = 7, 8, 8, 32, 19
        weights = (np.arange(valid * k).reshape(valid, k) % 7 - 3).astype("<f2")
        bias = np.arange(valid, dtype="<f2")
        packed, _ = matmul.pack_panel(weights.tobytes(), bias.tobytes(), k, padded, 0, cols, valid, lanes)
        arranged = np.frombuffer(packed, dtype="<f2").reshape(cols // lanes, padded, lanes)
        columns = arranged.transpose(0, 2, 1).reshape(cols, padded)
        np.testing.assert_array_equal(columns[:valid, :k], weights)
        self.assertFalse(columns[valid:].any())
        self.assertFalse(columns[:, k:].any())

        src, dst = matmul.Tensor(5, k, INPUT), matmul.Tensor(5, valid, OUTPUT)
        values = (np.arange(src.rows * k).reshape(src.rows, k) % 5 - 2).astype("<f2")
        program = Program(self.target)
        matmul.emit(program, self.append_weights, src, dst, weight=weights.tobytes(), bias=bias.tobytes())
        np.testing.assert_array_equal(self.run_program(program, src, dst, values), values @ weights.T + bias)

    def test_pointwise_residual_after_fp16_rounding(self):
        src = matmul.Tensor(1, 3, INPUT)
        dst = matmul.Tensor(1, 2, OUTPUT)
        residual = matmul.Tensor(1, 2, WORK)
        x = np.array([[2048, 1, 0]], dtype="<f2")
        weight = np.array([[1, 1, 0], [0, 1, 0]], dtype="<f2")
        bias = np.zeros(2, dtype="<f2")
        skip = np.array([[-2048, -2]], dtype="<f2")
        program = Program(self.target)
        matmul.emit(program, self.append_weights, src, dst, weight=weight.tobytes(),
                    bias=bias.tobytes(), postprocess="add", residual=residual)
        np.testing.assert_array_equal(self.run_program(program, src, dst, x, self.pack(residual, skip)), [[0, -1]])

    def test_average_pool_preserves_fp32_sum(self):
        src = matmul.Tensor(3, 20, INPUT)
        dst = matmul.Tensor(1, 20, OUTPUT)
        x = np.repeat(np.array([[2048], [1], [-2048]], dtype="<f2"), 20, axis=1)
        program = Program(self.target)
        pooling.emit(program, src, dst)
        np.testing.assert_array_equal(self.run_program(program, src, dst, x),
                                      x.mean(axis=0, dtype=np.float32, keepdims=True).astype("<f2"))
