from dataclasses import replace
import unittest

import numpy as np

from cnpu_fixtures import decode, quad
from offline.backend.kernels import matmul, tensor_ops, wide_convolution
from offline.backend.program import INPUT, OUTPUT, WEIGHTS, Program
from offline.backend.tiling import Tile
from offline.models import resnet50
from offline.sim.interpreter import Interpreter


class ResNet50Kernels(unittest.TestCase):
    def test_rgb_packing_leaves_one_zero_channel_per_pixel(self):
        raw = np.arange(3 * 16, dtype="<f2").reshape(3, 2, 8)
        rows, cols = resnet50.input_geometry({"input_shape": raw.shape})
        self.assertEqual((rows, cols), (2, 32))
        packed = resnet50.pack_sample(raw.tobytes(), {"rows": rows, "cols": cols, "pitch": 64})
        actual = np.frombuffer(packed, "<f2").reshape(2, 8, 4)
        np.testing.assert_array_equal(actual[:, :, :3], raw.transpose(1, 2, 0))
        np.testing.assert_array_equal(actual[:, :, 3], 0)

    def test_strided_seven_by_seven_convolution_then_maxpool(self):
        target = replace(quad(), spad_bytes=128 * 1024)
        height, width, channels, outputs = 7, 9, 3, 17
        source = matmul.Tensor(height * width, channels, INPUT)
        conv = matmul.Tensor(4 * 5, outputs, OUTPUT)
        pool = matmul.Tensor(2 * 3, outputs, OUTPUT)
        values = (np.arange(height * width * channels).reshape(height, width, channels) % 13 - 6).astype("<f2")
        weights = (np.arange(outputs * channels * 49).reshape(outputs, channels, 7, 7) % 9 - 4).astype("<f2")
        biases = np.arange(outputs, dtype="<f2")
        payload = bytearray()

        def append(data):
            start = len(payload)
            payload.extend(data)
            payload.extend(bytes(-len(data) % max(target.mxu_beats)))
            return start

        program = Program(target)
        wide_convolution.emit(program, append, source, conv, hw=(height, width), kernel=7, stride=2, padding=3,
                              weight=weights.tobytes(), bias=biases.tobytes(), relu=True,
                              tile=Tile(0, conv.rows, 0, conv.pitch(target) // 2))
        input_rows = np.zeros((source.rows, source.pitch(target) // 2), "<f2")
        input_rows[:, :channels] = values.reshape(-1, channels)
        convolution = bytearray(conv.size(target))
        machine = Interpreter(target, (payload, input_rows.tobytes(), b"", convolution))
        image = decode(machine, program)
        weight_bytes = sum(size * rows for region, _, _, size, rows, _, _ in image.copies.values()
                           if region == WEIGHTS)
        cols = conv.pitch(target) // 2
        self.assertEqual(weight_bytes, cols * (7 * 7 * source.pitch(target) + 2))
        machine.execute(image)

        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(values, ((3, 3), (3, 3), (0, 0))), (7, 7), axis=(0, 1))[::2, ::2]
        expected = np.maximum(np.einsum("hwcij,ocij->hwo", windows.astype(np.float32), weights) + biases, 0)
        actual = np.frombuffer(convolution, "<f2").reshape(4, 5, -1)[:, :, :outputs]
        np.testing.assert_array_equal(actual, expected)

        program = Program(target)
        conv_input = matmul.Tensor(conv.rows, conv.cols, INPUT)
        tensor_ops.maxpool(program, conv_input, pool, (4, 5), Tile(0, pool.rows, 0, pool.pitch(target) // 2))
        result = bytearray(pool.size(target))
        machine = Interpreter(target, (b"", convolution, b"", result))
        machine.execute(decode(machine, program))
        pooled = np.lib.stride_tricks.sliding_window_view(
            np.pad(expected, ((1, 1), (1, 1), (0, 0)), constant_values=-np.inf), (3, 3), axis=(0, 1))
        np.testing.assert_array_equal(np.frombuffer(result, "<f2").reshape(2, 3, -1)[:, :, :outputs],
                                      pooled[::2, ::2].max(axis=(-2, -1)))

    def test_large_weight_rows_are_reused_across_the_spatial_block(self):
        target = replace(quad(), spad_bytes=128 * 1024)
        height, width, channels, outputs = 7, 7, 512, 16
        src = matmul.Tensor(height * width, channels, INPUT)
        dst = matmul.Tensor(height * width, outputs, OUTPUT)
        rng = np.random.default_rng(31)
        values = rng.integers(-1, 2, size=(height, width, channels)).astype("<f2")
        weights = rng.integers(-1, 2, size=(outputs, channels, 3, 3)).astype("<f2")
        bias = np.arange(outputs, dtype="<f2")
        payload = bytearray()

        def append(data):
            start = len(payload)
            payload.extend(data)
            payload.extend(bytes(-len(data) % max(target.mxu_beats)))
            return start

        program = Program(target)
        wide_convolution.emit(program, append, src, dst, hw=(height, width), kernel=3, stride=1, padding=1,
                              weight=weights.tobytes(), bias=bias.tobytes(), relu=False,
                              tile=Tile(0, dst.rows, 0, outputs))
        result = bytearray(dst.size(target))
        machine = Interpreter(target, (payload, values.tobytes(), b"", result))
        image = decode(machine, program)
        weight_bytes = sum(size * rows for region, _, _, size, rows, _, _ in image.copies.values()
                           if region == WEIGHTS)
        self.assertEqual(weight_bytes, weights.nbytes + bias.nbytes)
        machine.execute(image)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(values, ((1, 1), (1, 1), (0, 0))), (3, 3), axis=(0, 1))
        expected = np.einsum("hwcij,ocij->hwo", windows.astype(np.float32), weights) + bias
        np.testing.assert_array_equal(np.frombuffer(result, "<f2").reshape(expected.shape), expected)

    def test_downsample_reads_each_sampled_pixel_once_across_output_panels(self):
        target = replace(quad(), spad_bytes=128 * 1024)
        height, width, channels, outputs = 17, 13, 512, 80
        src = matmul.Tensor(height * width, channels, INPUT)
        dst = matmul.Tensor(9 * 7, outputs, OUTPUT)
        rng = np.random.default_rng(23)
        values = rng.integers(-1, 2, (height, width, channels)).astype("<f2")
        weights = rng.integers(-1, 2, (outputs, channels)).astype("<f2")
        bias = np.arange(outputs, dtype="<f2")
        payload = bytearray()

        def append(data):
            offset = len(payload)
            payload.extend(data)
            payload.extend(bytes(-len(data) % 64))
            return offset

        program = Program(target)
        wide_convolution.downsample(program, append, src, dst, hw=(height, width), stride=2,
                                    weight=weights.tobytes(), bias=bias.tobytes(), tile=Tile(0, dst.rows, 0, outputs))
        output = bytearray(dst.size(target))
        machine = Interpreter(target, (payload, values.tobytes(), b"", output))
        image = decode(machine, program)
        self.assertEqual(sum(size * rows for region, _, _, size, rows, _, _ in image.copies.values()
                             if region == INPUT), dst.rows * src.pitch(target))
        machine.execute(image)
        expected = values[::2, ::2].reshape(dst.rows, channels).astype(np.float32) @ weights.astype(np.float32).T + bias
        np.testing.assert_array_equal(np.frombuffer(output, "<f2").reshape(expected.shape), expected)
