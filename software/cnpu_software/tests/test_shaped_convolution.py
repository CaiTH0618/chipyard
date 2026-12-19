from dataclasses import replace
import unittest

import numpy as np

from cnpu_fixtures import decode, quad
from offline.backend.contract import SHAPED_PROGRAM_TAG, SHAPES
from offline.backend.kernels.matmul import Tensor
from offline.backend.kernels.shaped_convolution import emit
from offline.backend.program import INPUT, OUTPUT, Program
from offline.backend.target import align
from offline.sim.interpreter import Interpreter


class ShapedConvolutionTest(unittest.TestCase):
    def test_rgb_depthwise_and_regular_patches(self):
        cases = ((False, False, 1, 3, 18), (True, False, 2, 3, 3), (True, False, 2, 7, 3),
                 (False, False, 2, 3, 3), (False, False, 1, 3, 32), (False, False, 2, 3, 64),
                 (False, True, 2, 3, 18), (False, True, 1, 3, 18),
                 (False, False, 2, 1, 530), (False, False, 1, 3, 128))
        for rgb, depthwise, stride, kernel, channels in cases:
            with self.subTest(rgb=rgb, depthwise=depthwise, stride=stride, kernel=kernel, channels=channels):
                self.check_patches(rgb, depthwise, stride, kernel, channels)

    def check_patches(self, rgb, depthwise, stride, kernel, channels):
        target = replace(quad(), config="QuadShapedCNPUConfig", mxu_shape=SHAPES[0],
                         program_tag=SHAPED_PROGRAM_TAG, spad_bytes=(512 if channels == 128 else 128) << 10)
        height, width = 5, 19
        outputs = 64 if channels == 128 else 18
        pad = kernel // 2
        out_height, out_width = ((dim + 2 * pad - kernel) // stride + 1 for dim in (height, width))
        src = Tensor(height, width * 4, INPUT) if rgb else Tensor(height * width, channels, INPUT)
        dst = Tensor(out_height * out_width, outputs, OUTPUT)
        weights = bytearray()

        def append(data):
            offset = align(len(weights), 64)
            weights.extend(bytes(offset - len(weights)))
            weights.extend(data)
            return offset

        features = np.arange(height * width * channels).reshape(height, width, channels)
        features = (features % 5 - 2).astype("<f2")
        input_data = np.zeros((src.rows, src.pitch(target) // 2), "<f2")
        if rgb:
            input_data[:, :width * 4].reshape(height, width, 4)[:, :, :channels] = features
        else:
            input_data[:, :channels] = features.reshape(src.rows, channels)
        shape = (outputs, 1 if depthwise else channels, kernel, kernel)
        filters = (np.arange(np.prod(shape)).reshape(shape) % 3 - 1).astype("<f2")
        bias = np.arange(outputs).astype("<f2")
        adaptive = (not rgb and channels in (3, 32, 64, 128)) or depthwise
        program = Program(target, shape_policy="adaptive" if adaptive else "fixed")
        activation = "relu6" if depthwise and stride == 1 else "relu"
        emit(program, append, src, dst, hw=(height, width), kernel=kernel, stride=stride, padding=pad,
             weight=filters.tobytes(), bias=bias.tobytes(), postprocess=activation, rgb=rgb, depthwise=depthwise)
        output = bytearray(dst.size(target))
        machine = Interpreter(target, (weights, input_data.tobytes(), bytearray(), output))
        machine.execute(decode(machine, program))
        actual = np.frombuffer(output, "<f2").reshape(out_height, out_width, -1)[:, :, :outputs]
        padded = np.pad(features, ((pad, pad), (pad, pad), (0, 0)))
        filter_nhwc = filters.transpose(0, 2, 3, 1).astype("f4")
        expected = np.empty_like(actual)
        for y in range(out_height):
            for x in range(out_width):
                sy, sx = y * stride, x * stride
                window = padded[sy:sy + kernel, sx:sx + kernel].astype("f4")
                if depthwise:
                    value = np.sum(window * filter_nhwc[..., 0].transpose(1, 2, 0), axis=(0, 1))
                else:
                    value = np.sum(window[None] * filter_nhwc, axis=(1, 2, 3))
                expected[y, x] = np.maximum(value + bias, 0)
        if activation == "relu6":
            np.minimum(expected, 6, out=expected)
        np.testing.assert_array_equal(actual, expected)
