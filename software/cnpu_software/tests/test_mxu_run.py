from dataclasses import replace
import unittest

import numpy as np

from cnpu_fixtures import decode, quad
from offline.backend.audit import private_end
from offline.backend.contract import SHAPED_PROGRAM_TAG, SHAPES
from offline.backend.program import INPUT, LD, MXU, OUTPUT, ST, Program
from offline.sim.interpreter import Interpreter, accumulate_products


class MXURunTest(unittest.TestCase):
    def setUp(self):
        self.target = replace(quad(), spad_bytes=128 << 10)

    def test_pairwise_product_tree(self):
        a = np.array([[65504, 1, -65504, 1]], dtype="<f2")
        b = np.array([[65504, 1, 65504, 1]], dtype="<f2")
        np.testing.assert_array_equal(accumulate_products(a, b, np.zeros((1, 1), dtype="<f4")), [[0]])
        for k, values in ((1, 2), (2, 3), (3, 4), (4, 5)):
            a = np.ones((1, k), dtype="<f2")
            np.testing.assert_array_equal(accumulate_products(a, a, np.ones((1, 1), dtype="<f4")), [[values]])

    def test_windows_and_masked_tail(self):
        source = bytearray(576)
        a = np.ndarray((5, 7), "<f2", buffer=source, strides=(32, 2))
        b = np.ndarray((9, 7), "<f2", buffer=source, offset=160, strides=(16, 2))
        a[:] = np.arange(35).reshape(5, 7) % 7 - 3
        b[:] = np.arange(63).reshape(9, 7) % 5 - 2
        source[320:] = b"\xab" * (576 - 320)
        output = bytearray(256)
        machine = Interpreter(self.target, (b"", source, bytearray(), output))
        words = Program(self.target)
        words.dma(LD, INPUT, 0, 0, 576)
        words.post(LD)
        words.wait(MXU, LD, 1)
        for window, (start, length) in enumerate(((0, 4), (4, 3))):
            words.mxu_run(start * 2, 160 + start * 2, 324, rows=5, cols=9,
                          k=length, a_pitch=32, b_n=16, b_k=2, c_pitch=44,
                          initial=324, initial_mode=2 if window else 0,
                          initial_pitch=44, fp32=True, reuse=1 + window)
        words.post(MXU)
        words.wait(ST, MXU, 1)
        words.dma(ST, OUTPUT, 0, 320, 256)
        words.post(ST)
        machine.execute(decode(machine, words))
        expected = bytearray(b"\xab" * 256)
        result = np.ndarray((5, 9), "<f4", buffer=expected, offset=4, strides=(44, 4))
        result[:] = a.astype(np.float32) @ b.astype(np.float32).T
        self.assertEqual(output, expected)

    def test_shaped_tiles_accumulate_in_k_order(self):
        target = replace(self.target, config="QuadShapedCNPUConfig", mxu_shape=SHAPES[0],
                         program_tag=SHAPED_PROGRAM_TAG)
        source = bytearray(512)
        a = np.ndarray((4,), "<f2", buffer=source, strides=(64,))
        b = np.ndarray((4,), "<f2", buffer=source, offset=256, strides=(64,))
        a[:] = [65504, 1, -65504, 1]
        b[:] = [65504, 1, 65504, 1]
        for shape in range(len(SHAPES)):
            with self.subTest(shape=shape):
                output = bytearray(32)
                machine = Interpreter(target, (b"", source, bytearray(), output))
                words = Program(target)
                words.dma(LD, INPUT, 0, 0, len(source))
                words.post(LD)
                words.wait(MXU, LD, 1)
                words.mxu_shaped(0, 256, 512, rows=1, cols=1, k=4,
                                 a_k=64, b_k=64, c_pitch=4, fp32=True, shape=shape)
                words.post(MXU)
                words.wait(ST, MXU, 1)
                words.dma(ST, OUTPUT, 0, 512, 32)
                machine.execute(decode(machine, words))
                self.assertEqual(np.frombuffer(output, "<f4")[0], 1)
                with self.assertRaisesRegex(ValueError, "shaped operand"):
                    words.mxu_shaped(32, 256, 512, rows=1, cols=1, k=4,
                                     a_k=64, b_k=64, c_pitch=4, fp32=True, shape=shape)

    def test_config_deltas_and_bad_ranges(self):
        fields = dict(rows=4, cols=8, k=4, a_pitch=32, b_n=2, b_k=16,
                      c_pitch=16, group_pitch=64)
        program = Program(self.target)
        program.mxu_run(0, 640, 1024, **fields)
        before = len(program.streams[MXU])
        program.mxu_run(0, 640, 2048, **fields)
        self.assertEqual(len(program.streams[MXU]), before + 1)
        self.assertEqual(private_end(program.seal()[0], self.target), 2112)
        for a, b, c in ((0, 642, 1024), (0, 640, 32), (0, 640, 128 << 10)):
            with self.assertRaises(ValueError):
                program.mxu_run(a, b, c, **fields)
        program.emit(MXU, 0x42, 1 << 54)
        with self.assertRaisesRegex(ValueError, "reserved"):
            private_end(program.seal()[0], self.target)

    def test_spatial_runs_with_wrapped_halo_and_tail(self):
        target = self.target
        halo = (320, 0, 640)
        rows, cols = 4, 11
        for depthwise in (False, True):
            with self.subTest(depthwise=depthwise):
                source = bytearray(2304)
                a = np.ndarray((3, 10, 16), "<f2", source, strides=(320, 32, 2))
                a[:] = (np.arange(a.size).reshape(a.shape) % 7 - 3) / 4
                k = 1 if depthwise else 4
                gp = 192 if depthwise else 576
                weights = np.ndarray((2, 9, k, 8), "<f2", source, 960, (gp, k * 16, 16, 2))
                weights[:] = (np.arange(weights.size).reshape(weights.shape) % 5 - 2) / 2
                output = bytearray(rows * 32)
                p = Program(target)
                p.dma(LD, INPUT, 0, 0, len(source))
                p.post(LD)
                p.wait(MXU, LD, 1)
                fields = dict(rows=rows, cols=cols, k=k, a_pitch=64, b_n=2, b_k=16, c_pitch=32,
                              group_pitch=gp, geometry=2 if depthwise else 1, pixel_pitch=32)
                with self.assertRaisesRegex(ValueError, "spatial"):
                    p.mxu_run(halo[0], 960, 2112, halo=(-32, 640), **fields)
                p.mxu_run(halo[0], 960, 2112, halo=halo[1:], **fields)
                p.post(MXU)
                p.wait(ST, MXU, 1)
                p.dma(ST, OUTPUT, 0, 2112, len(output))
                p.post(ST)
                machine = Interpreter(target, (b"", source, bytearray(), output))
                machine.execute(decode(machine, p))
                expected = np.zeros((rows, 16), "<f2")
                for i in range(rows):
                    for c in range(cols):
                        expected[i, c] = sum(
                            float(a[(1, 0, 2)[tap // 3], 2 * i + tap % 3, c if depthwise else ic])
                            * float(weights[c // 8, tap, ic, c % 8])
                            for tap in range(9) for ic in range(k))
                self.assertEqual(output, expected.tobytes())
                p.emit(MXU, 0x40)
                with self.assertRaisesRegex(ValueError, "opcode"):
                    private_end(p.seal()[0], target)
