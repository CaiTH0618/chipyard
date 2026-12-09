import struct
import unittest

import numpy as np

from offline.backend.kernels.matmul import Tensor, emit
from offline.backend.program import INPUT, OUTPUT, WORK, Program
from cnpu_fixtures import bind, decode, quad
from offline.sim.interpreter import Interpreter


class PointNetPrograms(unittest.TestCase):
    def setUp(self):
        self.target = quad()
        self.weights = bytearray()

    def append_weights(self, data):
        offset = len(self.weights)
        self.weights.extend(data)
        self.weights.extend(bytes(-len(data) % self.target.dma_beat))
        return offset

    def test_affine_relu_and_pool_with_row_and_channel_tails(self):
        src = Tensor(35, 3, INPUT)
        dst = Tensor(1, 9, OUTPUT)
        points = np.zeros((35, 16), dtype="<f2")
        points[:, :3] = np.arange(105).reshape(35, 3) % 11 - 5
        matrix = (np.arange(27).reshape(9, 3) % 7 - 3).astype("<f2")
        bias = (np.arange(9) - 4).astype("<f2")
        program = Program(self.target)
        emit(program, self.append_weights, src, dst, weight=matrix.tobytes(),
             bias=bias.tobytes(), postprocess="relu_max")
        output = bytearray(dst.size(self.target))
        machine = Interpreter(self.target, (self.weights, points.tobytes(), b"", output))
        machine.execute(decode(machine, program))
        expected = np.maximum(points[:, :3] @ matrix.T + bias, 0).max(axis=0)
        np.testing.assert_array_equal(np.frombuffer(output, dtype="<f2")[:9], expected)

    def test_dynamic_transform_orientation(self):
        src, dst = Tensor(1, 3, INPUT), Tensor(1, 3, OUTPUT)
        transform = Tensor(1, 9, WORK)
        program = Program(self.target)
        emit(program, self.append_weights, src, dst, transform=transform)
        image, relocs = program.seal()
        output = bytearray(dst.size(self.target))
        vector = struct.pack("<16e", 2, -1, 3, *([0] * 13))
        matrix = struct.pack("<16e", 1, 2, 3, 4, 5, 6, 7, 8, 9, *([0] * 7))
        machine = Interpreter(self.target, (self.weights, vector, matrix, output))
        instance = bind(image, relocs, dict(enumerate(machine.bases)))
        machine.execute(machine.decode(image, instance.hbm_sites))
        self.assertEqual(struct.unpack_from("<3e", output), (9, 21, 33))
        with self.assertRaisesRegex(ValueError, "invalid DMA descriptor"):
            sites = dict(instance.hbm_sites)
            del sites[relocs[-1][0]]
            machine.decode(image, sites)

    def test_wait_deadlock(self):
        program = Program(self.target)
        program.wait(0, 1, 1)
        machine = Interpreter(self.target, (b"", b"", b"", bytearray()))
        with self.assertRaisesRegex(ValueError, "WAIT deadlock"):
            machine.execute(decode(machine, program))


if __name__ == "__main__":
    unittest.main()
