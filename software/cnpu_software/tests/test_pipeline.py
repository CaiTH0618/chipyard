import unittest

import numpy as np

from cnpu_fixtures import bind, decode, quad
from offline.analyze import measure
from offline.backend.binder import Lease
from offline.backend.kernels import expand_depthwise, matmul, pooling, reduction
from offline.backend.program import INPUT, LD, OUTPUT, SHARED_BUS, ST, Program
from offline.backend.schedule import stage_inputs, stage_io
from offline.backend.tiling import Tile
from offline.sim.interpreter import Interpreter


class Pipelines(unittest.TestCase):
    def setUp(self):
        self.target = quad()
        self.weights = bytearray()

    def store(self, value):
        offset = len(self.weights)
        self.weights += value + bytes(-len(value) % 32)
        return offset

    def tensor_data(self, tensor, logical):
        data = np.zeros((tensor.rows, tensor.pitch(self.target) // 2), dtype="<f2")
        data[:, :tensor.cols] = logical.reshape(tensor.rows, tensor.cols)
        return data.tobytes()

    def read(self, output, tensor):
        return np.frombuffer(output, dtype="<f2").reshape(tensor.rows, -1)[:, :tensor.cols]

    def shared_program(self, machine, program, lease, event_count):
        image, records = program.seal()
        instance = bind(image, records, dict(enumerate(machine.bases)))
        instance.bind_lease(self.target, lease, 5, event_count)
        return machine.decode(instance.image, instance.hbm_sites, lease=lease, shared=program.shared,
                              local_sites=instance.local_sites, event_sites=instance.event_sites)

    def test_input_and_output_rings_wrap_independently(self):
        source = bytes(range(256)) * 2
        output = bytearray(320)
        machine = Interpreter(self.target, (bytes(self.weights), source, bytearray(), output))
        cores = [Program(self.target), Program(self.target)]
        for rank, core in enumerate(cores):
            for wave in range(5):
                offset = (wave * 2 + rank) * 32
                private = wave % 2 * 32
                core.wait(LD, ST, max(0, wave - 1))
                core.dma(LD, INPUT, offset, private, 32, stage=True)
                core.post(LD)
                core.wait(ST, LD, wave + 1)
                core.dma(ST, OUTPUT, offset, private, 32, stage=True)
                core.post(ST)
        shared, peak = stage_io(cores, 256)
        self.assertEqual(peak, 256)
        lease = Lease(self.target.shared_spm_base + 32, peak)
        dma = self.shared_program(machine, shared, lease, 6)
        members = {core: self.shared_program(machine, program, lease, 6)
                   for core, program in zip((0, 3), cores, strict=True)}
        machine.audit_group(members, OUTPUT, 0, len(output), shared=dma)
        for seed in range(8):
            machine.execute_group(members, shared=dma, seed=seed)
            self.assertEqual(output, source[:len(output)])
        traffic = measure(self.target, {**members, "shared": dma}, ())
        self.assertEqual(traffic["hbm_read"], 320)
        self.assertEqual(traffic["hbm_write"], 320)
        self.assertEqual(traffic["shared_read"], 640)
        self.assertEqual(traffic["shared_write"], 640)

    def test_resident_input_is_loaded_once_outside_the_ring(self):
        core = Program(self.target)
        for seq in range(3):
            slot = seq % 2 * 64
            core.wait(LD, ST, max(0, seq - 1))
            core.dma(LD, INPUT, seq * 32, slot + 32, 32, stage=True)
            core.dma(LD, INPUT, 96, slot, 32, resident=True)
            core.post(LD)
            core.wait(ST, LD, seq + 1)
            core.dma(ST, OUTPUT, seq * 32, slot, 32)
            core.post(ST)
        source = bytes(range(128))
        output = bytearray(96)
        machine = Interpreter(self.target, (b"", source, bytearray(), output))
        shared, peak = stage_inputs([core], 160, depth=2, resident_event=2)
        self.assertEqual(shared.resident_bytes, 32)
        lease = Lease(self.target.shared_spm_base + 32, peak)
        dma = self.shared_program(machine, shared, lease, 3)
        group = {3: self.shared_program(machine, core, lease, 3)}
        machine.execute_group(group, shared=dma, seed=7)
        self.assertEqual(output, source[96:] * 3)
        self.assertEqual(measure(self.target, {**group, "shared": dma}, ())["hbm_read"], 128)

    def test_spatial_max_and_fp32_average_merges(self):
        for kind in ("max", "avg"):
            with self.subTest(kind=kind):
                src, dst = matmul.Tensor(10, 17, INPUT), matmul.Tensor(1, 17, OUTPUT)
                x = (np.arange(170).reshape(10, 17) % 13 - 6).astype("<f2")
                # Large positives and negatives reveal a premature FP16 partial conversion.
                x[0, :] = 2048
                x[-1, :] = -2048
                pitch, reserved = reduction.layout(self.target, dst, 2, kind)
                cores = []
                for role, (first, last) in enumerate(((0, 4), (4, 10))):
                    core = Program(self.target)
                    partial = matmul.Tensor(1, 17, SHARED_BUS, role * pitch)
                    tile = Tile(first, last, 0, 32)
                    if kind == "max":
                        matmul.emit(core, self.store, src, partial, weight=np.eye(17, dtype="<f2").tobytes(),
                                    bias=bytes(34), tile=tile, postprocess="relu_max")
                    else:
                        pooling.emit(core, src, partial, tile=tile, partial=True)
                    cores.append(core)
                reduction.merge(cores, dst, src.rows, kind)
                shared, peak = stage_inputs(cores, 8192, depth=2, reserved=reserved)
                lease = Lease(self.target.shared_spm_base + 32, peak)
                output = bytearray(dst.size(self.target))
                machine = Interpreter(self.target, (bytes(self.weights), self.tensor_data(src, x), bytearray(), output))
                dma = self.shared_program(machine, shared, lease, 5)
                group = {core: self.shared_program(machine, p, lease, 5) for core, p in zip((1, 3), cores)}
                machine.audit_group(group, OUTPUT, 0, len(output), shared=dma)
                machine.execute_group(group, shared=dma, seed=19)
                expected = np.maximum(x, 0).max(axis=0) if kind == "max" else x.mean(axis=0, dtype=np.float32)
                np.testing.assert_array_equal(self.read(output, dst)[0], expected.astype("<f2"))

    def test_fused_affine_relu6_average(self):
        src, dst = matmul.Tensor(35, 3, INPUT), matmul.Tensor(1, 49, OUTPUT)
        x = (np.arange(105).reshape(35, 3) % 7 - 3).astype("<f2")
        w = (np.arange(147).reshape(49, 3) % 5 - 2).astype("<f2")
        bias = (np.arange(49) % 11 - 4).astype("<f2")
        program = Program(self.target)
        matmul.emit(program, self.store, src, dst, weight=w.tobytes(), bias=bias.tobytes(),
                    postprocess="relu_avg")
        output = bytearray(dst.size(self.target))
        machine = Interpreter(self.target, (bytes(self.weights), self.tensor_data(src, x), bytearray(), output))
        machine.execute(decode(machine, program))
        expected = np.clip(x @ w.T + bias, 0, 6).mean(axis=0, dtype=np.float32).astype("<f2")
        np.testing.assert_array_equal(self.read(output, dst)[0], expected)

    def test_expansion_depthwise_halo_tail_and_rounding(self):
        h, w = 21, 9
        for stride in (1, 2):
            with self.subTest(stride=stride):
                src = matmul.Tensor(h * w, 3, INPUT)
                dst = matmul.Tensor(((h + stride - 1) // stride) * ((w + stride - 1) // stride), 17, OUTPUT)
                x = (np.arange(h * w * 3).reshape(h, w, 3) % 7 - 3).astype("<f2")
                weight = (np.arange(51).reshape(17, 3) % 5 - 2).astype("<f2") * np.float16(0.3)
                bias = np.full(17, 2, dtype="<f2")
                filter_ = (np.arange(153).reshape(17, 3, 3) % 3 - 1).astype("<f2")
                program = Program(self.target)
                expand_depthwise.emit(program, self.store, src, dst, hw=(h, w), stride=stride,
                                      expand=(weight.tobytes(), bias.tobytes()),
                                      depthwise=(filter_.tobytes(), bias.tobytes()),
                                      tile=Tile(0, dst.rows, 0, 32))
                output = bytearray(dst.size(self.target))
                machine = Interpreter(self.target, (bytes(self.weights), self.tensor_data(src, x), bytearray(), output))
                machine.execute(decode(machine, program))
                inner = np.clip((x.astype(np.float32) @ weight.astype(np.float32).T + bias).astype("<f2"), 0, 6)
                windows = np.lib.stride_tricks.sliding_window_view(np.pad(inner, ((1, 1), (1, 1), (0, 0))),
                                                                  (3, 3), axis=(0, 1))
                values = np.einsum("hwcij,cij->hwc", windows[::stride, ::stride].astype(np.float32), filter_)
                expected = np.clip((values + bias).astype("<f2"), 0, 6)
                np.testing.assert_array_equal(self.read(output, dst), expected.reshape(dst.rows, 17))
