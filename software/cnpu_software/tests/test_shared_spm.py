import struct
import unittest

from cnpu_fixtures import bind, quad
from offline.backend.binder import Lease
from offline.backend.program import INPUT, LD, OUTPUT, SHARED_BUS, ST, Program
from offline.backend.schedule import stage_inputs
from offline.sim.interpreter import Interpreter


class SharedSPM(unittest.TestCase):
    def setUp(self):
        self.target = quad()
        self.lease = Lease(self.target.shared_spm_base + 32, 128)
        self.input = bytes(range(128))
        self.output = bytearray(128)
        self.machine = Interpreter(self.target, (b"", self.input, bytearray(), self.output))

    def binder(self, program):
        image, records = program.seal()
        return bind(image, records, dict(enumerate(self.machine.bases)))

    def decode(self, program, lease=None, event_base=3):
        binder = self.binder(program)
        lease = lease or self.lease
        binder.bind_lease(self.target, lease, event_base, 4)
        return self.machine.decode(binder.image, binder.hbm_sites, lease=lease, shared=program.shared,
                                   event_sites=binder.event_sites, local_sites=binder.local_sites)

    def copy(self, *offsets):
        program = Program(self.target)
        for i, offset in enumerate(offsets, 1):
            program.wait(LD, ST, i - 1)
            program.dma(LD, INPUT, offset, 0, 32, stage=True)
            program.post(LD)
            program.wait(ST, LD, i)
            program.dma(ST, OUTPUT, offset, 0, 32)
            program.post(ST)
        return program

    def test_single_slot_with_multiple_readers_and_rebinding(self):
        first, second = self.copy(0, 64), self.copy(0, 96)
        shared, peak = stage_inputs([first, second], 64)
        # Both cores read the same first-wave footprint, which is staged once.
        self.assertEqual(len(shared.staged_loads), 0)
        self.assertEqual(sum(word & 255 == 0x20 for word in shared.streams[LD]), 3)
        self.assertEqual(peak, 64)
        binder = self.binder(first)
        self.assertGreater(binder.bind_lease(self.target, self.lease, 3, 4), 0)
        self.assertEqual(binder.bind_lease(self.target, self.lease, 3, 4), 0)
        changed = Lease(self.lease.base + 256, self.lease.size)
        self.assertGreater(binder.bind_lease(self.target, changed, 12, 4), 0)
        for site in binder.event_sites:
            word, = struct.unpack_from("<Q", binder.image, site - 1)
            self.assertIn((word >> 8) & 0xffff, (12, 13))
            if word & 255 == 0x11:
                self.assertIn(word >> 32, (1, 2))
        for seed, lease in enumerate((self.lease, changed, self.lease)):
            self.machine.execute_group({1: self.decode(first, lease), 3: self.decode(second, lease)},
                                       shared=self.decode(shared, lease), seed=seed)
            self.assertEqual(self.output[:32], self.input[:32])
            self.assertEqual(self.output[64:], self.input[64:])

    def test_bound_spans_enforce_lease_on_both_dma_paths(self):
        core = Program(self.target)
        core.dma(LD, SHARED_BUS, 64, 0, 32, rows=2, local_pitch=32, bus_pitch=64)
        with self.assertRaisesRegex(ValueError, "core DMA outside SharedSPM lease"):
            self.decode(core)
        shared = Program(self.target, shared=True)
        shared.dma(LD, INPUT, 0, 64, 32, rows=2, local_pitch=64, bus_pitch=32)
        with self.assertRaisesRegex(ValueError, "SharedSPM DMA outside SharedSPM lease"):
            self.decode(shared)
        with self.assertRaisesRegex(ValueError, "lease or alignment"):
            self.decode(core, Lease(self.lease.base + 1, self.lease.size))

    def test_duplicate_event_owner_and_deadlock(self):
        producer, other = Program(self.target, shared=True), Program(self.target)
        producer.shared_event(LD, 0)
        other.shared_event(ST, 0)
        with self.assertRaisesRegex(ValueError, "event 3 has multiple producers"):
            self.machine.execute_group({2: self.decode(other)}, shared=self.decode(producer))
        stalled = Program(self.target)
        stalled.shared_event(LD, 0, target=2)
        with self.assertRaisesRegex(ValueError, r"2/0 PC 0x50 event 3 1/2"):
            self.machine.execute_group({2: self.decode(stalled)}, shared=self.decode(producer))

    def test_early_release_detected_across_interleavings(self):
        producer = Program(self.target, shared=True)
        producer.dma(LD, INPUT, 0, 0, 32)
        producer.shared_event(LD, 0)
        producer.shared_event(LD, 1, target=1)
        producer.dma(LD, INPUT, 32, 0, 32)
        producer.shared_event(LD, 0)
        consumer = Program(self.target)
        consumer.shared_event(LD, 0, target=1)
        consumer.shared_event(LD, 1)
        consumer.dma(LD, SHARED_BUS, 0, 0, 32)
        for seed in range(6):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "SharedSPM live-slot"):
                self.machine.execute_group({0: self.decode(consumer)}, shared=self.decode(producer), seed=seed)

    def test_shared_store_flushes_core_output(self):
        core = Program(self.target)
        core.dma(LD, INPUT, 0, 0, 32)
        core.post(LD)
        core.wait(ST, LD, 1)
        core.dma(ST, SHARED_BUS, 0, 0, 32)
        core.shared_event(ST, 1)
        shared = Program(self.target, shared=True)
        shared.shared_event(ST, 1, target=1)
        shared.dma(ST, OUTPUT, 0, 0, 32)
        shared.shared_event(ST, 2)
        group = {3: self.decode(core)}
        dma = self.decode(shared)
        self.machine.audit_group(group, OUTPUT, 0, 32, shared=dma)
        self.machine.execute_group(group, shared=dma, seed=1)
        self.assertEqual(self.output[:32], self.input[:32])
