import unittest

from cnpu_fixtures import quad
from offline.backend.audit import private_end
from offline.backend.binder import Lease
from offline.backend.program import LD, MXU, VPU, WORK, Program
from offline.backend.resources import KIB, MIB, Limits, mib_bytes
from offline.check import choose_variant, parse_resources
from online.host.runner import default_cases


class SoftwareSRAM(unittest.TestCase):
    def test_default_profile_and_pool_prefix(self):
        physical = quad()
        limits = Limits()
        target = limits.effective_target(physical)
        self.assertEqual(target.spad_bytes, 128 * KIB)
        self.assertEqual(target.shared_spm_bytes, MIB)
        self.assertEqual(physical.shared_spm_bytes, 4 * MIB)
        self.assertEqual(limits.shared_spm_lease_sizes_bytes, tuple(i * MIB // 4 for i in range(5)))
        base = target.shared_spm_base + 3 * MIB // 4
        Lease(base, MIB // 4).values(target, 0, 0)
        with self.assertRaisesRegex(ValueError, "invalid SharedSPM lease"):
            Lease(base + 32, MIB // 4).values(target, 0, 0)
        for phases in default_cases(limits).values():
            for phase in phases:
                for _, offset, size, _ in phase.values():
                    self.assertLessEqual(offset + size, MIB)
        with self.assertRaisesRegex(ValueError, "lease sizes"):
            Limits(shared_spm_lease_sizes_bytes=(0, 2 * MIB)).effective_target(physical)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            Limits(private_spad_bytes_per_core=123).effective_target(physical)

    def test_sealed_image_checks_dma_and_vpu(self):
        physical = quad()
        limit = Limits().effective_target(physical)
        cap = limit.spad_bytes
        core = Program(physical)
        core.dma(LD, WORK, 0, cap - 64, 32, rows=2, local_pitch=32, bus_pitch=32)
        core.vector(0x60, 0, 16, cap - 32)
        self.assertEqual(private_end(core.seal()[0], limit), cap)
        core.vector(0x60, 0, 16, cap)
        with self.assertRaisesRegex(ValueError, "beyond software limit"):
            private_end(core.seal()[0], limit)
        core = Program(physical)
        core.dma(LD, WORK, 0, cap - 64, 32, rows=2, local_pitch=64, bus_pitch=32)
        with self.assertRaisesRegex(ValueError, "beyond software limit"):
            private_end(core.seal()[0], limit)

    def test_strided_mxu_checks_the_last_beat(self):
        physical = quad()
        limit = Limits().effective_target(physical)
        cap = limit.spad_bytes
        p = Program(physical)
        p.mxu_strides(32, 2, b_k=16)
        p.emit(MXU, 0x40, (cap - 128) | (64 << 20) | (4 << 40))
        self.assertEqual(private_end(p.seal()[0], limit), cap)
        p.emit(MXU, 0x40, (cap - 126) | (64 << 20) | (32 << 40))
        with self.assertRaisesRegex(ValueError, "beyond software limit"):
            private_end(p.seal()[0], limit)

    def test_fractional_selection_and_legacy_manifest(self):
        capacity = mib_bytes("0.75")
        self.assertEqual(parse_resources("0xb:0.75:0x30000020")[1], capacity)
        for variant, size in (({"shared_spm_lease_bytes": [capacity]}, capacity),
                              ({"shared_spm_mib": [1]}, MIB)):
            variant["core_count"] = 2
            segment = {"variants": [variant]}
            self.assertIs(choose_variant(segment, 2, size), variant)
            with self.assertRaisesRegex(ValueError, "no variant"):
                choose_variant(segment, 2, 2 * MIB)
