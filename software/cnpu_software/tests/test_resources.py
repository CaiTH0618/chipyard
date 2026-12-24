from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cnpu_fixtures import quad
from offline.backend.audit import private_end
from offline.backend.binder import Lease
from offline.backend.contract import SHAPED_PROGRAM_TAG, SHAPES
from offline.backend.program import LD, WORK, Program
from offline.backend.resources import KIB, MIB, Limits, mib_bytes
from offline.backend.target import Target
from offline.bundle import BUNDLE_KIND, PAYLOADS, load_bundle
from offline.check import choose_variant, parse_resources
from online.host.runner import default_cases
from online.host.serve_profiles import write_runtime


class SoftwareSRAM(unittest.TestCase):
    def test_board_and_verilator_use_the_same_shaped_target(self):
        legacy = quad()
        board = replace(legacy, mxu_shape=SHAPES[0], program_tag=SHAPED_PROGRAM_TAG)
        board = replace(board, contract_tag=board.fingerprint())
        verilator = replace(board, config="QuadShapedCNPUConfig")
        self.assertTrue(Target.from_record(asdict(board)).shaped)
        self.assertEqual(Target.from_record(asdict(board)), Target.from_record(asdict(verilator)))
        self.assertFalse(Target.from_record(asdict(legacy)).shaped)
        self.assertNotEqual(board, legacy)

    def test_backend_and_runtime_have_distinct_requirements(self):
        physical = replace(quad(), config="test", cores=2, contexts=1)
        target = Target.from_record({**asdict(physical), "contract_tag": physical.fingerprint()})
        target.require_backend()
        with TemporaryDirectory() as path, self.assertRaisesRegex(ValueError, "4 cores and 2 contexts"):
            write_runtime(Path(path), target)
        narrow = replace(target, dma_beat=16)
        loaded = Target.from_record({**asdict(narrow), "contract_tag": narrow.fingerprint()})
        with self.assertRaisesRegex(ValueError, "32-byte DMA"):
            loaded.require_backend()

    def test_package_requires_current_target_and_resource_profile(self):
        target = quad()
        other = replace(target, hbm_bytes=target.hbm_bytes // 2)
        other = replace(other, contract_tag=other.fingerprint())
        with TemporaryDirectory() as path:
            package = Path(path)
            manifest = package / "bundle.json"
            bundle = {"format_version": 5, "program_format_version": 2}
            manifest.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(ValueError, "incompatible CNPU model package"):
                load_bundle(package, expected_target=target)

            limits = Limits()
            image, _ = Program(target).seal()
            payloads = {name: bytes(image) if name == "programs.bin" else b"" for name in PAYLOADS}
            bundle = {"kind": BUNDLE_KIND, "target": asdict(target), "resources": limits.record(),
                      "resources_sha256": limits.digest(),
                      "images": [{"offset": 0, "bytes": len(image)}],
                      "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}}
            manifest.write_text(json.dumps(bundle))
            for name, data in payloads.items():
                (package / name).write_bytes(data)
            self.assertEqual(load_bundle(package, expected_target=target)[2:4], (target, limits))
            with self.assertRaisesRegex(ValueError, "different CNPU hardware"):
                load_bundle(package, expected_target=other)
            with self.assertRaisesRegex(ValueError, "hardware fingerprint"):
                Target.from_record({**bundle["target"], "spad_bytes": 128 * KIB})

            image[4] = 2
            (package / "programs.bin").write_bytes(image)
            bundle["sha256"]["programs.bin"] = hashlib.sha256(image).hexdigest()
            manifest.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(ValueError, "incompatible CNPU program header"):
                load_bundle(package, expected_target=target)

            (package / "weights.bin").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_bundle(package, expected_target=target)
            del bundle["resources"]
            manifest.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(ValueError, "missing its SRAM profile"):
                load_bundle(package, expected_target=target)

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
        fields = dict(rows=4, cols=8, a_pitch=32, b_n=2, b_k=16, c_pitch=16)
        p.mxu_run(cap - 128, 64, 512, k=4, **fields)
        self.assertEqual(private_end(p.seal()[0], limit), cap)
        p.mxu_run(cap - 126, 64, 1024, k=32, **fields)
        with self.assertRaisesRegex(ValueError, "Scratchpad range"):
            private_end(p.seal()[0], limit)

    def test_fractional_selection(self):
        capacity = mib_bytes("0.75")
        self.assertEqual(parse_resources("0xb:0.75:0x30000020")[1], capacity)
        variant = {"core_count": 2, "shared_spm_lease_bytes": [capacity]}
        segment = {"variants": [variant]}
        self.assertIs(choose_variant(segment, 2, capacity), variant)
        with self.assertRaisesRegex(ValueError, "no variant"):
            choose_variant(segment, 2, 2 * MIB)
