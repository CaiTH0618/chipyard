import ctypes as C
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import struct
from tempfile import TemporaryDirectory
import unittest

from cnpu_fixtures import quad
from offline.backend.binder import FIELDS, ImageBinder, Lease, RELOCATION, write_relocations
from offline.backend.program import EVENT, INPUT, KV_APPEND, LD, OUTPUT, ROPE, SHARED_BUS, SHARED_LOCAL, ST, WEIGHTS, WORK, Program
from offline.sim.interpreter import Interpreter
from online.host.runner import CASE_BYTES, MAGIC, DEFAULT_PAIR, REPORT, WINDOW, compare_solo, default_cases, read_report, read_window, run, solo_key
from offline.backend.resources import Limits
from online.host.wire import write_header


class Image(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_uint8)), ("bytes", C.c_uint32)]


class PatchGroup(C.Structure):
    _fields_ = [(key, C.c_uint32) for key in ("offset", "count", "symbol", "reserved")] + [
        ("max_addend", C.c_uint64)]


class PatchState(C.Structure):
    _fields_ = [("values", C.c_uint64 * len(FIELDS)), ("valid", C.c_uint)]


class OnlineABI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        source = Path(__file__).resolve().parents[1] / "online/rocket/runtime.c"
        library = str(Path(tmp.name) / "runtime.so")
        write_header(Path(tmp.name) / "cnpu_wire.h")
        subprocess.run([os.environ.get("HOST_CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", "-O2", "-I", tmp.name, str(source), "-o", library], check=True)
        cls.lib = C.CDLL(library)
        cls.lib.patch_image.argtypes = [Image, C.POINTER(PatchGroup), C.c_uint, C.c_char_p, C.c_size_t,
                                        C.POINTER(PatchState), C.POINTER(C.c_uint64), C.c_uint]
        cls.lib.patch_image.restype = C.c_int

    def comparable(self, program):
        template, records = program.seal()
        table = BytesIO()
        index = write_relocations(table, records)
        reference = ImageBinder(bytearray(template), table.getvalue(), index)
        binary = (C.c_uint8 * len(template)).from_buffer_copy(template)
        image = Image(binary, len(template))
        groups = (PatchGroup * len(index))()
        for i, group in enumerate(index):
            start = group["offset"]
            block = table.getvalue()[start:start + group["count"] * RELOCATION.size]
            groups[i] = PatchGroup(start, group["count"], group["kind"], 0,
                                   max(entry[3] for entry in RELOCATION.iter_unpack(block)))
        state = PatchState()

        def patch(values):
            bases = (C.c_uint64 * len(FIELDS))(*(values.get(kind, 0) for kind in range(len(FIELDS))))
            actual = self.lib.patch_image(image, groups, len(index), table.getvalue(), table.tell(),
                                          C.byref(state), bases, sum(1 << key for key in values))
            if not values:
                self.assertEqual(actual, 0)
            self.assertEqual(actual, reference.bind(values))
            self.assertEqual(bytes(binary), reference.image)
            return actual

        return image, binary, reference, patch

    def test_binding_matches_byte_for_byte_and_skips_unchanged(self):
        program = Program(quad())
        program.dma(LD, WEIGHTS, 96, 0, 32)
        program.dma(LD, INPUT, 32, 0, 32)
        program.shared_event(LD, 2, target=8)
        program.dma(LD, SHARED_BUS, 64, 0, 32)
        program.dma(ST, WORK, 32, 0, 32)
        program.dma(ST, OUTPUT, 64, 0, 32)
        _, _, _, patch = self.comparable(program)
        self.assertEqual(patch({WEIGHTS: 0x200000000, WORK: 0x220000000}), 2)
        self.assertEqual(patch({INPUT: 0x230000000, OUTPUT: 0x240000000}), 2)
        self.assertEqual(patch({SHARED_BUS: 0x30010020, EVENT: 7}), 2)
        self.assertEqual(patch({SHARED_BUS: 0x30010020, EVENT: 7}), 0)
        self.assertEqual(patch({SHARED_BUS: 0x30000020, EVENT: 19}), 2)
        self.assertEqual(patch({INPUT: 0x230000000, OUTPUT: 0x260000000}), 1)

    def test_binding_tracks_llama_prefix_addresses_independently(self):
        program = Program(quad())
        program.dma(LD, ROPE, 256, 0, 256)
        program.dma(LD, WEIGHTS, 0, 256, 128)
        program.dma(ST, KV_APPEND, 1024, 0, 32)
        _, _, _, patch = self.comparable(program)
        self.assertEqual(patch({ROPE: 0x200000000, WEIGHTS: 0x210000000, KV_APPEND: 0x220000000}), 3)
        self.assertEqual(patch({ROPE: 0x200000100, WEIGHTS: 0x210000000, KV_APPEND: 0x220000400}), 2)

    def test_bind_shared_dma_byte_for_byte_in_independent_contexts(self):
        target = quad()
        source = bytes(range(128))
        output = bytearray(128)
        machine = Interpreter(target, (b"", source, bytearray(), output))
        cores, shared_parts = {}, {}
        for index, offset in enumerate((0, 64)):
            lease = Lease(target.shared_spm_base + index * (1 << 20) + 32, 128)
            values = {**dict(enumerate(machine.bases)), **lease.values(target, 0, 3)}
            shared = Program(target, shared=True)
            shared.dma(LD, INPUT, offset, 0, 32, rows=2, local_pitch=32, bus_pitch=32)
            shared.shared_event(LD, 0)
            shared.post(LD)
            shared.wait(ST, LD, 1)
            shared.shared_event(ST, 1, target=1)
            shared.dma(ST, OUTPUT, offset, 64, 64)
            shared.shared_event(ST, 2)
            _, _, ref, patch = self.comparable(shared)
            patch(values)
            shared_parts[index] = machine.decode(ref.image, ref.hbm_sites, lease=lease, shared=True,
                                                 local_sites=ref.local_sites, event_sites=ref.event_sites)
            core = Program(target)
            core.shared_event(LD, 0, target=1)
            core.dma(LD, SHARED_BUS, 0, 0, 64)
            core.post(LD)
            core.wait(ST, LD, 1)
            core.dma(ST, SHARED_BUS, 64, 0, 64)
            core.shared_event(ST, 1)
            _, _, ref, patch = self.comparable(core)
            patch(values)
            cores[index * 3] = machine.decode(ref.image, ref.hbm_sites, lease=lease, event_sites=ref.event_sites)
        def run_pair(right, right_dma=None):
            workers = [
                machine.iterate_segment({0: cores[0]}, shared=shared_parts[0], seed=7),
                machine.iterate_segment({3: right}, shared=right_dma, seed=13),
            ]
            while workers:
                workers = [worker for worker in workers if next(worker, False)]
            self.assertEqual(bytes(output), source)

        run_pair(cores[3], shared_parts[1])

        # The second request can retain its lease and execute a direct segment.
        direct = Program(target)
        direct.dma(LD, INPUT, 64, 0, 64)
        direct.post(LD)
        direct.wait(ST, LD, 1)
        direct.dma(ST, OUTPUT, 64, 0, 64)
        _, _, ref, patch = self.comparable(direct)
        self.assertEqual(patch(values), 2)
        output[:] = bytes(len(output))
        run_pair(machine.decode(ref.image, ref.hbm_sites))


class OnlineWindow(unittest.TestCase):
    def test_rejects_a_stale_elf_before_calling_cfos(self):
        target = quad()
        limits = Limits()
        with TemporaryDirectory() as directory:
            build = Path(directory)
            online = build / "online"
            online.mkdir()
            (online / "plan.json").write_text(json.dumps({
                "program_tag": target.program_tag, "target_tag": target.contract_tag,
                "report_magic": MAGIC, "resources": limits.record(), "resources_sha256": limits.digest(),
            }))
            (online / "app.elf").write_bytes(b"\x7fELF\x00old app")
            with self.assertRaisesRegex(ValueError, "does not match the current plan"):
                run(build, target, timeout=1, dry_run=True)

    def test_accuracy_can_be_reported_without_failing_the_run(self):
        name = DEFAULT_PAIR[0]
        offset = REPORT.size + CASE_BYTES
        meta = {"output_bytes": offset + 4,
                "models": [{"name": model, "output_cols": 2, "reference_hex": struct.pack("<2e", 3, 0).hex()}
                           for model in DEFAULT_PAIR],
                "scenarios": [{"name": "solo", "outputs": {name: offset},
                               "phases": [{name: {"mask": 1, "lease_mib": 0, "lease_offset": 0, "event_base": 0}}],
                               "min_iters": 1}]}
        result = bytearray(meta["output_bytes"])
        REPORT.pack_into(result, 0, MAGIC, 1, 0, 100, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0)
        counts = (100, 80, 0, 0, 0, 0, 4, 0, 1, 4, 90, 90, 0, 0, 0, 0, 0, 0)
        WINDOW.pack_into(result, REPORT.size, *counts)
        WINDOW.pack_into(result, REPORT.size + WINDOW.size, *counts)
        struct.pack_into("<2e", result, offset, 0, 3)
        with self.assertRaisesRegex(ValueError, "Top-1"):
            read_report(meta, result)
        _, cases = read_report(meta, result, report_only_accuracy=True)
        score = cases[0]["scores"][name]
        self.assertEqual((score["top1"], score["reference_top1"], score["mae"], score["max_error"]), (1, 0, 3, 3))

    def test_cursors_continue_through_warmup_and_complete_at_different_rates(self):
        source = Path(__file__).resolve().parents[1] / "online/rocket"
        harness = """
#include <assert.h>
#include "experiment.h"
int main(void)
{
    const unsigned lengths[2] = {22, 52};
    struct cursor cursors[2] = {0};
    struct stream_report window[2] = {0}, after_switch[2] = {0};
    for (unsigned group = 0; group < 52; ++group)
        for (unsigned model = 0; model < 2; ++model)
            advance(&cursors[model], lengths[model]);
    assert(cursors[0].seg == 8 && cursors[1].seg == 0);
    for (unsigned model = 0; model < 2; ++model)
        cursors[model].whole_window = !cursors[model].seg;
    unsigned group = 0;
    do {
        if (group == 260)
            for (unsigned model = 0; model < 2; ++model)
                cursors[model].whole_phase = !cursors[model].seg;
        ++group;
        for (unsigned model = 0; model < 2; ++model) {
            ++window[model].completed_segs;
            if (advance(&cursors[model], lengths[model])) {
                complete(&window[model], &cursors[model].whole_window, group);
                if (group > 260)
                    complete(&after_switch[model], &cursors[model].whole_phase, group - 260);
            }
        }
    } while (window[0].completed_iters < 10 || window[1].completed_iters < 10);
    assert(group == 520);
    assert(window[0].completed_segs == 520 && window[1].completed_segs == 520);
    assert(window[0].completed_iters == 23 && window[1].completed_iters == 10);
    assert(window[0].first_done_cycle == 36 && window[0].last_done_cycle == 520);
    assert(window[1].first_done_cycle == 52 && window[1].last_done_cycle == 520);
    assert(after_switch[0].completed_iters == 11 && after_switch[0].first_done_cycle == 40);
    assert(after_switch[1].completed_iters == 5 && after_switch[1].first_done_cycle == 52);
    return 0;
}
"""
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "cursor_test"
            write_header(Path(directory) / "cnpu_wire.h")
            subprocess.run([os.environ.get("HOST_CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-I", directory, "-I", str(source), "-x", "c", "-", "-o", str(binary)], input=harness,
                           text=True, check=True)
            subprocess.run([str(binary)], check=True)

    def test_window_report_and_matching_solo_comparison(self):
        first, second = names = ("resnet50", "vit_b_16")
        report = [1000, 850, 40, 35, 5, 5, 104, 0, 4, 52, 100, 700, 0, 2, 52, 300, 800, 0]
        resources = {first: {"mask": 5, "lease_mib": 1, "lease_offset": 0, "event_base": 0},
                     second: {"mask": 10, "lease_mib": 3, "lease_offset": 1 << 20, "event_base": 16}}
        window = read_window(WINDOW.pack(*report), 0, resources, names)
        self.assertEqual(window["streams"][first]["avg_iter_cycles"], 200)
        self.assertEqual(window["streams"][second]["avg_iter_cycles"], 500)
        self.assertEqual(window["device_pct"], 85)
        solo = {solo_key(first, resources[first]): 150, solo_key(second, resources[second]): 400}
        compare_solo(window, resources, solo)
        self.assertAlmostEqual(window["weighted_speedup"], 1.55)
        report[-1] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent window report"):
            read_window(WINDOW.pack(*report), 0, resources, names)
        cases = default_cases()
        solos = {next(iter(phases[0].items())) for phases in cases.values() if len(phases[0]) == 1}
        for phases in cases.values():
            for phase in phases:
                self.assertLessEqual(phase.items(), solos)
