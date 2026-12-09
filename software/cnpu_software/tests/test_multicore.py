from io import BytesIO
import struct
import unittest

from cnpu_fixtures import bind, decode, quad
from offline.backend.binder import EVENT, SHARED_BUS, SHARED_LOCAL, ImageBinder, physical_cores, write_relocations
from offline.backend.program import INPUT, LD, OUTPUT, ST, WEIGHTS, WORK, Program
from offline.backend.tiling import partition
from offline.sim.interpreter import Interpreter


class Relocations(unittest.TestCase):
    def test_lifetimes_repeat_patch_and_skip_unchanged(self):
        image = bytearray(64)
        table = BytesIO()
        records = [(0, WEIGHTS, 32), (8, WORK, 64), (16, INPUT, 96), (24, OUTPUT, 128),
                   (32, SHARED_BUS, 32), (40, SHARED_LOCAL, 32), (47, EVENT, 1)]
        groups = write_relocations(table, reversed(records))
        self.assertEqual([g["lifetime"] for g in groups], ["static"] * 2 + ["request"] * 2 + ["dynamic"] * 3)
        binder = ImageBinder(image, table.getvalue(), groups)
        self.assertEqual(binder.bind({WEIGHTS: 0x200000000, WORK: 0x210000000}), 2)
        self.assertEqual(binder.bind({INPUT: 0x230000000, OUTPUT: 0x240000000}), 2)
        self.assertEqual(binder.bind({INPUT: 0x230000000, OUTPUT: 0x240000000}), 0)
        static = bytes(image[:16])
        self.assertEqual(binder.bind({INPUT: 0x250000000, OUTPUT: 0x240000000}), 1)
        self.assertEqual(image[:16], static)
        self.assertEqual(struct.unpack_from("<Q", image, 16)[0], 0x250000060)
        values = {SHARED_BUS: 0x30100000, SHARED_LOCAL: 0x100000, EVENT: 9}
        self.assertEqual(binder.bind(values), 3)
        self.assertEqual(struct.unpack_from("<Q", image, 32)[0], 0x30100020)
        self.assertEqual(struct.unpack_from("<I", image, 40)[0], 0x100020)
        self.assertEqual(struct.unpack_from("<H", image, 47)[0], 10)
        with self.assertRaisesRegex(ValueError, "overflows"):
            binder.bind({INPUT: 0x270000000, EVENT: 65535})
        self.assertEqual(struct.unpack_from("<Q", image, 16)[0], 0x250000060)


class MultiCore(unittest.TestCase):
    def test_physical_masks_and_bound_alignment(self):
        for mask in range(1, 16):
            cores = physical_cores(mask, 4)
            self.assertEqual(sum(1 << core for core in cores), mask)
        for mask in (0, -1, 16):
            with self.assertRaisesRegex(ValueError, "core mask"):
                physical_cores(mask, 4)
        machine = Interpreter(quad(), (b"", bytes(64), bytearray(), bytearray(64)))
        program = Program(machine.target)
        program.dma(ST, OUTPUT, 0, 0, 32)
        image, relocations = program.seal()
        instance = bind(image, relocations, {OUTPUT: machine.bases[OUTPUT] + 1})
        with self.assertRaisesRegex(ValueError, "invalid DMA span"):
            machine.decode(instance.image, instance.hbm_sites)

    def test_partitions_cover_each_padded_output_beat(self):
        for rows in (1, 33, 65):
            for cols in (3, 17, 41, 80):
                for cores in range(1, 5):
                    tiles = partition(rows, cols, cores, row_grain=32, col_grain=16)
                    beats = [(row, col) for tile in tiles for row in range(tile.row_start, tile.row_stop)
                             for col in range(tile.col_start, tile.col_stop, 16)]
                    self.assertEqual(len(beats), len(set(beats)))
                    self.assertEqual(set(beats), {(r, c) for r in range(rows) for c in range(0, cols, 16)})

    def test_noncontiguous_switch_and_no_overlapping_writes(self):
        target = quad()
        source = bytes(range(128))
        machine = Interpreter(target, (b"", source, bytearray(128), bytearray(128)))

        def copy(src, dst, offset, size):
            program = Program(target)
            program.dma(LD, src, offset, 0, size)
            program.post(LD)
            program.wait(ST, LD, 1)
            program.dma(ST, dst, offset, 0, size)
            return decode(machine, program)

        workers = [copy(INPUT, WORK, offset, size) for offset, size in ((0, 32), (32, 32), (64, 64))]
        first = dict(zip(physical_cores(0xb, 4), workers, strict=True))
        self.assertEqual(list(first), [0, 1, 3])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            machine.audit_group({**first, 2: workers[0]}, WORK, 0, 128)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            machine.audit_group({0: workers[0]}, WORK, 0, 128)
        single = {physical_cores(0x4, 4)[0]: copy(WORK, OUTPUT, 0, 128)}
        final = {core: copy(OUTPUT, WORK, core * 32, 32) for core in physical_cores(0xf, 4)}
        for group, destination in ((first, WORK), (single, OUTPUT), (final, WORK)):
            machine.audit_group(group, destination, 0, 128)
            machine.execute_group(group)
        self.assertEqual(machine.regions[WORK], source)
        self.assertEqual(machine.regions[OUTPUT], source)
