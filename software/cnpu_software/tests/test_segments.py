"""Check counter rebasing and independent launches on disjoint SRAM leases."""
from dataclasses import dataclass
from io import BytesIO
import unittest

from cnpu_fixtures import quad
from offline.backend.binder import ImageBinder, Lease, write_relocations
from offline.backend.kernels.matmul import Tensor
from offline.backend.program import INPUT, LD, OUTPUT, ST, WORK
from offline.backend.segments import compose, place_activations
from offline.backend.tiling import partition
from offline.sim.interpreter import Interpreter


@dataclass
class Copy:
    name: str
    src: str
    rows: int = 4

    @property
    def inputs(self):
        return [self.src]

    def tiles(self, target, cores):
        return partition(self.rows, 16, cores, row_grain=1, col_grain=16)

    def emit(self, program, weights, tensors, dst, tile):
        src = tensors[self.src]
        for ticket, row in enumerate(range(tile.row_start, tile.row_stop), 1):
            program.wait(LD, ST, ticket - 1)
            program.dma(LD, src.region, src.offset + row * 32, 0, 32)
            program.post(LD)
            program.wait(ST, LD, ticket)
            program.dma(ST, dst.region, dst.offset + row * 32, 0, 32)
            program.post(ST)


class Segments(unittest.TestCase):
    def test_disjoint_contexts_and_stage_counter_epochs(self):
        target = quad()
        shared = bytearray(target.shared_spm_bytes)
        stages = [Copy("a", "x"), Copy("b", "a"), Copy("c", "b"), Copy("y", "c")]
        tensors = {"x": Tensor(4, 16, INPUT), "y": Tensor(4, 16, OUTPUT),
                   **{name: Tensor(4, 16, WORK, i * 128) for i, name in enumerate("abc")}}
        placed, peak = place_activations(stages, tensors, target, {"y"}, 256)
        self.assertEqual(peak, 256)
        self.assertEqual(placed["a"].offset, placed["c"].offset)
        self.assertNotEqual(placed["a"].offset, placed["b"].offset)
        workers = []
        for context in range(2):
            source = bytes((i + context) % 256 for i in range(128))
            output = bytearray(128)
            machine = Interpreter(target, (b"", source, bytearray(384), output), shared_spm=shared)
            lease = Lease(target.shared_spm_base + context * 256, 256)
            programs = {}
            for role, program in enumerate(compose(stages, target, None, {**tensors, **placed}, 2)):
                image, records = program.seal()
                table = BytesIO()
                index = write_relocations(table, records)
                binder = ImageBinder(image, table.getvalue(), index)
                binder.bind(dict(enumerate(machine.bases)))
                # Both contexts use the same local event numbers.
                binder.bind_lease(target, lease, 0, 2)
                programs[role + 2 * context] = machine.decode(
                    image, binder.hbm_sites, lease=lease, event_sites=binder.event_sites, event_range=(0, 2))
            workers.append((machine.iterate_segment(programs, seed=context + 1), output, source))
        for worker in workers[1:]:
            next(worker[0])
        active = [worker[0] for worker in workers]
        while active:
            active = [worker for worker in active if next(worker, False)]
        for _, output, source in workers:
            self.assertEqual(output, source)
