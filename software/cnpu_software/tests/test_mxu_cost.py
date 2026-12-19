import unittest

from cnpu_fixtures import quad
from offline.backend.mxu_run import decode_run
from offline.mxu_cost import BASE, SHAPES, estimate, operand, share_packed_reads, tile_classes
from offline.mxu_sweep import attention_segments, evaluate, options


def run(m, n, k, *, packed=True, bias=True, a=0, a_stride=None):
    mode = int(packed) | (2 if bias else 0)
    config = (0, a_stride or ((2 * k + 31) // 32 * 32), 2, 2 if packed else 2 * k,
              16 if packed else 2, m | n << 16, k, n * 2, mode, 0xd000, 0,
              ((k + 3) // 4) * 64 if packed else 0)
    return decode_run(quad(), config, (a >> 1) | (0x4000 >> 1) << 18 | (0x12000 >> 1) << 36)


class TestMXUCost(unittest.TestCase):
    def test_alignment_classes_and_tail(self):
        self.assertEqual(list(tile_classes(38, 4, 2)), [(0, 4, 5), (4, 4, 4), (36, 2, 1)])
        self.assertEqual(operand(30, 1, 0, 2, 7, 32, False)[0], 3)
        self.assertEqual(operand(32, 8, 128, 2, 64, 64, True, True)[0], 24)

    def test_current_rtl_reference_cycles(self):
        # MXUSpec.compareBlocks uses these exact shapes, pitches and biases.
        for m, n, k, expected, tolerance in ((4, 8, 16, 20, 2), (32, 64, 128, 2353, 55),
                                              (32, 128, 128, 4593, 105), (1, 64, 128, 292, 5),
                                              (16, 32, 32, 211, 25), (4, 8, 3, 17, 6)):
            with self.subTest(m=m, n=n, k=k):
                cost = estimate(run(m, n, k, packed=k != 3))
                self.assertLessEqual(abs(cost.cycles - expected), tolerance)

    def test_wide_shape_cannot_eliminate_weight_beats(self):
        operation = run(1, 64, 128)
        shapes = {shape.name: shape for shape in SHAPES}
        base, wide, shared = (estimate(operation, shapes[name], tune=True)
                              for name in ("4x8", "2x16", "2x16-shared"))
        self.assertEqual(wide.steps * 2, base.steps)
        self.assertEqual(wide.reads_b, base.reads_b)
        self.assertLess(shared.cycles, wide.cycles)
        self.assertEqual(shared.reads_b + (shared.reads_a - base.reads_a) // 2, base.reads_b)
        for a in range(10):
            for b in range(10):
                best = share_packed_reads(a, b)
                self.assertEqual(max(a + 2 * best, b - best),
                                 min(max(a + 2 * moves, b - moves) for moves in range(b + 1)))

    def test_rocket_attention_keeps_real_score_layout(self):
        shape = next(shape for shape in SHAPES if shape.name == "8x4")
        scenarios = [("fixed", (BASE,), False, 1), ("tuned-base", (BASE,), True, 1),
                     (shape.name, (BASE, shape), True, 1)]
        totals, operators = evaluate(attention_segments(quad(), [(127, 1)]), scenarios)
        scores = next(item for item in operators if item["mnk"] == (128, 4, 64))
        self.assertEqual(scores["totals"]["calls"], 8)
        self.assertLess(scores["totals"][shape.name], scores["totals"]["4x8"])
        self.assertLess(totals[shape.name]["critical_cycles"], totals["tuned-base"]["critical_cycles"])

    def test_ranked_groups_have_distinct_geometries(self):
        for _, modes, _, _ in options(1.03):
            self.assertEqual(len(modes), len({(mode.m, mode.n) for mode in modes}))
