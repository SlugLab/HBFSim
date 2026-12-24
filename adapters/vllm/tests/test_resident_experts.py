import pathlib
import random
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import resident_experts as rx

MIB = 1 << 20
META = {"experts": 4, "bytes": 48 * MIB, "w13_expert_bytes": 4 * MIB, "w2_expert_bytes": 2 * MIB,
        "layers": {"0": {"w13": 0, "w2": 16 * MIB}, "1": {"w13": 24 * MIB, "w2": 40 * MIB}}}


class Planning(unittest.TestCase):
    def test_layout(self):
        layout = rx.Layout(META)
        self.assertEqual(layout.spans(1, [2]), [(32 * MIB, 4 * MIB), (44 * MIB, 2 * MIB)])
        self.assertEqual(layout.chunks(1, [2], 2 * MIB), [16, 17, 22])
        every = [c for l in (0, 1) for c in layout.chunks(l, range(4), 2 * MIB)]
        self.assertEqual(sorted(every), list(range(24)))

    def test_segments_cover_every_call_within_the_limit(self):
        random.seed(2)
        routes = [(i % 6, tuple(sorted(random.sample(range(20), random.randint(1, 8))))) for i in range(300)]
        plan = rx.segments(routes, 25)
        starts = sorted(plan)
        self.assertEqual(starts[0], 0)
        for a, b in zip(starts, starts[1:] + [len(routes)]):
            need = {(l, e) for l, es in routes[a:b] for e in es}
            self.assertEqual(set(plan[a]), need)
            self.assertLessEqual(len(need), 25)
        with self.assertRaises(ValueError):
            rx.segments([(0, tuple(range(9)))], 8)

    def test_static_keeps_the_popular_experts(self):
        warm = [(0, (1, 2)), (1, (0,)), (0, (2, 3)), (1, (0,))]
        plan = rx.hbm_plan("static", 2, warm, [(0, (2, 3)), (1, (0, 1))])
        self.assertEqual(plan.initial, [(0, 2), (1, 0)])
        self.assertEqual((plan.hits, plan.misses), ([(2,), (0,)], [(3,), (1,)]))

    def test_lru_against_a_list(self):
        random.seed(5)
        make = lambda n: [(i % 5, tuple(sorted(random.sample(range(12), random.randint(1, 5))))) for i in range(n)]
        warm, routes = make(60), make(400)
        for count in (0, 3, 7, 30, 60):
            held = []
            hits = []
            for layer, experts in warm + routes:
                hits.append(tuple(e for e in experts if (layer, e) in held))
                for e in experts:
                    if (layer, e) in held:
                        held.remove((layer, e))
                    held.append((layer, e))
                held = held[len(held) - count:] if len(held) > count else held
            plan = rx.hbm_plan("lru", count, warm, routes)
            self.assertEqual(plan.hits, hits[60:])
            self.assertEqual(plan.final, held)
            for (_, experts), a, b in zip(routes, plan.hits, plan.misses):
                self.assertEqual(sorted(a + b), sorted(experts))

    def test_step_placement_follows_the_plan_of_each_step(self):
        routes = [(0, (1, 2)), (1, (3,)), (0, (2,)), (1, (3, 4))]
        none = rx.HbmPlan([], routes, 0, "static")
        some = rx.HbmPlan([(0, 2), (1, 3)], routes, 2, "static")
        self.assertEqual(rx.step_placement([none, some], routes, 2),
                         [([], [(0, 1), (0, 2), (1, 3)]), ([(0, 2), (1, 3)], [(1, 4)])])
        with self.assertRaises(ValueError):
            rx.step_placement([none], routes, 2)

    def test_clock(self):
        clock = rx.Clock()
        clock.pause(1.0, 2.0)
        clock.pause(4.0, 4.5)
        self.assertAlmostEqual(clock.active(0.5, 5.0), 3.0)
        self.assertAlmostEqual(clock.active(2.0, 3.0), 1.0)

    def test_gpu_time_sums_pieces_and_reports_a_stall(self):
        class Event:
            def __init__(self, at):
                self.at = at

            def elapsed_time(self, other):
                return other.at - self.at

        gpu = object.__new__(rx.GpuTime)
        gpu.stalled = False
        gpu.pieces = [(1, Event(0.0), Event(2.0)), (1, Event(5.0), Event(6.0)), (2, Event(9.0), Event(9.5))]
        self.assertEqual(gpu.take(3), [0.0, 0.003, 0.0005])
        self.assertEqual(gpu.take(3), [0.0] * 3)
        gpu.stalled = True
        with self.assertRaises(RuntimeError):
            gpu.take(3)
        gpu.begin(1)  # after a stall no gate is closed again: no driver call


if __name__ == "__main__":
    unittest.main()
