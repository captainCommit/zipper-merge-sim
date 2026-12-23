"""Run with: python -m unittest"""
import math
import random
import unittest
from types import SimpleNamespace

from compare import run_one
from config import CLOSING_LANE, OPEN_LANE, Config
from drivers import SCRIPTED, Action, Driver, EarlyMerge, Mix, Temperament, Zipper
from metrics import Metrics
from simulation import Simulation


class NeverMerge(Driver):
    def decide(self, obs):
        return Action()


def run(name, flow, seed=0):
    return run_one((name, flow, seed, 900, 300))


class MetricsTest(unittest.TestCase):
    def passages(self, lanes, headway=2.0):
        m = Metrics(Config())
        m.passages = [(i * headway, lane) for i, lane in enumerate(lanes)]
        return m.alternation()

    def test_alternation(self):
        self.assertEqual(self.passages([0, 1, 0, 1, 0]), 1.0)
        self.assertEqual(self.passages([0, 0, 0, 0]), 0.0)
        self.assertEqual(self.passages([0, 0, 1, 1, 0]), 0.5)

    def test_alternation_ignores_cars_far_apart(self):
        self.assertTrue(math.isnan(self.passages([0, 1], 10.0)))

    def test_late_share(self):
        m = Metrics(Config())
        for x in (300, 900, 950, 990):
            m.lane_change_started(0, SimpleNamespace(lane=CLOSING_LANE, x=x))
        self.assertEqual(m.late_share(), 0.75)


class SimulationTest(unittest.TestCase):
    def test_same_seed_same_result(self):
        self.assertEqual(run("zipper", 1600), run("zipper", 1600))

    def test_cars_stop_and_stay_at_the_closure(self):
        sim = Simulation(Config(flow=600, closing_lane_share=1.0), lambda rng: NeverMerge())
        sim.run(600)
        self.assertEqual(sim.metrics.crashes, [])
        self.assertLess(max(c.x for c in sim.cars), sim.cfg.closure_x)

    def test_one_merge_is_one_lane_change(self):
        for lane_change_time in (2.3, 2.5, 2.7):    # ends on and between decisions
            with self.subTest(lane_change_time=lane_change_time):
                cfg = Config(flow=1200, lane_change_time=lane_change_time)
                sim = Simulation(cfg, lambda rng: EarlyMerge())
                starts = []
                sim.metrics.lane_change_started = lambda t, car: starts.append(car.id)
                sim.run(400)
                self.assertGreater(len(starts), 20)
                self.assertEqual(len(starts), len(set(starts)))

    def test_every_arrival_is_accounted_for(self):
        sim = Simulation(Config(flow=1600), lambda rng: Zipper())
        sim.run(900)
        done = sum(map(len, sim.metrics.delays.values()))
        left = len(sim.cars) + sum(map(len, sim.waiting))
        self.assertEqual(sim.metrics.crashes, [])
        self.assertEqual(done + left, sim._next_id)

    def test_no_crashes_and_no_gridlock(self):
        for name in SCRIPTED:
            for flow in (800, 1600, 2400):
                with self.subTest(driver=name, flow=flow):
                    r = run(name, flow)
                    self.assertEqual(r["crashes"], 0)
                    self.assertGreater(r["throughput"], 600)


class BehaviourTest(unittest.TestCase):
    """The metrics must tell the scripted styles apart in heavy traffic."""

    def test_labels(self):
        expected = {"early": "early", "late_no_yield": "late, not zipper", "zipper": "zipper"}
        for name, label in expected.items():
            for seed in (0, 1):
                with self.subTest(driver=name, seed=seed):
                    self.assertEqual(run(name, 2000, seed)["behaviour"], label)

    def test_late_share_follows_the_mix_of_drivers(self):
        shares = []
        for zippers in (0.0, 0.5, 1.0):
            sim = Simulation(Config(flow=1200), lambda rng, z=zippers:
                             Zipper() if rng.random() < z else EarlyMerge(), warmup=300)
            shares.append(sim.run(900)["late_share"])
        self.assertLess(shares[0], 0.1)
        self.assertTrue(0.3 < shares[1] < 0.7, shares)
        self.assertGreater(shares[2], 0.9)


class TemperamentTest(unittest.TestCase):
    def run_dial(self, opportunism, flow=2000):
        sim = Simulation(Config(flow=flow), lambda rng: Temperament.drawn(opportunism, rng),
                         0, 300)
        return sim.run(900)

    def test_the_dial_moves_the_merge_point(self):
        rule, opportunist = self.run_dial(0.0), self.run_dial(1.0)
        self.assertGreater(rule["merge_distance"], 500)
        self.assertLess(opportunist["merge_distance"], 100)
        self.assertGreater(opportunist["late_share"], 0.9)

    def test_only_opportunists_jump_the_queue(self):
        self.assertEqual(self.run_dial(0.0)["jumps"], 0)
        self.assertGreater(self.run_dial(1.0, 1600)["jumps"], 0)

    def test_mix_shares(self):
        with self.assertRaises(ValueError):
            Mix(0.5, 0.5, 0.5)
        mix, rng = Mix(0.2, 0.5, 0.3), random.Random(1)
        names = [mix(rng).name for _ in range(5000)]
        for name, share in zip(Mix.TYPES, (0.2, 0.5, 0.3)):
            self.assertAlmostEqual(names.count(name) / len(names), share, delta=0.03)

    def test_mixes_do_not_crash_or_gridlock(self):
        for shares in ((1, 0, 0), (0, 0, 1), (0.3, 0.4, 0.3)):
            for flow in (800, 2400):
                with self.subTest(mix=shares, flow=flow):
                    sim = Simulation(Config(flow=flow), Mix(*shares), 0, 300)
                    r = sim.run(900)
                    self.assertEqual(r["crashes"], 0)
                    self.assertGreater(r["throughput"], 600)
                    self.assertEqual(set(sim.metrics.delay_by_type()),
                                     {t for t, s in zip(Mix.TYPES, shares) if s})

    def test_a_few_opportunists_pass_the_rule_followers_queue(self):
        # Rule-followers queue in the open lane; the closing lane stays nearly empty and
        # fast, so opportunists overtake the queue and push in ahead of it.
        sim = Simulation(Config(flow=2000), Mix(0.8, 0, 0.2), 0, 480)
        speeds = {OPEN_LANE: [], CLOSING_LANE: []}
        for _ in range(9000):
            sim.step()
            if sim.time > 480 and sim.steps % 10 == 0:
                for car in sim.cars:
                    if 300 <= car.x < 700:
                        speeds[car.lane].append(car.speed)
        open_speed, closing_speed = (sum(v) / len(v) for v in speeds.values())
        self.assertGreater(closing_speed, open_speed + 3)
        places = sim.metrics.places_lost_by_type()
        self.assertGreater(places["rule-follower"], 0)
        self.assertLess(places["opportunist"], -5)
        self.assertEqual(sim.metrics.summary(sim.time)["crashes"], 0)

    def test_places_lost_is_zero_for_first_come_first_served(self):
        m = Metrics(Config())
        for i, name in enumerate(["a", "b", "a", "b"]):
            car = SimpleNamespace(id=i, lane=OPEN_LANE, target_lane=None, accel=0.0,
                                  x=Config().closure_x + 1,
                                  driver=SimpleNamespace(name=name))
            m.moved(1.0, car, Config().closure_x - 1)
        self.assertEqual(m.places_lost_by_type(), {"a": 0.0, "b": 0.0})


if __name__ == "__main__":
    unittest.main()
