"""Run with: python -m unittest"""
import copy
import os
import tempfile
import unittest

import numpy as np

import evaluate
from config import CLOSING_LANE, Config
from drivers import FixedMerge, LateMerge, Zipper
from learning import (ACTION_SIZES, OBS_SIZE, Costs, LearnedDriver, MergeEnv, advance, decode,
                      merge_map, next_entrant)
from simulation import Simulation


class LearningTest(unittest.TestCase):
    def test_delay_is_trip_time_minus_empty_road_time(self):
        driver = Zipper()
        sim = Simulation(Config(flow=1600), lambda rng: driver)
        sim.run(120)
        car = next_entrant(sim)
        start, x, total, done = sim.time, car.x, 0.0, False
        while not done:
            delay, _, done, crashed = advance(sim, car, Costs())
            self.assertFalse(crashed)
            total += delay
        expected = (sim.time - start) - (car.x - x) / car.desired_speed
        self.assertAlmostEqual(total, expected, places=6)

    def test_each_lane_change_is_charged_once(self):
        totals = []
        for price in (0.0, 1.5):
            sim = evaluate.make_traffic("early", 800, 1)
            sim.run(120)
            car = next_entrant(sim)
            car.driver = FixedMerge(700)
            total, done = 0.0, False
            while not done:
                _, cost, done, crashed = advance(sim, car, Costs(lane_change=price))
                self.assertFalse(crashed)
                total += cost
            totals.append(total)
        self.assertAlmostEqual(totals[1] - totals[0], 1.5)

    def test_copied_traffic_replays_identically(self):
        sim = evaluate.make_traffic("mixed", 2000, 1)
        sim.run(200)
        car = next_entrant(sim)
        results = []
        for _ in range(2):
            world, ego = copy.deepcopy((sim, car))
            results.append(evaluate.drive(world, ego, LateMerge()))
        self.assertEqual(results[0], results[1])
        self.assertIn(car, sim.cars)

    def test_trips_start_in_the_closing_lane_and_end(self):
        env = MergeEnv()
        env.reset(seed=3)
        for _ in range(3):
            self.assertEqual(env.car.lane, CLOSING_LANE)
            done = False
            while not done:
                _, reward, ended, cut, _ = env.step((2, 0, 0))   # merge when possible
                self.assertTrue(np.isfinite(reward))
                done = ended or cut
            env.reset()

    def test_decode_covers_every_choice(self):
        self.assertEqual(ACTION_SIZES, (3, 3, 2))
        self.assertFalse(decode((0, 0, 0), 20).signal)
        self.assertFalse(decode((1, 0, 0), 20).change_lane)
        action = decode((2, 2, 1), 20)
        self.assertEqual((action.signal, action.change_lane, action.give_way,
                          action.target_speed), (True, True, True, 10))

    def test_learned_driver_takes_the_highest_scoring_choice(self):
        # No hidden layers: the scores are just the biases, one block per decision.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "driver.npz")
            np.savez(path, w0=np.zeros((8, OBS_SIZE)), b0=np.array([0, 0, 1, 0, 1, 0, 1, 0.0]))
            self.assertEqual(LearnedDriver(path).choose(np.zeros(OBS_SIZE)), [2, 1, 0])

    def test_probabilities_match_choices_and_work_on_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "driver.npz")
            rng = np.random.default_rng(0)
            np.savez(path, w0=rng.normal(size=(5, OBS_SIZE)), b0=rng.normal(size=5),
                     w1=rng.normal(size=(8, 5)), b1=rng.normal(size=8))
            driver = LearnedDriver(path)
            x = rng.normal(size=(OBS_SIZE, 4))
            together = driver.probabilities(x)
            for j in range(4):
                alone = driver.probabilities(x[:, j])
                for a, b in zip(alone, together):
                    np.testing.assert_allclose(a, b[:, j])
                    self.assertAlmostEqual(a.sum(), 1.0)
                self.assertEqual([int(p.argmax()) for p in alone], driver.choose(x[:, j]))
            grid = merge_map(driver, np.linspace(0, 1000, 6), [0, 10, 20])
            self.assertEqual(grid.shape, (3, 6))
            self.assertTrue(((grid >= 0) & (grid <= 1)).all())

    def test_each_trip_reports_what_happened(self):
        env = MergeEnv()
        env.reset(seed=3)
        trips = []
        while len(trips) < 3:
            _, _, ended, cut, info = env.step((2, 0, 0))   # merge when possible
            if ended or cut:
                trips.append(info["trip"])
                env.reset()
            else:
                self.assertNotIn("trip", info)
        for trip in trips:
            self.assertTrue(trip["finished"])
            self.assertFalse(trip["crashed"])
            if trip["from_entry"]:
                self.assertGreater(trip["merge_distance"], 150)   # merged early, as told
            self.assertTrue(np.isfinite(trip["delay"]))


if __name__ == "__main__":
    unittest.main()
