"""One learning driver in scripted traffic, as a Gymnasium environment.

The reward covers only the driver's own trip. It says nothing about when to merge.
"""
import math
import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from config import CLOSING_LANE, Config
from drivers import SCRIPTED, Action, Driver, Observation
from simulation import Simulation

# ---------- translating between the simulation and a neural network ----------
LANE_CHOICES = ((False, False), (True, False), (True, True))   # (signal, change_lane)
SPEED_CHOICES = (1.0, 0.75, 0.5)                               # share of desired speed
ACTION_SIZES = (len(LANE_CHOICES), len(SPEED_CHOICES), 2)      # last one: give way
OBS_SIZE = 19


def encode(o: Observation) -> np.ndarray:
    def gap(g):
        return min(g, 100.0) / 100.0

    def relative(g, v):
        return (v - o.speed) / 20.0 if g < 100.0 else 0.0

    d = o.distance_to_closure
    return np.array([
        o.speed / 20.0, o.desired_speed / 20.0, o.lane, o.changing,
        d / 1000.0, min(max(d, 0.0), 150.0) / 150.0, d <= 0,
        gap(o.front_gap), relative(o.front_gap, o.front_speed),
        gap(o.rear_gap), relative(o.rear_gap, o.rear_speed),
        gap(o.other_front_gap), relative(o.other_front_gap, o.other_front_speed),
        gap(o.other_rear_gap), relative(o.other_rear_gap, o.other_rear_speed),
        o.lane_speed_ahead / 20.0, o.other_lane_speed_ahead / 20.0,
        o.signal_ahead, min(o.yields_given, 3) / 3.0,
    ], dtype=np.float32)


def decode(choice, desired_speed: float) -> Action:
    signal, change = LANE_CHOICES[int(choice[0])]
    return Action(signal, change, bool(choice[2]), SPEED_CHOICES[int(choice[1])] * desired_speed)


# ---------- what a trip costs the driver, in seconds ----------
@dataclass(frozen=True)
class Costs:
    crash: float = 300.0
    lane_change: float = 1.5   # per lane change; without it, drivers learn to weave
    braking: float = 0.2       # per second, per (m/s^2 beyond comfortable) squared
    tailgating: float = 0.5    # per second spent closer than the limit below
    tailgating_headway: float = 0.5


def advance(sim: Simulation, car, costs: Costs, log: dict | None = None):
    """Run to the next decision. Returns (seconds of delay, cost, finished, crashed).

    Delay adds up to the trip time minus the time on an empty road. If log is given,
    the distance to the closure when the car first starts leaving the closing lane
    is put in log["merge_distance"].
    """
    cfg = sim.cfg
    delay = extra = 0.0
    while True:
        old_x, was_changing = car.x, car.changing
        sim.step()
        if car.changing and not was_changing:
            extra += costs.lane_change
            if log is not None and car.lane == CLOSING_LANE:
                log.setdefault("merge_distance", cfg.closure_x - car.x)
        delay += cfg.dt - (car.x - old_x) / car.desired_speed
        extra += costs.braking * cfg.dt * max(0.0, -car.accel - cfg.comfort_decel) ** 2
        if car.x >= cfg.road_end:
            return delay, delay + extra, True, False
        if car not in sim.cars:
            return delay, delay + extra + costs.crash, False, True
        ahead, _ = sim.neighbours(car, car.lane)
        if ahead and car.speed > 2.0:
            gap = ahead.x - cfg.car_length - car.x
            if gap < costs.tailgating_headway * car.speed:
                extra += costs.tailgating * cfg.dt
        if sim.at_decision:
            return delay, delay + extra, False, False


def next_entrant(sim: Simulation, max_wait: float = 120.0):
    """Wait for a car to enter the closing lane, up to its first decision."""
    before, limit = sim.last_entered[CLOSING_LANE], sim.time + max_wait
    while sim.last_entered[CLOSING_LANE] is before:
        if sim.time > limit:
            return None
        sim.step()
    car = sim.last_entered[CLOSING_LANE]
    while not sim.at_decision:
        sim.step()
    return car


class Puppet(Driver):
    """Does whatever it was last told to."""
    name = "learner"

    def __init__(self):
        self.action = Action()

    def decide(self, obs):
        return self.action


class MergeEnv(gym.Env):
    REWARD_SCALE = 0.1
    MAX_TRIP = 600.0        # seconds
    TRAFFIC_LIFETIME = 900.0

    def __init__(self, flows=(800.0, 2400.0), heavy=(1800.0, 2400.0), heavy_share=0.5,
                 costs=Costs()):
        # Extra practice in heavy traffic, where the merging decision matters most.
        self.flows, self.heavy, self.heavy_share = flows, heavy, heavy_share
        self.costs = costs
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete(ACTION_SIZES)
        self.sim = None

    def _new_traffic(self):
        """Random traffic level and a random mix of scripted drivers."""
        r = self.np_random
        mix = r.dirichlet([0.5] * len(SCRIPTED))
        drivers = [d() for d in SCRIPTED.values()]
        flows = self.heavy if r.random() < self.heavy_share else self.flows
        self.sim = Simulation(Config(flow=float(r.uniform(*flows))),
                              lambda rng: rng.choices(drivers, mix)[0],
                              seed=int(r.integers(2 ** 31)))
        self.sim.run(float(r.uniform(90, 300)))
        self.expires = self.sim.time + self.TRAFFIC_LIFETIME

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim = None
        while True:
            if self.sim is None or self.sim.time > self.expires:
                self._new_traffic()
            self.car = next_entrant(self.sim)
            if self.car is None:
                self.sim = None
                continue
            self.car.driver = Puppet()
            # Half the trips hand over control part-way along the closing lane.
            # Otherwise an untrained driver, which changes lane almost at once,
            # would never find out what merging late is like.
            if self.np_random.random() < 0.5:
                start, limit = self.np_random.uniform(0, 950), self.sim.time + 180
                while self.car.x < start and self.sim.time < limit:
                    if any(advance(self.sim, self.car, self.costs)[2:]):
                        break
            if self.car in self.sim.cars:
                break
        self.started = self.sim.time
        # What the trip looked like, reported when it ends; for watching training only.
        self.trip = {"delay": 0.0, "from_entry": self.car.x < 50.0, "flow": self.sim.cfg.flow}
        return encode(self.sim.observe(self.car)), {}

    def step(self, choice):
        car = self.car
        car.driver.action = decode(choice, car.desired_speed)
        delay, cost, finished, crashed = advance(self.sim, car, self.costs, self.trip)
        self.trip["delay"] += delay
        timed_out = self.sim.time - self.started >= self.MAX_TRIP
        if finished or crashed:
            obs = np.zeros(OBS_SIZE, np.float32)
        else:
            obs = encode(self.sim.observe(car))
            if timed_out:
                self.sim = None     # leave this car behind and start afresh
        info = {}
        if finished or crashed or timed_out:
            info["trip"] = {**self.trip, "crashed": crashed, "finished": finished,
                            "merge_distance": self.trip.get("merge_distance", math.nan)}
        return obs, -cost * self.REWARD_SCALE, finished or crashed, timed_out, info


def env_worker(pipe, seed):
    """Run one environment in its own process; None means reset, anything else is an action."""
    env = MergeEnv()
    env.reset(seed=seed)
    try:
        while True:
            choice = pipe.recv()
            if choice is None:
                pipe.send(env.reset()[0])
                continue
            obs, reward, ended, cut, info = env.step(choice)
            if ended or cut:
                info = {**info, "terminal_observation": obs,
                        "TimeLimit.truncated": cut and not ended}
                obs, _ = env.reset()
            pipe.send((obs, reward, ended or cut, info))
    except (EOFError, OSError):
        pass


class LearnedDriver(Driver):
    """A trained network. Always takes its most likely choice."""
    name = "learned"

    def __init__(self, path):
        with np.load(path) as data:
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(len(data.files) // 2)]

    def scores(self, x):
        column = (slice(None),) + (None,) * (x.ndim - 1)   # biases broadcast over columns
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b[column])
        w, b = self.layers[-1]
        return np.split(w @ x + b[column], np.cumsum(ACTION_SIZES)[:-1], axis=0)

    def choose(self, x):
        return [int(s.argmax()) for s in self.scores(x)]

    def probabilities(self, x):
        """Chance of each option, per choice. x may be one observation or a column of them."""
        out = []
        for s in self.scores(x):
            e = np.exp(s - s.max(axis=0))
            out.append(e / e.sum(axis=0))
        return out

    def decide(self, obs):
        return decode(self.choose(encode(obs)), obs.desired_speed)

    def __deepcopy__(self, memo):
        return self     # holds no per-car state, so copies of the traffic can share it


def merge_map(driver: LearnedDriver, distances, speeds, desired_speed=22.0):
    """How likely the driver is to move out of the closing lane, at each distance to the
    closure (columns) and speed of traffic in both lanes (rows).

    The traffic is made up: both lanes move at the same speed with ordinary gaps, so the
    only thing that changes is where the car is and how congested the road is.
    """
    rows = []
    for v in speeds:
        gap = 2.0 + 1.5 * v
        obs = [encode(Observation(
            speed=v, desired_speed=desired_speed, lane=CLOSING_LANE, changing=False,
            distance_to_closure=d, front_gap=gap, front_speed=v, rear_gap=gap, rear_speed=v,
            other_front_gap=gap, other_front_speed=v, other_rear_gap=gap, other_rear_speed=v,
            lane_speed_ahead=v, other_lane_speed_ahead=v, signal_ahead=False, yields_given=0))
            for d in distances]
        lane = driver.probabilities(np.stack(obs, axis=1))[0]
        rows.append(lane[LANE_CHOICES.index((True, True))])
    return np.array(rows)
