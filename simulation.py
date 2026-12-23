"""Two-lane road with a lane closure. No graphics here, so it can run fast."""
import math
import random
from bisect import bisect_left
from collections import deque
from dataclasses import replace
from typing import Callable

from car import Car, idm_accel
from config import CLOSING_LANE, OPEN_LANE, Config
from drivers import NO_CAR, Driver, Observation
from metrics import Metrics


class Simulation:
    def __init__(self, cfg: Config, make_driver: Callable[[random.Random], Driver],
                 seed: int = 0, warmup: float = 0.0):
        self.cfg = cfg
        self.make_driver = make_driver
        self.rng = random.Random(seed)
        self.metrics = Metrics(cfg, warmup)
        self.time = 0.0
        self.steps = 0
        self.cars: list[Car] = []
        self.waiting = [deque(), deque()]   # arrivals with no room to enter yet
        self.last_entered = [None, None]    # most recent car to enter each lane
        self._next_id = 0
        self._decision_steps = max(1, round(cfg.decision_interval / cfg.dt))
        self._next_arrival = [self._arrival_gap(lane) for lane in (OPEN_LANE, CLOSING_LANE)]
        self._index()

    # ---------- main loop ----------
    def step(self):
        self._arrivals()
        self._index()
        if self.at_decision:
            for car in self.cars:
                car.action = car.driver.decide(self.observe(car))
        for car in self.cars:
            self._try_start_lane_change(car)
        for car in self.cars:
            self._update_yield_target(car)
        for car in self.cars:
            car.accel = self._acceleration(car)
        self._move()
        self._remove_crashed()
        self.steps += 1
        self.time = self.steps * self.cfg.dt
        self.metrics.sample(self.time, self.cars)

    @property
    def at_decision(self):
        return self.steps % self._decision_steps == 0

    def run(self, duration: float):
        for _ in range(round(duration / self.cfg.dt)):
            self.step()
        return self.metrics.summary(self.time)

    # ---------- arrivals ----------
    def _arrival_gap(self, lane):
        """Random arrivals: a minimum headway plus an exponential wait."""
        share = self.cfg.closing_lane_share
        rate = self.cfg.flow * (share if lane == CLOSING_LANE else 1 - share) / 3600
        if rate <= 0:
            return math.inf
        low = self.cfg.min_arrival_headway
        mean_wait = 1 / rate - low
        if mean_wait <= 0:
            raise ValueError("flow is too high for min_arrival_headway")
        return low + self.rng.expovariate(1 / mean_wait)

    def _spread(self):
        return min(1.2, max(0.8, self.rng.gauss(1, self.cfg.driver_spread)))

    def _arrivals(self):
        cfg = self.cfg
        for lane in (OPEN_LANE, CLOSING_LANE):
            while self._next_arrival[lane] <= self.time:
                self.waiting[lane].append(Car(
                    id=self._next_id, driver=self.make_driver(self.rng),
                    origin_lane=lane, lane=lane, arrival_time=self._next_arrival[lane],
                    desired_speed=cfg.desired_speed * self._spread(),
                    headway=cfg.headway * self._spread()))
                self._next_id += 1
                self._next_arrival[lane] += self._arrival_gap(lane)
            if self.waiting[lane]:
                self._try_enter(self.waiting[lane], lane)

    def _try_enter(self, queue, lane):
        car = queue[0]
        ahead = min((c for c in self.cars if c.occupies(lane)), key=lambda c: c.x, default=None)
        car.speed = car.desired_speed
        if ahead is not None:
            gap = ahead.x - self.cfg.car_length
            # Enter no faster than the car ahead unless there is plenty of room.
            if gap < 60:
                car.speed = min(car.speed, ahead.speed)
            if gap < self.cfg.min_gap + car.speed * car.headway:
                return
        self.cars.append(queue.popleft())
        self.last_entered[lane] = car

    # ---------- who is around whom ----------
    def _index(self):
        self._lanes = [sorted((c.x, c.id, c) for c in self.cars if c.occupies(lane))
                       for lane in (OPEN_LANE, CLOSING_LANE)]

    def neighbours(self, car, lane):
        """(car ahead, car behind) in a lane. Equal positions are ordered by id."""
        row = self._lanes[lane]
        i = bisect_left(row, (car.x, car.id))
        behind = row[i - 1][2] if i > 0 else None
        if i < len(row) and row[i][2] is car:
            i += 1
        ahead = row[i][2] if i < len(row) else None
        return ahead, behind

    def _gap(self, rear, front):
        return front.x - self.cfg.car_length - rear.x

    def observe(self, car) -> Observation:
        ahead, behind = self.neighbours(car, car.lane)
        o_ahead, o_behind = self.neighbours(car, 1 - car.lane)
        front = (self._gap(car, ahead), ahead.speed) if ahead else NO_CAR
        rear = (self._gap(behind, car), behind.speed) if behind else NO_CAR
        o_front = (self._gap(car, o_ahead), o_ahead.speed) if o_ahead else NO_CAR
        o_rear = (self._gap(o_behind, car), o_behind.speed) if o_behind else NO_CAR
        return Observation(
            car.speed, car.desired_speed, car.lane, car.changing,
            self.cfg.closure_x - car.x, *front, *rear, *o_front, *o_rear,
            lane_speed_ahead=self._speed_ahead(car, car.lane),
            other_lane_speed_ahead=self._speed_ahead(car, 1 - car.lane),
            signal_ahead=self._signaller_ahead(car) is not None,
            yields_given=car.yields_given)

    def _speed_ahead(self, car, lane):
        row = self._lanes[lane]
        total = count = 0
        for i in range(bisect_left(row, (car.x, car.id)), len(row)):
            x, _, other = row[i]
            if x > car.x + self.cfg.sight_distance:
                break
            if other is not car:
                total += other.speed
                count += 1
        return total / count if count else car.desired_speed

    # ---------- cooperation ----------
    def _signaller_ahead(self, car):
        """The first car that could slot in between this car and its leader."""
        leader, _ = self.neighbours(car, car.lane)
        limit = car.x + self.cfg.coop_range
        if leader:
            limit = min(limit, leader.x)
        row = self._lanes[1 - car.lane]
        found = None
        for i in range(bisect_left(row, (car.x, car.id)), len(row)):
            other = row[i][2]
            if other.x > limit:
                break
            if other is not car and other.action.signal and not other.changing:
                found = other    # keep going: the one furthest ahead goes first
        return found

    def _can_open_gap(self, car):
        """Whether there is still room to stop behind a car waiting at the closure.

        Past that point, giving way would leave both drivers waiting forever.
        """
        cfg = self.cfg
        stop_at = car.x + car.speed ** 2 / (2 * cfg.coop_decel)
        return stop_at <= cfg.closure_x - 1.0 - cfg.car_length - cfg.min_gap

    def _update_yield_target(self, car):
        target = car.yield_target
        if target is not None:
            if target.occupies(car.lane):
                car.yields_given += 1
                car.yield_target = None
            elif (not target.action.signal or target.x < car.x
                  or target.x - car.x > self.cfg.coop_range):
                car.yield_target = None
        if not car.action.give_way or car.changing or not self._can_open_gap(car):
            car.yield_target = None
        elif car.yield_target is None:
            car.yield_target = self._signaller_ahead(car)

    # ---------- lane changes ----------
    def _try_start_lane_change(self, car):
        if not car.action.change_lane or car.changing or car.x >= self.cfg.closure_x:
            return
        target = 1 - car.lane
        if target == CLOSING_LANE and self.cfg.closure_x - car.x < self.cfg.late_zone:
            return
        if not self._safe_to_change(car, target):
            return
        car.target_lane = target
        car.progress = 0.0
        self.metrics.lane_change_started(self.time, car)
        self._index()   # so the next car this step sees the space is taken

    def _safe_to_change(self, car, lane):
        """Whether the gap is big enough. A pushy driver accepts making the car behind
        brake harder than the safe limit."""
        cfg = self.cfg
        ahead, behind = self.neighbours(car, lane)
        if ahead:
            gap = self._gap(car, ahead)
            if gap < cfg.merge_min_gap or idm_accel(car, gap, ahead.speed, cfg) < -cfg.safe_decel:
                return False
        if behind:
            gap = self._gap(behind, car)
            limit = cfg.safe_decel + car.driver.pushiness
            if gap < cfg.merge_min_gap or idm_accel(behind, gap, car.speed, cfg) < -limit:
                return False
        return True

    # ---------- speed ----------
    def _acceleration(self, car):
        cfg = self.cfg
        accel = idm_accel(car, math.inf, 0.0, cfg)
        for lane in (OPEN_LANE, CLOSING_LANE):
            if car.occupies(lane):
                ahead, _ = self.neighbours(car, lane)
                if ahead:
                    accel = min(accel, idm_accel(car, self._gap(car, ahead), ahead.speed, cfg))

        # Line up behind the gap I want, or open one for someone else.
        if car.action.signal and not car.changing:
            ahead, _ = self.neighbours(car, 1 - car.lane)
            if ahead and ahead.x - car.x < cfg.coop_range:
                accel = min(accel, self._cooperative(car, ahead))
        if car.yield_target is not None:
            accel = min(accel, self._cooperative(car, car.yield_target))

        if car.occupies(CLOSING_LANE) and car.x < cfg.closure_x:
            room = max(cfg.closure_x - 1.0 - car.x, 0.01)
            needed = car.speed ** 2 / (2 * room)
            if needed >= cfg.barrier_decel:
                accel = min(accel, -needed)
            elif room < 1.0:
                accel = min(accel, -car.speed / cfg.dt)   # stop, don't creep
        return max(accel, -cfg.max_decel)

    def _cooperative(self, car, other):
        """Follow a car in the other lane, gently and without stopping for it."""
        if car.speed < other.speed - 2.0:
            return math.inf
        return max(idm_accel(car, self._gap(car, other), other.speed, self.cfg),
                   -self.cfg.coop_decel)

    # ---------- movement ----------
    def _move(self):
        cfg = self.cfg
        now = self.time + cfg.dt
        staying = []
        for car in self.cars:
            old_x = car.x
            speed = max(0.0, car.speed + car.accel * cfg.dt)
            car.x += 0.5 * (car.speed + speed) * cfg.dt
            car.speed = speed
            if car.changing:
                car.progress += cfg.dt / cfg.lane_change_time
                if car.progress >= 1.0 - 1e-9:
                    car.lane, car.target_lane, car.progress = car.target_lane, None, 0.0
                    # The request is fulfilled. Left in place until the next decision,
                    # it would send the car straight back.
                    car.action = replace(car.action, signal=False, change_lane=False)
            self.metrics.moved(now, car, old_x)
            if car.x >= cfg.road_end:
                self.metrics.exited(now, car)
            else:
                staying.append(car)
        self.cars = staying

    def _remove_crashed(self):
        """Log crashes and clear the cars away, so a run always completes."""
        crashed = set()
        now = self.time + self.cfg.dt
        self._index()
        for row in self._lanes:
            for (_, _, rear), (_, _, front) in zip(row, row[1:]):
                if self._gap(rear, front) < 0 and not {rear, front} <= crashed:
                    crashed.update((rear, front))
                    self.metrics.crashed(now, (rear.id, front.id), front.x)
        for car in self.cars:
            if car.occupies(CLOSING_LANE) and car.x >= self.cfg.closure_x and car not in crashed:
                crashed.add(car)
                self.metrics.crashed(now, (car.id,), car.x)
        if crashed:
            self.cars = [c for c in self.cars if c not in crashed]
            self._index()
