"""Measures what drivers did, without knowing which kind of driver they were."""
import math
from statistics import mean, median

from config import CLOSING_LANE, OPEN_LANE, Config


def average(values):
    return mean(values) if values else math.nan


class Metrics:
    def __init__(self, cfg: Config, warmup: float = 0.0):
        self.cfg = cfg
        self.warmup = warmup
        self.merge_distances = []   # distance to closure when each merge began
        self.passages = []          # (time, lane used on entering the late zone)
        self.delays = {OPEN_LANE: [], CLOSING_LANE: []}   # by lane of arrival
        self.crashes = []           # (time, car ids, position), warm-up included
        self.queue_lengths = []
        self.hard_brakes = 0
        self.jumps = 0              # moves from the open lane into the closing lane
        self.delays_by_type = {}    # by driver name; for comparing kinds of driver only
        self.shifts_by_type = {}    # order passing the closure minus order of arrival
        self._passed = 0
        self._zone_lane = {}
        self._braking = set()
        self._zone_counts = [0, 0]
        self._last_sample = -math.inf

    # ---------- events from the simulation ----------
    def lane_change_started(self, t, car):
        if t < self.warmup:
            return
        if car.lane == CLOSING_LANE:
            self.merge_distances.append(self.cfg.closure_x - car.x)
        else:
            self.jumps += 1

    def moved(self, t, car, old_x):
        cfg = self.cfg
        if old_x < cfg.closure_x - cfg.late_zone <= car.x:
            # A car already on its way over counts as being in the lane it is joining.
            self._zone_lane[car.id] = car.lane if car.target_lane is None else car.target_lane
        if old_x < cfg.closure_x <= car.x:
            lane = self._zone_lane.pop(car.id, car.lane)
            if t >= self.warmup:
                self.passages.append((t, lane))
                # Ids are handed out in order of arrival.
                name = getattr(car.driver, "name", "driver")
                self.shifts_by_type.setdefault(name, []).append(self._passed - car.id)
            self._passed += 1
        if car.accel < -cfg.hard_brake:
            if car.id not in self._braking and t >= self.warmup:
                self.hard_brakes += 1
            self._braking.add(car.id)
        else:
            self._braking.discard(car.id)

    def exited(self, t, car):
        self._braking.discard(car.id)
        if t >= self.warmup:
            free_time = self.cfg.road_end / car.desired_speed
            delay = t - car.arrival_time - free_time
            self.delays[car.origin_lane].append(delay)
            name = getattr(car.driver, "name", "driver")
            self.delays_by_type.setdefault(name, []).append(delay)

    def crashed(self, t, ids, x):
        self.crashes.append((t, ids, x))
        for i in ids:
            self._zone_lane.pop(i, None)
            self._braking.discard(i)

    def sample(self, t, cars):
        """Once a second, record the queue and how the lanes are being used."""
        if t < self.warmup or t - self._last_sample < 1.0 - 1e-9:
            return
        self._last_sample = t
        cfg = self.cfg
        queued = [c.x for c in cars if c.speed < cfg.queue_speed and c.x < cfg.closure_x]
        self.queue_lengths.append(cfg.closure_x - min(queued) if queued else 0.0)
        for c in cars:
            if cfg.late_zone <= cfg.closure_x - c.x <= 2 * cfg.late_zone:
                self._zone_counts[c.lane] += 1

    # ---------- results ----------
    def late_share(self):
        """Fraction of merges that began inside the late zone."""
        d = self.merge_distances
        return sum(x <= self.cfg.late_zone for x in d) / len(d) if d else math.nan

    def alternation(self):
        """Of cars passing the closure close together, how often the lane switched.

        Lanes are the ones used at the start of the late zone, so cars that merged
        early count as open-lane traffic. 1 is a perfect zipper; random order with
        equal lanes gives 0.5.
        """
        return average([float(a[1] != b[1]) for a, b in zip(self.passages, self.passages[1:])
                        if b[0] - a[0] <= self.cfg.contested_headway])

    def closing_lane_use(self):
        """Share of cars in the closing lane just upstream of the late zone."""
        total = sum(self._zone_counts)
        return self._zone_counts[CLOSING_LANE] / total if total else math.nan

    def behaviour(self):
        """Label the pattern. Thresholds are judgement calls, not standards."""
        late, alternation = self.late_share(), self.alternation()
        if math.isnan(late) or math.isnan(alternation):
            return "no data"
        if late <= 0.2:
            return "early"
        if late >= 0.8:
            return "zipper" if alternation >= 0.75 else "late, not zipper"
        return "mixed"

    def delay_by_type(self):
        """Average delay of the cars that finished, by kind of driver."""
        return {name: average(d) for name, d in self.delays_by_type.items()}

    def places_lost_by_type(self):
        """How many places each kind of driver lost, on average, between arriving and
        passing the closure: positive means cars that arrived later got through first.
        Measured against the average of all drivers, so first come, first served is 0."""
        everyone = [s for shifts in self.shifts_by_type.values() for s in shifts]
        if not everyone:
            return {}
        base = average(everyone)
        return {name: average(s) - base for name, s in self.shifts_by_type.items()}

    def summary(self, now):
        hours = (now - self.warmup) / 3600
        delays = self.delays[OPEN_LANE] + self.delays[CLOSING_LANE]
        return {
            "behaviour": self.behaviour(),
            "merge_distance": median(self.merge_distances) if self.merge_distances else math.nan,
            "late_share": self.late_share(),
            "alternation": self.alternation(),
            "closing_lane_use": self.closing_lane_use(),
            "throughput": len(delays) / hours if hours > 0 else math.nan,
            "delay": average(delays),
            # Positive: cars arriving in the closing lane waited longer.
            "delay_gap": average(self.delays[CLOSING_LANE]) - average(self.delays[OPEN_LANE]),
            "queue_length": average(self.queue_lengths),
            "hard_brakes": self.hard_brakes,
            "jumps": self.jumps / hours if hours > 0 else math.nan,
            "crashes": len(self.crashes),
        }
