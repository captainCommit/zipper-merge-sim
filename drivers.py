"""Drivers: each sees only its own Observation and returns an Action.

A learned driver will plug in here by implementing the same decide() method.
"""
import math
from dataclasses import dataclass

from config import CLOSING_LANE

NO_CAR = (math.inf, 0.0)   # gap and speed reported when nobody is there


@dataclass(frozen=True)
class Observation:
    speed: float
    desired_speed: float
    lane: int
    changing: bool
    distance_to_closure: float   # negative once past it
    # Gaps are bumper to bumper, inf if nobody is there, negative if alongside.
    front_gap: float
    front_speed: float
    rear_gap: float
    rear_speed: float
    other_front_gap: float
    other_front_speed: float
    other_rear_gap: float
    other_rear_speed: float
    # Average speed of the cars in sight, or my desired speed if the lane is empty.
    lane_speed_ahead: float
    other_lane_speed_ahead: float
    signal_ahead: bool           # someone just ahead wants to move into my lane
    yields_given: int            # how many cars I have already let in


@dataclass(frozen=True)
class Action:
    signal: bool = False         # ask for a gap and line up with it
    change_lane: bool = False    # move over as soon as it is safe
    give_way: bool = False       # open a gap for one signalling car
    target_speed: float | None = None   # None means my own desired speed


class Driver:
    name = "driver"
    # How much harder than the road's safe limit (m/s^2) this driver will make the car
    # behind brake when it pushes into a gap. 0 for everyone but opportunists.
    pushiness = 0.0

    def decide(self, obs: Observation) -> Action:
        raise NotImplementedError


class EarlyMerge(Driver):
    """Leaves the closing lane as soon as the warning sign is visible."""
    name = "early"
    sign_distance = 700.0

    def decide(self, obs):
        if obs.lane == CLOSING_LANE:
            go = obs.distance_to_closure <= self.sign_distance
            return Action(signal=go, change_lane=go)
        return Action(give_way=obs.yields_given < 1)


class FixedMerge(Driver):
    """Merges from a chosen distance on and never gives way. A yardstick for learners."""
    def __init__(self, distance):
        self.distance = distance
        self.name = f"merge_{distance:.0f}m"

    def decide(self, obs):
        go = obs.lane == CLOSING_LANE and obs.distance_to_closure <= self.distance
        return Action(signal=go, change_lane=go)


class LateMerge(Driver):
    """Uses the closing lane to the end. Open-lane drivers do not make room."""
    name = "late_no_yield"
    signal_distance = 200.0

    def decide(self, obs):
        if obs.lane == CLOSING_LANE:
            # Leave enough road to finish the manoeuvre at the current speed.
            merge_distance = max(30.0, 6.0 * obs.speed)
            return Action(
                signal=obs.distance_to_closure <= self.signal_distance,
                change_lane=obs.distance_to_closure <= merge_distance,
            )
        return Action()


class Zipper(LateMerge):
    """Merges late, and each open-lane driver lets exactly one car in."""
    name = "zipper"

    def decide(self, obs):
        if obs.lane == CLOSING_LANE:
            return super().decide(obs)
        near = 0 < obs.distance_to_closure <= self.signal_distance
        return Action(give_way=near and obs.yields_given < 1)


SCRIPTED = {d.name: d for d in (EarlyMerge, LateMerge, Zipper)}


class Temperament(Driver):
    """One dial, opportunism, from 0 (rule-follower) to 1 (opportunist).

    Rule-follower: leaves the closing lane at the first sign, or earlier at the back of
    the queue as soon as it sees the open lane ahead queueing; waits in that queue however
    slow it is, and lets one car in.
    Opportunist: drives the closing lane to its end, moves into it from the open lane
    to get past the queue, pushes into gaps that make the car behind brake hard,
    and lets nobody in.
    Between the two, the merge point, how slow the queue ahead must be before joining it,
    the eagerness to jump the queue and the pushiness slide with the dial, and the chance
    of being a driver who lets someone in is 1 - opportunism.
    """
    sign_distance = 700.0
    late_signal = 200.0
    jump_margin = 2.0     # m/s faster the other lane must be, for a full opportunist
    jump_room = 100.0     # only jump if this much road is left before my own merge point
    queue_speed = 6.0     # m/s: a rule-follower joins an open lane moving slower than this
    max_pushiness = 3.0   # m/s^2 beyond the safe limit, for a full opportunist

    def __init__(self, opportunism: float, courteous: bool = True, name: str | None = None):
        if not 0.0 <= opportunism <= 1.0:
            raise ValueError("opportunism must be between 0 and 1")
        self.opportunism = opportunism
        self.courteous = courteous
        self.pushiness = self.max_pushiness * opportunism
        self.name = name or f"opportunism {opportunism:.2f}"

    @classmethod
    def drawn(cls, opportunism, rng, name=None):
        """A driver whose courtesy is drawn at random, less likely the more opportunist."""
        return cls(opportunism, rng.random() >= opportunism, name)

    def merge_distance(self, speed):
        """How far before the closure I leave the closing lane."""
        o = self.opportunism
        late = max(30.0, 6.0 * speed)   # enough road to finish the manoeuvre
        return (1 - o) * self.sign_distance + o * late

    def joins_below(self):
        """Speed (m/s) under which I see the open lane as a queue to join the back of."""
        return (1 - self.opportunism) ** 2 * self.queue_speed

    def decide(self, obs):
        o, d = self.opportunism, obs.distance_to_closure
        merge_at = self.merge_distance(obs.speed)
        if obs.lane == CLOSING_LANE:
            # The back of a queue in the open lane: join it now rather than drive past it.
            queue_ahead = obs.other_lane_speed_ahead < self.joins_below()
            go = d <= merge_at or queue_ahead
            return Action(signal=go or d <= o * self.late_signal, change_lane=go)
        # In the open lane: jump into the closing lane if it is moving faster.
        # A queue I would join from the other lane is not one I jump out of.
        if (o > 0 and not obs.changing and d > merge_at + self.jump_room
                and obs.lane_speed_ahead >= self.joins_below()
                and obs.other_lane_speed_ahead - obs.lane_speed_ahead >= self.jump_margin / o):
            return Action(change_lane=True)
        return Action(give_way=self.courteous and obs.yields_given < 1)


@dataclass(frozen=True)
class Mix:
    """Shares of rule-followers, middle drivers and opportunists on the road."""
    rule_followers: float = 1 / 3
    middle: float = 1 / 3
    opportunists: float = 1 / 3
    middle_opportunism: float = 0.5

    TYPES = ("rule-follower", "middle", "opportunist")

    def __post_init__(self):
        shares = (self.rule_followers, self.middle, self.opportunists)
        if min(shares) < 0 or abs(sum(shares) - 1) > 1e-6:
            raise ValueError(f"shares must be non-negative and add up to 1, got {shares}")

    def __call__(self, rng) -> Temperament:
        """Use as make_driver: each arriving car draws its type."""
        r = rng.random()
        if r < self.rule_followers:
            return Temperament.drawn(0.0, rng, "rule-follower")
        if r < self.rule_followers + self.middle:
            return Temperament.drawn(self.middle_opportunism, rng, "middle")
        return Temperament.drawn(1.0, rng, "opportunist")

    def label(self):
        return f"{self.rule_followers:.0%}/{self.middle:.0%}/{self.opportunists:.0%}"
