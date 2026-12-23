"""A car, and the car-following rule that keeps it from hitting the one ahead."""
import math
from dataclasses import dataclass, field

from config import Config
from drivers import Action, Driver


@dataclass(eq=False)
class Car:
    id: int
    driver: Driver
    origin_lane: int
    arrival_time: float   # when it wanted to enter; may be earlier than when it did
    desired_speed: float
    headway: float
    lane: int
    x: float = 0.0        # front bumper
    speed: float = 0.0
    accel: float = 0.0
    target_lane: int | None = None   # set while a lane change is under way
    progress: float = 0.0            # 0..1 through the lane change
    action: Action = field(default_factory=Action)
    yield_target: "Car | None" = None
    yields_given: int = 0

    @property
    def changing(self) -> bool:
        return self.target_lane is not None

    def occupies(self, lane: int) -> bool:
        """A car changing lanes blocks both of them until it has finished."""
        return lane == self.lane or lane == self.target_lane


def idm_accel(car: Car, gap: float, leader_speed: float, cfg: Config) -> float:
    """Intelligent Driver Model. Pass gap=inf for an empty road."""
    v = car.speed
    target = car.desired_speed
    if car.action.target_speed is not None:
        target = min(target, max(car.action.target_speed, 0.1))
    free = 1.0 - (v / target) ** 4
    if math.isinf(gap):
        interaction = 0.0
    else:
        closing = v * (v - leader_speed) / (2 * math.sqrt(cfg.max_accel * cfg.comfort_decel))
        wanted = cfg.min_gap + max(0.0, v * car.headway + closing)
        interaction = (wanted / max(gap, 0.1)) ** 2
    return max(cfg.max_accel * (free - interaction), -cfg.max_decel)
