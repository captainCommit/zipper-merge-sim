"""All settings, in metres and seconds."""
from dataclasses import dataclass

OPEN_LANE = 0
CLOSING_LANE = 1


@dataclass(frozen=True)
class Config:
    # Road. Cars enter at x = 0; the closing lane ends at closure_x.
    closure_x: float = 1000.0
    road_end: float = 1200.0

    # Traffic
    flow: float = 1600.0              # cars per hour arriving, both lanes together
    closing_lane_share: float = 0.5   # fraction of arrivals in the closing lane
    min_arrival_headway: float = 1.0  # seconds between arrivals in one lane

    # Time
    dt: float = 0.1
    decision_interval: float = 0.5

    # Car-following (Intelligent Driver Model)
    car_length: float = 4.5
    desired_speed: float = 22.0       # about 80 km/h
    headway: float = 1.2
    driver_spread: float = 0.08       # relative std-dev of desired speed and headway
    min_gap: float = 2.0
    max_accel: float = 1.5
    comfort_decel: float = 2.0
    max_decel: float = 8.0

    # Lane changes and cooperation
    lane_change_time: float = 2.5
    safe_decel: float = 3.0           # a merge may not force harder braking than this
    merge_min_gap: float = 1.5
    coop_decel: float = 2.0           # hardest braking used to open a gap
    coop_range: float = 50.0          # how far ahead a driver notices a signal
    sight_distance: float = 200.0     # how far ahead a driver can judge lane speeds
    barrier_decel: float = 3.0        # braking rate used to stop at the closure

    # Measurement
    late_zone: float = 150.0          # a merge starting closer than this is "late"
    contested_headway: float = 4.0    # alternation only counts cars this close in time
    hard_brake: float = 3.5           # braking harder than this is counted
    queue_speed: float = 5.0          # slower than this counts as queueing
