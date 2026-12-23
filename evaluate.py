"""Compare learned drivers with fixed merging rules in identical traffic.

When a car enters the closing lane, the whole simulation is copied, and each driver
makes the same trip from that same moment. Differences are then down to the driver.
"""
import argparse
import copy
import csv
import math
import os
import sys
from multiprocessing import Pool
from statistics import mean, stdev

from config import CLOSING_LANE, Config
from drivers import SCRIPTED, FixedMerge, LateMerge
from learning import Costs, LearnedDriver, advance, next_entrant
from simulation import Simulation

SURROUNDINGS = [*SCRIPTED, "mixed"]
MAX_TRIP = 900.0
_drivers = []


def setup(models):
    sys.setrecursionlimit(20_000)   # copying follows chains of cars giving way
    _drivers[:] = [FixedMerge(1000), FixedMerge(700), FixedMerge(400), LateMerge()]
    for path in models:
        driver = LearnedDriver(path)
        driver.name = os.path.splitext(os.path.basename(path))[0]
        _drivers.append(driver)


def make_traffic(kind, flow, seed):
    scripted = [d() for d in SCRIPTED.values()]
    if kind == "mixed":
        return Simulation(Config(flow=flow), lambda rng: rng.choice(scripted), seed)
    return Simulation(Config(flow=flow), lambda rng: scripted[SURROUNDINGS.index(kind)], seed)


def drive(sim, car, driver):
    """One trip. The merge that counts is the last one into the open lane."""
    car.driver = driver
    start, delay, cost = sim.time, 0.0, 0.0
    merged_at, changes = math.nan, 0
    while sim.time - start < MAX_TRIP:
        was_changing = car.changing
        d, c, finished, crashed = advance(sim, car, Costs())
        delay, cost = delay + d, cost + c
        if car.changing and not was_changing:
            changes += 1
            if car.lane == CLOSING_LANE:
                merged_at = sim.cfg.closure_x - car.x
        if finished or crashed:
            break
    return {"delay": delay, "cost": cost, "merged_at": merged_at, "lane_changes": changes,
            "outcome": "finished" if finished else "crashed" if crashed else "stuck"}


def run_one(job):
    kind, flow, seed, trips = job
    sim = make_traffic(kind, flow, seed)
    sim.run(240)
    rows = []
    for trip in range(trips):
        car = next_entrant(sim)
        if car is None:
            break
        for driver in _drivers:
            world, ego = copy.deepcopy((sim, car))
            rows.append({"traffic": kind, "flow": flow, "seed": seed, "trip": trip,
                         "driver": driver.name, **drive(world, ego, driver)})
        sim.run(60)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", help="trained drivers, such as models/driver_seed0.npz")
    p.add_argument("--flows", type=float, nargs="+", default=[800, 1400, 2000, 2400])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--trips", type=int, default=4, help="trips per traffic simulation")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--csv", default="evaluation.csv")
    a = p.parse_args()
    # Training draws its seeds at random from 2**31, so these are new traffic.
    jobs = [(k, f, 10_000 + s, a.trips) for k in SURROUNDINGS for f in a.flows
            for s in range(a.seeds)]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"    # keeps each worker's memory small
    with Pool(a.workers, setup, (a.models,)) as pool:
        rows = [r for part in pool.map(run_one, jobs, chunksize=1) for r in part]
    with open(a.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    names = list(dict.fromkeys(r["driver"] for r in rows))
    cases = [(k, f) for k in SURROUNDINGS for f in a.flows]

    def table(title, value, fmt):
        print(f"\n{title}\n{'traffic':<14}{'flow':>5}" + "".join(f"{n:>15}" for n in names))
        for k, f in cases:
            print(f"{k:<14}{f:>5.0f}", end="")
            for n in names:
                v = [r[value] for r in rows if (r["traffic"], r["flow"], r["driver"]) == (k, f, n)
                     and not math.isnan(r[value])]
                print(f"{format(mean(v), fmt) if v else '-':>15}", end="")
            print()

    table("Average delay (s)", "delay", ".1f")
    table("Average merge position (m before closure)", "merged_at", ".0f")

    print("\nOverall")
    reference = {(r["traffic"], r["flow"], r["seed"], r["trip"]): r["cost"]
                 for r in rows if r["driver"] == LateMerge.name}
    for n in names:
        mine = [r for r in rows if r["driver"] == n]
        # Trips in one simulation are related, so the error uses one value per simulation.
        groups = {}
        for r in mine:
            key = (r["traffic"], r["flow"], r["seed"])
            groups.setdefault(key, []).append(r["cost"] - reference[(*key, r["trip"])])
        diffs = [mean(g) for g in groups.values()]
        error = 1.96 * stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else math.nan
        print(f"{n:<15} delay {mean(r['delay'] for r in mine):6.1f} s   "
              f"cost {mean(r['cost'] for r in mine):6.1f}   "
              f"vs {LateMerge.name} {mean(diffs):+6.1f} +/- {error:.1f}   "
              f"lane changes {mean(r['lane_changes'] for r in mine):.1f}   "
              f"crashed {sum(r['outcome'] == 'crashed' for r in mine)}   "
              f"stuck {sum(r['outcome'] == 'stuck' for r in mine)}   of {len(mine)}")


if __name__ == "__main__":
    main()
