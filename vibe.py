"""How the temperament of drivers shapes the traffic.

    python vibe.py dial                 # everyone the same, opportunism from 0 to 1
    python vibe.py mix                  # every mix of rule-followers, middle, opportunists
    python vibe.py mix --only 0.2 0.5 0.3   # one mix

Opportunism 0 is a rule-follower: merges at the first sign, waits in the open-lane queue,
lets a car in. 1 is an opportunist: uses the closing lane to its end, jumps into it to
pass the queue, lets nobody in. Middle drivers sit at --middle (default 0.5).
"""
import argparse
import csv
import itertools
import math
import os
from multiprocessing import Pool
from statistics import mean

from config import Config
from drivers import Mix, Temperament
from simulation import Simulation

COLUMNS = [("throughput", "cars/h", ".0f"), ("delay", "delay s", ".0f"),
           ("queue_length", "queue m", ".0f"), ("merge_distance", "merge at m", ".0f"),
           ("late_share", "late", ".0%"), ("alternation", "altern.", ".0%"),
           ("jumps", "jumps/h", ".0f"), ("hard_brakes", "brakes", ".0f"),
           ("crashes", "crashes", ".1f")]
# Delay of each kind of driver, in seconds.
TYPE_COLUMNS = [(f"delay {t}", h, ".0f")
                for t, h in zip(Mix.TYPES, ("rule s", "middle s", "opport. s"))]
# Places lost between arriving and passing the closure; negative means gained.
TYPE_COLUMNS += [(f"places {t}", h, "+.0f")
                 for t, h in zip(Mix.TYPES, ("rule lost", "mid. lost", "opp. lost"))]


def run_one(job):
    kind, setting, flow, seed, duration, warmup = job
    if kind == "dial":
        make_driver = lambda rng: Temperament.drawn(setting, rng)
        label = f"{setting:.2f}"
    else:
        make_driver = Mix(*setting)
        label = make_driver.label()
    sim = Simulation(Config(flow=flow), make_driver, seed, warmup)
    result = sim.run(duration)
    by_type = sim.metrics.delay_by_type()
    places = sim.metrics.places_lost_by_type()
    return {"setting": label, "flow": flow, "seed": seed, **result,
            **{f"delay {t}": by_type.get(t, math.nan) for t in Mix.TYPES},
            **{f"places {t}": places.get(t, math.nan) for t in Mix.TYPES}}


def mixes(step, middle):
    """Every split of the road into the three types, in steps of `step`."""
    n = round(1 / step)
    for r, m in itertools.product(range(n + 1), repeat=2):
        if r + m <= n:
            yield (r / n, m / n, (n - r - m) / n, middle)


def cell(group, key, fmt):
    values = [r[key] for r in group if not math.isnan(r[key])]
    return format(mean(values), fmt) if values else "-"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["dial", "mix"])
    p.add_argument("--levels", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1],
                   help="opportunism levels for 'dial'")
    p.add_argument("--step", type=float, default=0.25, help="share step for 'mix'")
    p.add_argument("--only", type=float, nargs=3, metavar=("RULE", "MIDDLE", "OPPORT"),
                   help="run just this mix")
    p.add_argument("--middle", type=float, default=0.5, help="opportunism of middle drivers")
    p.add_argument("--flows", type=float, nargs="+", default=[1200, 1600, 2000])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--warmup", type=float, default=5, help="minutes to ignore at the start")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--csv", default=None, help="default: vibe_<what>.csv")
    a = p.parse_args()

    if a.what == "dial":
        settings = a.levels
    elif a.only:
        settings = [(*a.only, a.middle)]
    else:
        settings = list(mixes(a.step, a.middle))
    jobs = [(a.what, s, f, seed, a.minutes * 60, a.warmup * 60)
            for f in a.flows for s in settings for seed in range(a.seeds)]
    with Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)

    out = a.csv or f"vibe_{a.what}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    columns = COLUMNS + (TYPE_COLUMNS if a.what == "mix" else [])
    first = "opportunism" if a.what == "dial" else "rule/mid/opp"
    print(f"{'flow':>5} {first:<14}" + "".join(f"{h:>11}" for _, h, _ in columns) + "  labels")
    for flow in a.flows:
        for label in dict.fromkeys(r["setting"] for r in rows):
            group = [r for r in rows if r["flow"] == flow and r["setting"] == label]
            cells = "".join(f"{cell(group, k, fmt):>11}" for k, _, fmt in columns)
            labels = [r["behaviour"] for r in group]
            counts = ", ".join(f"{b} {labels.count(b)}/{len(labels)}" for b in sorted(set(labels)))
            print(f"{flow:>5.0f} {label:<14}{cells}  {counts}")
        print()
    print(f"Every run is saved in {out}")


if __name__ == "__main__":
    main()
