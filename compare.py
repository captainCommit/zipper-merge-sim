"""Run every scripted driver at several traffic levels and compare them."""
import argparse
import csv
import math
import os
from multiprocessing import Pool
from statistics import mean

from config import Config
from drivers import SCRIPTED
from simulation import Simulation

COLUMNS = [("merge_distance", "merge at m", ".0f"), ("late_share", "late", ".0%"),
           ("alternation", "altern.", ".0%"), ("closing_lane_use", "lane use", ".0%"),
           ("throughput", "cars/h", ".0f"), ("delay", "delay s", ".0f"),
           ("delay_gap", "gap s", "+.0f"), ("queue_length", "queue m", ".0f"),
           ("hard_brakes", "brakes", ".0f"), ("crashes", "crashes", ".1f")]


def run_one(job):
    name, flow, seed, duration, warmup = job
    driver = SCRIPTED[name]()
    result = Simulation(Config(flow=flow), lambda rng: driver, seed, warmup).run(duration)
    return {"driver": name, "flow": flow, "seed": seed, **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flows", type=float, nargs="+", default=[800, 1200, 1600, 2000])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--warmup", type=float, default=5, help="minutes to ignore at the start")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--csv", default="comparison.csv")
    a = p.parse_args()
    jobs = [(n, f, s, a.minutes * 60, a.warmup * 60)
            for f in a.flows for n in SCRIPTED for s in range(a.seeds)]
    with Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)

    with open(a.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'flow':>5} {'driver':<14}" + "".join(f"{h:>11}" for _, h, _ in COLUMNS) + "  labels")
    for flow in a.flows:
        for name in SCRIPTED:
            group = [r for r in rows if r["flow"] == flow and r["driver"] == name]
            cells = ""
            for key, _, fmt in COLUMNS:
                values = [r[key] for r in group if not math.isnan(r[key])]
                cells += f"{format(mean(values), fmt) if values else '-':>11}"
            labels = [r["behaviour"] for r in group]
            counts = ", ".join(f"{b} {labels.count(b)}/{len(labels)}" for b in sorted(set(labels)))
            print(f"{flow:>5.0f} {name:<14}{cells}  {counts}")
        print()
    print(f"Every run is saved in {a.csv}")


if __name__ == "__main__":
    main()
