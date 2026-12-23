# Zipper merge

A traffic simulation of a two-lane road where one lane closes, built to ask one
question: **left to themselves, when do drivers merge early, and when do they zipper?**

Every car is an individual driver that sees only what a real driver could see (the gaps
and speeds around it, the distance to the closure, a signal just ahead) and decides for
itself. The project has three kinds of driver:

- **Scripted drivers** with fixed habits: merge early, merge late without letting anyone
  in, or zipper.
- **Temperaments**: a single dial from *rule-follower* to *opportunist*, and mixes of
  the two, to see who gains and who pays when a road holds both.
- **A learning driver**, trained with reinforcement learning to minimise its own delay
  and nothing else, to see where it chooses to merge.

There is a desktop window for all of it, and command-line scripts for each piece.

![The simulator window: settings and live charts on top, the road below](docs/gui.png)

*2,000 cars/h, 60% rule-followers (blue) and 40% opportunists (red). Rule-followers
queue in the open lane; opportunists drive down the emptier closing lane and signal
(yellow outline) to push in near the closure.*

## Contents

- [Getting started](#getting-started)
- [The window](#the-window)
- [Command-line scripts](#command-line-scripts)
- [How the model works](#how-the-model-works)
- [Reading the results](#reading-the-results)
- [First results](#first-results)
- [Project layout](#project-layout)
- [Status and simplifications](#status-and-simplifications)

## Getting started

Needs Python 3.11.

```sh
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python gui.py                     # the window
python -m unittest                # tests
```

`torch` and `stable_baselines3` are only needed for training and evaluating the learning
driver. Trained models (`models/`) are not in the repository; train one with `train.py`.

## The window

```sh
python gui.py
```

Settings sit in three tabs on top; the road always runs below. Drag the divider to resize.

- **Simulation**: drivers (a scripted rule, everyone at one opportunism, or a mix),
  traffic and road settings, a trained driver to drop in (green), speed and colouring.
  Changes restart the road. Live charts of the queue and of cars getting through.
- **Experiments**: the temperament sweeps from `vibe.py`, run in background processes.
  A dial sweep is a line per traffic level; a mix sweep is a triangle, one corner per
  temperament. Hover for values; click a point to put that setting on the road. Results
  go to `vibe_*.csv`, which the tab loads when it opens.
- **Training**: starts, stops and resumes `train.py`. After every batch of driving
  (about 6,000 decisions) it shows:
  - score and delay per trip;
  - *where it starts to merge*: each column is a stretch of training, darker where more
    trips began their merge, so you can watch the merge point move as it learns;
  - *chance it moves over now*: what the current snapshot would do at each distance to
    the closure and traffic speed, with the closure on the right as on the road;
  - and, with "Show its latest snapshot on the road", the snapshot driving below.

  Stopping keeps the checkpoint; Start resumes it. *Snapshot checkpoint* makes a
  watchable driver from a checkpoint saved before snapshots existed.

## Command-line scripts

| Command | What it does |
|---|---|
| `python main.py` | Watch the road. `1`/`2`/`3` choose the drivers, up/down change traffic, left/right change speed, space pauses, `R` restarts, Esc quits |
| `python main.py --model models/driver_seed0.npz` | Watch with one car at a time driven by a trained driver, in green |
| `python main.py --mix 0.3 0.4 0.3` | Watch a mix of rule-followers, middle drivers and opportunists, coloured by temperament |
| `python compare.py` | Compare the scripted drivers across traffic levels (`--flows`, `--seeds`, `--minutes`) |
| `python vibe.py dial` | Everyone equally opportunist, swept from 0 to 1 (`--levels`) |
| `python vibe.py mix` | Every mix of the three temperaments, in steps of 25% (`--step`, `--only`, `--middle`) |
| `python train.py --seed 0` | Train a learning driver (slow: 1M decisions by default; add `--resume` after an interruption) |
| `python evaluate.py models/driver_seed0.npz` | Test a trained driver against fixed merging rules on identical trips |

Every script takes `--help`. Sweeps run in parallel (`--workers`) and write a CSV.

## How the model works

### The road

- Cars enter at 0 m. One lane closes at 1,000 m; the road ends at 1,200 m.
- Arrivals are random, split evenly between the lanes; `flow` sets cars per hour for
  both lanes together.
- Cars follow the car ahead with the Intelligent Driver Model (desired speed about
  80 km/h, varied a little per driver).
- A lane change takes 2.5 s and may not force the car behind to brake harder than
  3 m/s². A car can signal, and a driver just behind in the other lane may slow to open
  a gap for it.

All settings are in `config.py`, in metres and seconds.

### Scripted drivers

| Driver | In the closing lane | In the open lane |
|---|---|---|
| `early` | Moves over as soon as the sign is visible, 700 m out | Lets one car in |
| `late_no_yield` | Drives to the end, moves over in the last 30-130 m depending on speed | Lets nobody in |
| `zipper` | Drives to the end, like `late_no_yield` | Lets exactly one car in, within 200 m of the closure |

### Temperament: rule-followers and opportunists

`Temperament` in `drivers.py` is one dial, **opportunism**, from 0 to 1:

| | Rule-follower (0) | Opportunist (1) |
|---|---|---|
| In the closing lane | merges at the first sign, 700 m out, or earlier at the back of the queue as soon as it sees one | drives to the end, merges in the last ~30-130 m |
| In the open lane | waits in the queue however slow it is | jumps into the closing lane to pass the queue |
| Pushing into a gap | only if the car behind need brake no harder than the safe limit (3 m/s²) | accepts making it brake up to 3 m/s² harder |
| Lets a car in | yes, one | no |

Between the two, the merge point slides linearly. A driver joins the back of the queue
when the open lane ahead is slower than 6 m/s × (1 - opportunism)², so middle drivers
(0.5) only join a queue that is nearly stopped, and opportunists never do. Jumping the
queue needs the closing lane to be faster by 2 m/s divided by opportunism, and is
skipped if the queue is one the driver would join anyway. Pushiness is
3 m/s² × opportunism. The chance of being a driver who lets someone in is 1 - opportunism.

With mostly rule-followers this gives the familiar picture: a long queue in the open
lane, a nearly empty closing lane beside it, and opportunists driving past the queue and
pushing in near the front.

`Mix(rule_followers, middle, opportunists)` sets the share of each type on the road.
Middle drivers are at opportunism 0.5 (`--middle` changes it). `vibe.py mix` reports
each type's own delay, so you can see who gains and who pays.

### The learning driver

- It starts in the closing lane, among scripted drivers. Twice a second it picks: stay,
  signal or change lane; full, 75% or 50% speed; give way or not.
- Its reward is minus its own delay, with penalties for crashing, hard braking,
  tailgating and each lane change. **Nothing rewards merging early or late.** `Costs`
  in `learning.py` holds the weights.
- Half the training traffic is heavy (1,800-2,400 cars/h), where the choice matters most.
- Half the training trips hand over control part-way down the closing lane, so that it
  experiences late merging at all.
- It is trained with PPO (Stable-Baselines3). `models/driver_seedN.npz` is the network
  alone, which is all the simulation needs; the `.zip` beside it is the full model.
- While it trains, `train.py` writes `models/driver_seedN_live.npz` (the driver now) and
  `models/driver_seedN_progress.jsonl` (one line per batch), which the Training tab reads.
- `evaluate.py` copies the traffic at the moment a car enters and repeats the same trip
  with each driver, so differences come from the driver and not from luck.

## Reading the results

- **late**: share of merges that began in the last 150 m.
- **altern.**: how often cars passing the closure switch lanes, car by car.
  1 is a perfect zipper; a random order gives about 0.5.
- **zipper** label: at least 80% late and at least 75% alternation.
- **cars/h**: throughput past the closure.
- **delay s** covers only cars that finished. When traffic exceeds capacity, many have
  not, so compare **cars/h** instead.
- **jumps/h**: moves from the open lane into the closing lane.
- **places lost** (per type): how many places a kind of driver loses, on average, between
  arriving and passing the closure, compared with first come, first served. Positive
  means later arrivals got through first; negative means the driver gained places.

## First results

From the temperament sweeps in `vibe_dial.csv` and `vibe_mix.csv` (3 seeds of 20
simulated minutes each, so throughput varies by about ±40 cars/h between runs), rerun on
2026-12-23 after rule-followers learned to join the back of the queue and opportunists to
push in. At 2,000 cars/h, which is above what the merge can carry:

| Rule-followers / opportunists | Cars/h | Rule-follower delay | Opportunist delay | Places lost: rule / opport. |
|---|---|---|---|---|
| 100% / 0% | 1,747 | 87 s | - | 0 / - |
| 75% / 25% | 1,616 | 144 s | 100 s | +6 / -17 |
| 50% / 50% | 1,424 | 199 s | 170 s | +7 / -6 |
| 0% / 100% | 1,448 | - | 139 s | - / 0 |

- **An orderly road of rule-followers is the best road**: most cars through, least delay.
- **A quarter of opportunists costs everyone**: about 130 cars/h fewer get through, and
  rule-followers wait almost a minute longer, while each opportunist passes about 17 cars.
  Each driver gains by pushing in, and the road as a whole loses: a social dilemma.
- The more opportunists there are, the less each gains, because they queue behind
  each other in the closing lane.

(An earlier version of the model, where rule-followers waited until the sign and nobody
pushed in, found the opposite: a little opportunism helped. That came from rule-followers
crawling along the closing lane beside a queue they could not get into.)

The learning driver's results are not in yet; see below.

## Project layout

| File | Contents |
|---|---|
| `config.py` | All settings, in metres and seconds |
| `car.py` | Car state and the car-following rule |
| `drivers.py` | What a driver sees, what it can do, the scripted drivers, temperaments and mixes |
| `simulation.py` | The road: arrivals, lane changes, giving way, movement |
| `metrics.py` | Merge position, alternation, lane use, delay, queue, crashes |
| `learning.py` | The learner's environment: what it sees, chooses and is rewarded for |
| `train.py`, `evaluate.py` | Training, and comparison with fixed merging rules |
| `compare.py` | Scripted drivers across traffic levels |
| `vibe.py` | Temperament sweeps: one dial for everyone, or a mix of types |
| `main.py` | The pygame viewer |
| `gui.py` | Starts the window: `gui_app.py` (Simulation tab and layout), `gui_experiments.py`, `gui_training.py`, `gui_road.py` (the road view), `gui_common.py` |
| `test_simulation.py`, `test_learning.py` | Tests |

## Status and simplifications

**Status.** The traffic model, scripted drivers, temperaments, sweeps and window work.
Seed 0 of the learning driver is fully trained (`models/driver_seed0.npz`); it usually
starts its merge 600-700 m before the closure. Seeds 1 and 2 are at about 44% of 1M
decisions; resume them with `python train.py --seed N --resume` or from the Training tab.
The learner trains among the scripted drivers, so the temperament changes do not affect it.

**Simplifications.**

- A lane change takes a fixed 2.5 s, even at very low speed.
- Crashed cars are logged and removed at once.
- Cars that find no room at the entrance wait off-road; the wait counts as delay.
- One closure, one road length, and no trucks, on-ramps or human reaction times.
