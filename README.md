# Zipper merge

A two-lane road where one lane closes. The aim is to train cars as individual
drivers and see when they merge early and when they zipper merge.

So far: the traffic model, three scripted drivers, metrics that tell them apart, and
one learning driver that can be trained among scripted ones.

    Scripts\python.exe main.py              # watch it
    Scripts\python.exe compare.py           # compare the drivers across traffic levels
    Scripts\python.exe train.py --seed 0    # train a driver (slow; add --resume after an interruption)
    Scripts\python.exe evaluate.py models/driver_seed0.npz        # test it
    Scripts\python.exe main.py --model models/driver_seed0.npz    # watch it, in green
    Scripts\python.exe vibe.py dial         # everyone equally opportunist, from 0 to 1
    Scripts\python.exe vibe.py mix          # every mix of rule-followers, middle, opportunists
    Scripts\python.exe main.py --mix 0.3 0.4 0.3   # watch a mix, coloured by temperament
    Scripts\python.exe -m unittest          # tests

| File | Contents |
|---|---|
| `config.py` | All settings, in metres and seconds |
| `drivers.py` | What a driver sees, what it can do, and the scripted drivers |
| `car.py` | Car state and the car-following rule |
| `simulation.py` | The road: arrivals, lane changes, giving way, movement |
| `learning.py` | What the learner sees, chooses and is rewarded for |
| `train.py`, `evaluate.py` | Training, and comparison with fixed merging rules |
| `vibe.py` | Temperament sweeps: one dial for everyone, or a mix of types |
| `metrics.py` | Merge position, alternation, lane use, delay, queue, crashes |

## Reading the results

- **late**: share of merges that began in the last 150 m.
- **altern.**: how often cars passing the closure switch lanes, car by car.
  1 is a perfect zipper; a random order gives about 0.5.
- **zipper** label: at least 80% late and at least 75% alternation.
- **delay s** covers only cars that finished. When traffic exceeds capacity, many
  have not, so compare **cars/h** instead.

## Temperament: rule-followers and opportunists

`Temperament` in `drivers.py` is one dial, **opportunism**, from 0 to 1:

| | Rule-follower (0) | Opportunist (1) |
|---|---|---|
| In the closing lane | merges at the first sign, 700 m out | drives to the end, merges in the last ~30-130 m |
| In the open lane | waits in the queue however slow it is | jumps into the closing lane to pass the queue |
| Lets a car in | yes, one | no |

Between the two, the merge point slides linearly. Jumping the queue needs the closing lane
to be faster by 2 m/s divided by opportunism, so at 0.5 it must be 4 m/s faster. The chance
of being a driver who lets someone in is 1 - opportunism.

`Mix(rule_followers, middle, opportunists)` sets the share of each type on the road.
Middle drivers are at opportunism 0.5 (`--middle` changes it). `vibe.py mix` adds each
type's own delay, so you can see who gains and who pays. **jumps/h** counts moves from
the open lane into the closing lane.

`SCRIPTED` is unchanged, so the learner still trains among the original three drivers.

## The learning driver

- It starts in the closing lane. Twice a second it picks: stay, signal or change lane;
  full, 75% or 50% speed; give way or not.
- Its reward is minus its own delay, with penalties for crashing, hard braking,
  tailgating and each lane change. Nothing rewards merging early or late. `Costs` holds the weights.
- Half the training traffic is heavy (1800-2400 cars/h), where the choice matters most.
- Half the training trips hand over control part-way down the closing lane, so that it
  experiences late merging at all.
- `evaluate.py` copies the traffic at the moment a car enters and repeats the same trip
  with each driver, so differences come from the driver and not from luck.
- `models/*.npz` is the trained network; the `.zip` beside it is the full
  Stable-Baselines3 model.

## Simplifications

- A lane change takes a fixed 2.5 s, even at very low speed.
- Crashed cars are logged and removed at once.
- Cars that find no room at the entrance wait off-road; the wait counts as delay.
