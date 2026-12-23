"""Watch the simulation.

1/2/3 choose the drivers, up/down change traffic, left/right change speed,
space pauses, R restarts, Esc quits.

With --model, one car at a time is driven by a trained driver, shown in green.
With --mix RULE MIDDLE OPPORT, the road holds that mix of temperaments (see vibe.py),
and cars are coloured by temperament instead of by the lane they arrived in.
"""
import argparse
import math

import pygame

from config import CLOSING_LANE, Config
from drivers import SCRIPTED, Mix
from simulation import Simulation

WIDTH, HEIGHT = 1400, 520
LANE_PX = 34
BG, ROAD, LINE = (24, 26, 30), (72, 76, 84), (210, 210, 210)
TEXT, MUTED, BARRIER = (236, 236, 236), (160, 166, 176), (214, 72, 62)
FROM_OPEN, FROM_CLOSING, SIGNAL = (86, 156, 235), (240, 168, 60), (255, 240, 120)
LEARNED = (96, 214, 130)
TEMPERAMENT = {"rule-follower": (86, 156, 235), "middle": (170, 170, 180),
               "opportunist": (226, 84, 120)}


class Viewer:
    def __init__(self, model=None, mix=None):
        self.mix = mix
        self.learned = None
        if model:
            from learning import LearnedDriver
            self.learned = LearnedDriver(model)
        pygame.init()
        self.win = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Zipper merge")
        self.font = pygame.font.SysFont("segoeui", 18)
        self.names = list(SCRIPTED)
        self.name, self.flow, self.rate, self.paused = "zipper", 1600, 2, False
        self.restart()

    def restart(self):
        driver = SCRIPTED[self.name]()
        make_driver = self.mix or (lambda rng: driver)
        self.sim = Simulation(Config(flow=self.flow), make_driver)
        self.star = None    # the car the trained driver is in

    def step(self):
        self.sim.step()
        newest = self.sim.last_entered[CLOSING_LANE]
        if self.learned and self.star not in self.sim.cars and newest in self.sim.cars:
            if newest.x < 30:
                self.star = newest
                newest.driver = self.learned

    def key(self, key):
        if pygame.K_1 <= key < pygame.K_1 + len(self.names):
            self.name = self.names[key - pygame.K_1]
            self.mix = None
            self.restart()
        elif key in (pygame.K_UP, pygame.K_DOWN):
            self.flow = min(3000, max(200, self.flow + (200 if key == pygame.K_UP else -200)))
            self.restart()
        elif key == pygame.K_RIGHT:
            self.rate = min(16, self.rate * 2)
        elif key == pygame.K_LEFT:
            self.rate = max(1, self.rate // 2)
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.restart()

    def text(self, s, x, y, color=TEXT):
        self.win.blit(self.font.render(s, True, color), (x, y))

    def strip(self, top, x0, x1, title):
        """Draw the road between x0 and x1 metres. The closing lane is at the bottom."""
        cfg, scale = self.sim.cfg, WIDTH / (x1 - x0)

        def px(x):
            return round((x - x0) * scale)

        self.text(title, 12, top - 28, MUTED)
        pygame.draw.rect(self.win, ROAD, (0, top, WIDTH, 2 * LANE_PX))
        pygame.draw.line(self.win, LINE, (0, top + LANE_PX), (px(cfg.closure_x), top + LANE_PX))
        pygame.draw.rect(self.win, BARRIER, (px(cfg.closure_x), top + LANE_PX, WIDTH, LANE_PX))
        for car in self.sim.cars:
            if not x0 <= car.x <= x1 + cfg.car_length:
                continue
            lane = car.lane
            if car.changing:
                lane += (car.target_lane - car.lane) * car.progress
            length = max(4, round(cfg.car_length * scale))
            box = pygame.Rect(px(car.x) - length, round(top + lane * LANE_PX + 9),
                              length, LANE_PX - 18)
            if self.mix:
                color = TEMPERAMENT.get(car.driver.name, LEARNED)
            else:
                color = FROM_CLOSING if car.origin_lane == CLOSING_LANE else FROM_OPEN
            if car is self.star:
                color = LEARNED
            pygame.draw.rect(self.win, color, box)
            if car.action.signal and not car.changing:
                pygame.draw.rect(self.win, SIGNAL, box.inflate(4, 4), 2)

    def draw(self):
        sim = self.sim
        s = sim.metrics.summary(sim.time)

        def show(key, fmt):
            return "-" if math.isnan(s[key]) else format(s[key], fmt)

        self.win.fill(BG)
        drivers = f"mix {self.mix.label()} rule/middle/opport." if self.mix else self.name
        self.text(f"Drivers: {drivers}     Traffic: {self.flow} cars/h     "
                  f"Time: {sim.time:.0f} s     Speed: {self.rate}x"
                  + ("     PAUSED" if self.paused else ""), 12, 12)
        self.strip(90, 0, sim.cfg.road_end, "Whole road")
        self.strip(220, sim.cfg.closure_x - 220, sim.cfg.closure_x + 40,
                   "Last 220 m before the closure")
        self.text(f"Pattern: {s['behaviour']}", 12, 320)
        self.text(f"Merged late: {show('late_share', '.0%')}     "
                  f"Alternation: {show('alternation', '.0%')}     "
                  f"Median merge: {show('merge_distance', '.0f')} m before closure", 12, 350)
        self.text(f"Throughput: {show('throughput', '.0f')} cars/h     "
                  f"Delay: {show('delay', '.0f')} s     "
                  f"Queue: {show('queue_length', '.0f')} m     "
                  f"Waiting to enter: {sum(map(len, sim.waiting))}     "
                  f"Crashes: {s['crashes']}", 12, 380)
        if self.mix:
            for i, (name, color) in enumerate(TEMPERAMENT.items()):
                pygame.draw.rect(self.win, color, (12 + 150 * i, 428, 18, 12))
                self.text(name, 38 + 150 * i, 421, MUTED)
        else:
            pygame.draw.rect(self.win, FROM_OPEN, (12, 428, 18, 12))
            self.text("arrived in open lane", 38, 421, MUTED)
            pygame.draw.rect(self.win, FROM_CLOSING, (230, 428, 18, 12))
            self.text("arrived in closing lane", 256, 421, MUTED)
        pygame.draw.rect(self.win, SIGNAL, (460, 428, 18, 12), 2)
        self.text("signalling", 486, 421, MUTED)
        if self.learned:
            pygame.draw.rect(self.win, LEARNED, (590, 428, 18, 12))
            self.text("trained driver", 616, 421, MUTED)
        keys = "   ".join(f"{i + 1} {n}" for i, n in enumerate(self.names))
        self.text(f"{keys}   |   up/down traffic   left/right speed   space pause   R restart",
                  12, 475, MUTED)
        pygame.display.flip()

    def run(self):
        clock, owed = pygame.time.Clock(), 0.0
        while True:
            elapsed = min(clock.tick(60) / 1000, 0.1)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    self.key(e.key)
            if not self.paused:
                owed += elapsed * self.rate
                while owed >= self.sim.cfg.dt:
                    self.step()
                    owed -= self.sim.cfg.dt
            self.draw()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="a trained driver, such as models/driver_seed0.npz")
    parser.add_argument("--mix", type=float, nargs=3, metavar=("RULE", "MIDDLE", "OPPORT"),
                        help="shares of rule-followers, middle drivers and opportunists")
    args = parser.parse_args()
    Viewer(args.model, Mix(*args.mix) if args.mix else None).run()
