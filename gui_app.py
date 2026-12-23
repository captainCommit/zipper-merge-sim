"""The window: settings in tabs on top, the road below. Start it with gui.py."""
import glob
import math
import os
import random
import time
import tkinter as tk
from dataclasses import fields
from tkinter import messagebox, ttk

from config import CLOSING_LANE, Config
from drivers import SCRIPTED, Mix, Temperament
from gui_common import MODELS, ROOT, SERIES, Chart, Slider, number
from gui_road import BG, COLOUR_MODES, RoadView, is_learner
from simulation import Simulation

SPEEDS = ("0.5", "1", "2", "4", "8", "16", "32")
# Settings of the road shown as number boxes: (field, label, low, high, step).
ROAD_FIELDS = [
    ("closing_lane_share", "Arrive in closing lane", 0.0, 1.0, 0.05),
    ("closure_x", "Closure at (m)", 300, 3000, 50),
    ("desired_speed", "Desired speed (m/s)", 8, 40, 1),
    ("headway", "Time gap kept (s)", 0.6, 3.0, 0.1),
    ("driver_spread", "Driver variety", 0.0, 0.2, 0.01),
    ("lane_change_time", "Lane change takes (s)", 1.0, 6.0, 0.5),
    ("coop_range", "Notice signals within (m)", 0, 200, 10),
    ("sight_distance", "See lane speeds to (m)", 50, 600, 25),
]
DEFAULTS = {f.name: f.default for f in fields(Config)}
FRAME_BUDGET = 0.025      # seconds of simulation work per frame, at most


class SimulationTab(ttk.Frame):
    """Who is on the road, how much traffic, the road itself, and playback."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=6)
        self.app = app
        changed = app.schedule_restart

        # ---- drivers ----
        box = ttk.LabelFrame(self, text="Drivers", padding=6)
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.mode = tk.StringVar(value="mix")
        ttk.Radiobutton(box, text="Scripted rule for everyone", value="scripted",
                        variable=self.mode, command=self._mode_changed).pack(anchor="w")
        self.scripted = ttk.Combobox(box, values=list(SCRIPTED), state="readonly", width=16)
        self.scripted.set("zipper")
        self.scripted.bind("<<ComboboxSelected>>", lambda e: changed())
        self.scripted.pack(anchor="w", padx=(22, 0), pady=(0, 6))
        ttk.Radiobutton(box, text="Everyone equally opportunist", value="dial",
                        variable=self.mode, command=self._mode_changed).pack(anchor="w")
        self.dial = Slider(box, "  Opportunism", 0, 1, 0.05, 0.5, on_change=changed)
        self.dial.pack(anchor="w", pady=(0, 6))
        ttk.Radiobutton(box, text="A mix of temperaments", value="mix",
                        variable=self.mode, command=self._mode_changed).pack(anchor="w")
        self.shares = [Slider(box, "  " + name, 0, 1, 0.05, (0.3, 0.4, 0.3)[i],
                              "{:.2f}", on_change=self._shares_changed)
                       for i, name in enumerate(("Rule-followers", "Middle", "Opportunists"))]
        for s in self.shares:
            s.pack(anchor="w")
        self.middle = Slider(box, "  Middle is at", 0, 1, 0.05, 0.5, on_change=changed)
        self.middle.pack(anchor="w")
        self.share_label = ttk.Label(box, foreground="#666666")
        self.share_label.pack(anchor="w", pady=(4, 0))
        self._shares_changed(restart=False)

        # ---- traffic and road ----
        box = ttk.LabelFrame(self, text="Traffic and road", padding=6)
        box.grid(row=0, column=1, sticky="nsew", padx=(0, 6))
        self.flow = Slider(box, "Cars per hour", 200, 3000, 100, 1600, "{:.0f}",
                           on_change=changed, length=130)
        self.flow.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self.road = {}
        for i, (name, label, lo, hi, step) in enumerate(ROAD_FIELDS, start=1):
            ttk.Label(box, text=label).grid(row=i, column=0, sticky="w")
            var = tk.StringVar(value=str(DEFAULTS[name]))
            ttk.Spinbox(box, from_=lo, to=hi, increment=step, textvariable=var,
                        width=7).grid(row=i, column=1, sticky="w", pady=1)
            var.trace_add("write", lambda *_: changed())
            self.road[name] = (var, lo, hi)
        ttk.Button(box, text="Reset to defaults", command=self._reset_road).grid(
            row=len(ROAD_FIELDS) + 1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        # ---- trained driver and playback ----
        box = ttk.LabelFrame(self, text="Trained driver", padding=6)
        box.grid(row=0, column=2, sticky="nsew", padx=(0, 6))
        self.model = ttk.Combobox(box, state="readonly", width=30)
        self.model.bind("<<ComboboxSelected>>", lambda e: app.learner_changed())
        self.model.pack(anchor="w")
        ttk.Button(box, text="Refresh list", command=self.refresh_models).pack(anchor="w", pady=2)
        self.learner_mode = tk.StringVar(value="one")
        ttk.Radiobutton(box, text="Drives one car at a time", value="one",
                        variable=self.learner_mode).pack(anchor="w")
        ttk.Radiobutton(box, text="Drives every car arriving in the closing lane",
                        value="all", variable=self.learner_mode).pack(anchor="w")
        self.learner_info = ttk.Label(box, foreground="#666666", wraplength=240)
        self.learner_info.pack(anchor="w", pady=(4, 0))
        self.refresh_models()

        play = ttk.LabelFrame(box, text="Playback", padding=6)
        play.pack(fill="x", pady=(10, 0))
        row = ttk.Frame(play)
        row.pack(anchor="w")
        self.pause_button = ttk.Button(row, text="Pause", width=8, command=app.toggle_pause)
        self.pause_button.pack(side="left")
        ttk.Button(row, text="Restart", width=8, command=app.restart).pack(side="left", padx=4)
        row = ttk.Frame(play)
        row.pack(anchor="w", pady=(6, 0))
        ttk.Label(row, text="Speed").pack(side="left")
        self.speed = ttk.Combobox(row, values=SPEEDS, width=4, state="readonly")
        self.speed.set("4")
        self.speed.pack(side="left", padx=(4, 12))
        ttk.Label(row, text="Colour cars by").pack(side="left")
        self.colour = ttk.Combobox(row, values=COLOUR_MODES, width=13, state="readonly")
        self.colour.set("temperament")
        self.colour.pack(side="left", padx=4)

        # ---- live chart ----
        self.chart = Chart(self, columns=2)
        self.chart.frame.grid(row=0, column=3, sticky="nsew")
        self.columnconfigure(3, weight=1)
        self.rowconfigure(0, weight=1)

    # ---------- reading the settings ----------
    def config(self):
        values = {}
        for name, (var, lo, hi) in self.road.items():
            values[name] = min(max(number(var, DEFAULTS[name]), lo), hi)
        values["road_end"] = values["closure_x"] + 200
        # Each lane may take at most one car per min_arrival_headway, minus a margin.
        values["flow"] = self.flow.get()
        share = values["closing_lane_share"]
        cap = 0.95 * 3600 / DEFAULTS["min_arrival_headway"] / max(share, 1 - share)
        values["flow"] = min(values["flow"], cap)
        return Config(**values)

    def mix_shares(self):
        raw = [s.get() for s in self.shares]
        total = sum(raw)
        return [r / total for r in raw] if total > 0 else [1 / 3] * 3

    def make_driver(self):
        """(function giving each arriving car its driver, a short description)."""
        mode = self.mode.get()
        if mode == "scripted":
            driver = SCRIPTED[self.scripted.get()]()
            return (lambda rng: driver), f"everyone {driver.name}"
        if mode == "dial":
            o = self.dial.get()
            return (lambda rng: Temperament.drawn(o, rng)), f"everyone at opportunism {o:.2f}"
        mix = Mix(*self.mix_shares(), self.middle.get())
        return mix, f"mix {mix.label()} rule/middle/opportunist"

    def learner_path(self):
        choice = self.model.get()
        return None if choice in ("", "(none)") else os.path.join(MODELS, choice)

    # ---------- changing them ----------
    def _mode_changed(self):
        scripted = self.mode.get() == "scripted"
        if scripted and self.colour.get() == "temperament":
            self.colour.set("arrival lane")
        elif not scripted and self.colour.get() == "arrival lane":
            self.colour.set("temperament")
        self.app.schedule_restart()

    def _shares_changed(self, restart=True):
        r, m, o = self.mix_shares()
        self.share_label.config(text=f"On the road: {r:.0%} rule-followers, "
                                     f"{m:.0%} middle, {o:.0%} opportunists")
        if restart:
            self.app.schedule_restart()

    def _reset_road(self):
        for name, (var, _, _) in self.road.items():
            var.set(str(DEFAULTS[name]))
        self.flow.set(DEFAULTS["flow"])
        self.app.schedule_restart()

    def refresh_models(self):
        found = sorted(os.path.relpath(p, MODELS).replace("\\", "/")
                       for p in glob.glob(os.path.join(MODELS, "**", "*.npz"), recursive=True)
                       if not p.endswith("_tmp.npz"))
        current = self.model.get()
        self.model.config(values=["(none)"] + found)
        self.model.set(current if current in found else "(none)")

    def use_model(self, relative):
        self.refresh_models()
        self.model.set(relative)
        self.app.learner_changed()

    def load(self, flow=None, opportunism=None, shares=None, middle=None):
        """Put a setting from the Experiments tab on the road."""
        if flow is not None:
            self.flow.set(flow)
        if opportunism is not None:
            self.mode.set("dial")
            self.dial.set(opportunism)
        if shares is not None:
            self.mode.set("mix")
            for slider, value in zip(self.shares, shares):
                slider.set(value)
            self._shares_changed(restart=False)
        if middle is not None:
            self.middle.set(middle)
        self._mode_changed()
        self.app.restart()


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Zipper merge")
        self.root.geometry("1500x960")
        self.root.minsize(1200, 760)
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")

        panes = ttk.PanedWindow(self.root, orient="vertical")
        panes.pack(fill="both", expand=True)
        self.tabs = ttk.Notebook(panes)
        self.road_canvas = tk.Canvas(panes, bg=BG, highlightthickness=0, height=320)
        panes.add(self.tabs, weight=3)
        panes.add(self.road_canvas, weight=2)
        self.view = RoadView(self.road_canvas)

        self._pending = None
        self.learner = self.learner_file = self.learner_mtime = None
        self.sim_tab = SimulationTab(self.tabs, self)
        self.tabs.add(self.sim_tab, text="  Simulation  ")
        # Imported here: both are optional extras on top of the road.
        from gui_experiments import ExperimentsTab
        from gui_training import TrainingTab
        self.experiments = ExperimentsTab(self.tabs, self)
        self.training = TrainingTab(self.tabs, self)
        self.tabs.add(self.experiments, text="  Experiments  ")
        self.tabs.add(self.training, text="  Training  ")

        self.paused = False
        self.restart()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<space>", lambda e: self.toggle_pause()
                       if not isinstance(e.widget, (tk.Entry, ttk.Entry)) else None)
        self.last_frame = time.perf_counter()
        self.last_chart = 0.0
        self.root.after(30, self.tick)
        self.root.after(2000, self.poll_learner)

    # ---------- the simulation ----------
    def schedule_restart(self):
        if self._pending:
            self.root.after_cancel(self._pending)
        self._pending = self.root.after(350, self.restart)

    def restart(self):
        self._pending = None
        make_driver, self.drivers_label = self.sim_tab.make_driver()
        self.sim = Simulation(self.sim_tab.config(), make_driver, seed=random.randrange(10 ** 6))
        self.star = None
        self.owed = 0.0
        self.history = []       # (time, queue in m, cars that have finished)
        self.achieved = 0.0

    def toggle_pause(self):
        self.paused = not self.paused
        self.sim_tab.pause_button.config(text="Play" if self.paused else "Pause")

    def learner_changed(self):
        path = self.sim_tab.learner_path()
        self.learner = self.learner_file = self.learner_mtime = None
        if path and os.path.exists(path):
            from learning import LearnedDriver
            try:
                self.learner = LearnedDriver(path)
            except (OSError, ValueError, KeyError) as e:
                messagebox.showerror("Trained driver", f"Could not read {path}:\n{e}")
                return
            self.learner_file, self.learner_mtime = path, os.path.getmtime(path)
        self._describe_learner()

    def _describe_learner(self):
        if not self.learner:
            text = "Pick a .npz file from models/ to put a trained driver (green) on the road."
        else:
            age = time.time() - self.learner_mtime
            when = f"{age:.0f} s ago" if age < 120 else time.strftime(
                "%d %b %H:%M", time.localtime(self.learner_mtime))
            live = " Reloads by itself while training writes it." if \
                self.learner_file.endswith("_live.npz") else ""
            text = f"Saved {when}.{live}"
        self.sim_tab.learner_info.config(text=text)

    def poll_learner(self):
        """A live snapshot changes during training: pick up each new version."""
        path = self.learner_file
        if path and os.path.exists(path) and os.path.getmtime(path) != self.learner_mtime:
            self.learner_changed()
        self._describe_learner()
        self.root.after(2000, self.poll_learner)

    def step(self):
        sim = self.sim
        sim.step()
        learner = self.learner
        if not learner:
            return
        newest = sim.last_entered[CLOSING_LANE]
        if newest is None or newest.x >= 30 or newest.driver is learner:
            return
        if self.sim_tab.learner_mode.get() == "all":
            newest.driver = learner
        elif self.star is None or self.star not in sim.cars:
            if not is_learner(newest):
                newest.driver = learner
                self.star = newest

    def tick(self):
        now = time.perf_counter()
        elapsed, self.last_frame = min(now - self.last_frame, 0.1), now
        rate = float(self.sim_tab.speed.get())
        if not self.paused:
            self.owed += elapsed * rate
            dt, start, steps = self.sim.cfg.dt, now, 0
            while self.owed >= dt and time.perf_counter() - start < FRAME_BUDGET:
                self.step()
                self.owed -= dt
                steps += 1
                self._record()
            if self.owed >= dt:     # could not keep up: run slower instead of lagging
                self.owed = 0.0
            if elapsed > 0:
                self.achieved = 0.8 * self.achieved + 0.2 * steps * dt / elapsed
        self.draw()
        if now - self.last_chart > 1.0 and self.tabs.index("current") == 0:
            self.last_chart = now
            self.draw_chart()
        self.root.after(30, self.tick)

    def _record(self):
        sim = self.sim
        if sim.steps % 50:      # every 5 s of simulated time
            return
        cfg = sim.cfg
        queued = [c.x for c in sim.cars if c.speed < cfg.queue_speed and c.x < cfg.closure_x]
        finished = sum(len(d) for d in sim.metrics.delays.values())
        self.history.append((sim.time, cfg.closure_x - min(queued) if queued else 0.0, finished))

    # ---------- drawing ----------
    def draw(self):
        sim = self.sim
        s = sim.metrics.summary(sim.time)

        def show(key, fmt):
            return "-" if math.isnan(s[key]) else format(s[key], fmt)

        speed = self.sim_tab.speed.get()
        running = "PAUSED" if self.paused else (
            f"speed {speed}x" + (f" (managing {self.achieved:.1f}x)"
                                 if self.achieved < 0.8 * float(speed) else ""))
        header = (f"Drivers: {self.drivers_label}     Traffic: {sim.cfg.flow:.0f} cars/h     "
                  f"Time: {sim.time:.0f} s     {running}")
        stats = [
            f"Pattern: {s['behaviour']}     Merged late: {show('late_share', '.0%')}     "
            f"Alternation: {show('alternation', '.0%')}     "
            f"Median merge: {show('merge_distance', '.0f')} m before the closure     "
            f"Queue jumps: {show('jumps', '.0f')}/h",
            f"Throughput: {show('throughput', '.0f')} cars/h     "
            f"Delay: {show('delay', '.0f')} s     Queue: {show('queue_length', '.0f')} m     "
            f"Waiting to enter: {sum(map(len, sim.waiting))}     "
            f"Hard brakes: {s['hard_brakes']}     Crashes: {s['crashes']}",
        ]
        by_type = sim.metrics.delay_by_type()
        if len(by_type) > 1 or self.learner:
            places = sim.metrics.places_lost_by_type()
            stats.append("By driver, delay and places lost to later arrivals:   " + "     ".join(
                f"{name} {d:.0f} s, {places.get(name, math.nan):+.1f}"
                for name, d in sorted(by_type.items())))
        self.view.draw(sim, header, stats, self.sim_tab.colour.get(), self.learner is not None)

    def draw_chart(self):
        chart = self.sim_tab.chart
        queue_ax, flow_ax = chart.axes
        queue_ax.clear()
        flow_ax.clear()
        h = self.history
        times = [t / 60 for t, _, _ in h]
        queue_ax.plot(times, [q for _, q, _ in h], color=SERIES[0])
        queue_ax.set_title("Queue length now (m)")
        # Cars that got through in the last two minutes, as a rate per hour.
        window = 24
        rates = [(h[i][2] - h[i - window][2]) * 30 for i in range(window, len(h))]
        flow_ax.plot(times[window:], rates, color=SERIES[0])
        flow_ax.axhline(self.sim.cfg.flow, color="#9c9c9c", linewidth=1, linestyle="--")
        flow_ax.set_title("Cars through per hour")
        for ax in chart.axes:
            ax.set_xlabel("minutes")
            ax.set_ylim(bottom=0)
        if h:
            t, q, _ = h[-1]
            last = f", {rates[-1]:.0f} cars/h through" if rates else ""
            chart.readout.config(text=f"At {t / 60:.1f} min: queue {q:.0f} m{last}. "
                                        "Throughput is over the last 2 min; dashed: cars arriving")
        chart.draw()

    def close(self):
        if self.training.running() and not messagebox.askyesno(
                "Quit", "Training is still running. Stop it and quit?\n"
                        "It can be resumed later from its checkpoint."):
            return
        self.training.stop()
        self.experiments.cancel()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    os.chdir(ROOT)
    App().run()
