"""The Experiments tab: the sweeps of vibe.py, run in the background and charted."""
import csv
import math
import os
import queue
import threading
import tkinter as tk
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import mean, stdev
from tkinter import messagebox, ttk

import vibe
from gui_common import BLUES, DIVERGING, ROOT, SERIES, TEXT, Chart, number

METRICS = [
    ("throughput", "Cars through per hour", "{:.0f}"),
    ("delay", "Average delay (s)", "{:.0f}"),
    ("queue_length", "Average queue (m)", "{:.0f}"),
    ("merge_distance", "Median merge, m before closure", "{:.0f}"),
    ("late_share", "Share of merges that are late", "{:.0%}"),
    ("alternation", "Alternation at the closure", "{:.0%}"),
    ("jumps", "Queue jumps per hour", "{:.0f}"),
    ("hard_brakes", "Hard brakes per run", "{:.0f}"),
    ("delay rule-follower", "Delay of rule-followers (s)", "{:.0f}"),
    ("delay middle", "Delay of middle drivers (s)", "{:.0f}"),
    ("delay opportunist", "Delay of opportunists (s)", "{:.0f}"),
    ("places rule-follower", "Places rule-followers lose to later arrivals", "{:+.1f}"),
    ("places middle", "Places middle drivers lose", "{:+.1f}"),
    ("places opportunist", "Places opportunists lose (negative: gain)", "{:+.1f}"),
]
METRIC_BY_LABEL = {label: (key, fmt) for key, label, fmt in METRICS}
SQRT3 = math.sqrt(3)


def parse_setting(kind, row):
    """The numbers behind a row's label, for rows from vibe.py or from this tab."""
    if kind == "dial":
        return float(row["setting"])
    r, m, o = (float(p.rstrip("%")) / 100 for p in row["setting"].split("/"))
    return r, m, o, float(row.get("middle_opportunism") or 0.5)


def floats(text):
    return [float(x) for x in text.replace(",", " ").split()]


def triangle(r, m, o):
    """Where a mix sits in the triangle: rule-followers bottom left, opportunists bottom
    right, middle drivers at the top."""
    return o + m / 2, m * SQRT3 / 2


class ExperimentsTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=6)
        self.app = app
        self.events = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self.results = {"dial": [], "mix": []}
        self.points = []    # (x, y, text, settings to load) on the chart

        box = ttk.LabelFrame(self, text="Sweep", padding=6)
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.kind = tk.StringVar(value="mix")
        ttk.Radiobutton(box, text="Dial: everyone equally opportunist", value="dial",
                        variable=self.kind, command=self.redraw).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(box, text="Mix: shares of the three temperaments", value="mix",
                        variable=self.kind, command=self.redraw).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.inputs = {}
        rows = [("levels", "Dial levels", "0 0.25 0.5 0.75 1", 18),
                ("step", "Mix share step", "0.25", 6),
                ("middle", "Middle drivers at", "0.5", 6),
                ("flows", "Cars per hour", "1200 1600 2000", 18),
                ("seeds", "Runs per setting", "3", 6),
                ("minutes", "Minutes per run", "20", 6),
                ("warmup", "Ignore first (min)", "5", 6),
                ("workers", "Processes", str(max(1, (os.cpu_count() or 2) // 2)), 6)]
        for i, (key, label, default, width) in enumerate(rows, start=2):
            ttk.Label(box, text=label).grid(row=i, column=0, sticky="w")
            var = tk.StringVar(value=default)
            ttk.Entry(box, textvariable=var, width=width).grid(row=i, column=1, sticky="w", pady=1)
            self.inputs[key] = var
        buttons = ttk.Frame(box)
        buttons.grid(row=20, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.run_button = ttk.Button(buttons, text="Run sweep", command=self.start)
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(buttons, text="Cancel", command=self.cancel,
                                        state="disabled")
        self.cancel_button.pack(side="left", padx=4)
        ttk.Button(buttons, text="Load saved", command=self.load_saved).pack(side="left")
        self.progress = ttk.Progressbar(box, length=250)
        self.progress.grid(row=21, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.status = ttk.Label(box, foreground="#666666", wraplength=260)
        self.status.grid(row=22, column=0, columnspan=2, sticky="w")

        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        bar = ttk.Frame(right)
        bar.pack(fill="x")
        ttk.Label(bar, text="Show").pack(side="left")
        self.metric = ttk.Combobox(bar, values=[m[1] for m in METRICS], state="readonly",
                                   width=32)
        self.metric.set(METRICS[1][1])
        self.metric.pack(side="left", padx=4)
        self.flow_label = ttk.Label(bar, text="at")
        self.flow_label.pack(side="left", padx=(8, 0))
        self.flow = ttk.Combobox(bar, state="readonly", width=12)
        self.flow.pack(side="left", padx=4)
        for combo in (self.metric, self.flow):
            combo.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Label(bar, text="Hover for values, click a point to watch it on the road below.",
                  foreground="#666666").pack(side="left", padx=12)
        self.chart = Chart(right)
        self.chart.frame.pack(fill="both", expand=True)
        self.chart.canvas.mpl_connect("motion_notify_event", self._hover)
        self.chart.canvas.mpl_connect("button_press_event", self._click)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.load_saved(quiet=True)
        self.after(200, self._poll)

    # ---------- running ----------
    def running(self):
        return self.worker is not None and self.worker.is_alive()

    def start(self):
        if self.running():
            return
        kind, v = self.kind.get(), self.inputs
        try:
            flows = floats(v["flows"].get())
            seeds, workers = int(number(v["seeds"], 3)), int(number(v["workers"], 1))
            duration, warmup = number(v["minutes"], 20) * 60, number(v["warmup"], 5) * 60
            if kind == "dial":
                settings = floats(v["levels"].get())
                if not all(0 <= s <= 1 for s in settings):
                    raise ValueError("dial levels must be between 0 and 1")
            else:
                step = number(v["step"], 0.25)
                if not 0 < step <= 1 or abs(round(1 / step) * step - 1) > 1e-6:
                    raise ValueError("the share step must divide 1, such as 0.5, 0.25 or 0.1")
                settings = list(vibe.mixes(step, number(v["middle"], 0.5)))
            if not flows or not settings or seeds < 1 or duration <= warmup:
                raise ValueError("need at least one flow, setting and run, "
                                 "and runs longer than the warm-up")
        except ValueError as e:
            messagebox.showerror("Sweep", str(e))
            return
        jobs = [(kind, s, f, seed, duration, warmup)
                for f in flows for s in settings for seed in range(seeds)]
        self.stop_flag.clear()
        self.progress.config(maximum=len(jobs), value=0)
        self.status.config(text=f"Running {len(jobs)} simulations on {workers} processes...")
        self.run_button.config(state="disabled")
        self.cancel_button.config(state="normal")
        self.worker = threading.Thread(target=self._work, args=(kind, jobs, workers),
                                       daemon=True)
        self.worker.start()

    def _work(self, kind, jobs, workers):
        """In a background thread: never touches Tk, only posts events."""
        rows = []
        try:
            with ProcessPoolExecutor(max(1, workers)) as pool:
                futures = {pool.submit(vibe.run_one, job): job for job in jobs}
                for done, future in enumerate(as_completed(futures), start=1):
                    if self.stop_flag.is_set():
                        pool.shutdown(cancel_futures=True)
                        self.events.put(("cancelled", done - 1, len(jobs)))
                        return
                    row = future.result()
                    setting = futures[future][1]
                    if kind == "mix":
                        row["middle_opportunism"] = setting[3]
                    rows.append(row)
                    self.events.put(("progress", done, len(jobs)))
        except Exception as e:      # shown to the user rather than lost in a thread
            self.events.put(("error", repr(e)))
            return
        self.events.put(("done", kind, rows))

    def cancel(self):
        self.stop_flag.set()

    def _poll(self):
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            name = event[0]
            if name == "progress":
                self.progress.config(value=event[1])
                self.status.config(text=f"{event[1]} of {event[2]} simulations done")
            elif name == "done":
                kind, rows = event[1], event[2]
                rows.sort(key=lambda r: (r["flow"], r["setting"], r["seed"]))
                path = os.path.join(ROOT, f"vibe_{kind}.csv")
                with open(path, "w", newline="") as f:
                    writer = csv.DictWriter(f, rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
                self._set_results(kind, rows)
                self.status.config(text=f"Done. Every run is saved in vibe_{kind}.csv")
            elif name == "cancelled":
                self.status.config(text=f"Cancelled after {event[1]} of {event[2]}.")
            elif name == "error":
                self.status.config(text="Failed: " + event[1])
            if name != "progress":
                self.run_button.config(state="normal")
                self.cancel_button.config(state="disabled")
        self.after(200, self._poll)

    # ---------- results ----------
    def load_saved(self, quiet=False):
        found = []
        for kind in ("dial", "mix"):
            path = os.path.join(ROOT, f"vibe_{kind}.csv")
            if not os.path.exists(path):
                continue
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                for key, value in row.items():
                    if key not in ("setting", "behaviour"):
                        try:
                            row[key] = float(value)
                        except (TypeError, ValueError):
                            pass
            self._set_results(kind, rows, redraw=False)
            found.append(f"vibe_{kind}.csv")
        if found:
            self.status.config(text="Loaded " + " and ".join(found))
        elif not quiet:
            self.status.config(text="No saved results yet: run a sweep.")
        self.redraw()

    def _set_results(self, kind, rows, redraw=True):
        self.results[kind] = rows
        self.kind.set(kind)
        if redraw:
            self.redraw()

    def groups(self, rows):
        """Mean and spread of every metric, per (flow, setting)."""
        out = {}
        for row in rows:
            out.setdefault((row["flow"], row["setting"]), []).append(row)
        return out

    def redraw(self):
        kind = self.kind.get()
        rows = self.results[kind]
        flows = sorted({r["flow"] for r in rows})
        names = [f"{f:.0f} cars/h" for f in flows]
        self.flow.config(values=names)
        if self.flow.get() not in names and names:
            self.flow.set(names[-1])
        self.flow.config(state="readonly" if kind == "mix" else "disabled")

        figure = self.chart.figure
        figure.clear()      # also removes the colour bar of the last mix chart
        ax = figure.add_subplot()
        self.chart.axes = [ax]
        self.points = []
        key, fmt = METRIC_BY_LABEL[self.metric.get()]
        if not rows:
            ax.text(0.5, 0.5, "No results yet. Choose a sweep on the left and run it.",
                    ha="center", va="center", transform=ax.transAxes, color="#666666")
            ax.set_axis_off()
        elif kind == "dial":
            self._draw_dial(ax, rows, flows, key, fmt)
        else:
            flow = flows[names.index(self.flow.get())]
            self._draw_mix(ax, [r for r in rows if r["flow"] == flow], flow, key, fmt)
        self.chart.draw()

    def _draw_dial(self, ax, rows, flows, key, fmt):
        ax.set_axis_on()
        groups = self.groups(rows)
        for flow, colour in zip(flows, SERIES * 3):
            levels = sorted({parse_setting("dial", r) for r in rows if r["flow"] == flow})
            xs, ys, spread = [], [], []
            for level in levels:
                group = [r for (f, _), g in groups.items() if f == flow for r in g
                         if parse_setting("dial", r) == level]
                values = [r[key] for r in group if not math.isnan(r.get(key, math.nan))]
                if not values:
                    continue
                xs.append(level)
                ys.append(mean(values))
                spread.append(stdev(values) if len(values) > 1 else 0.0)
                self.points.append((level, ys[-1], f"opportunism {level:.2f}, {flow:.0f} cars/h: "
                                    f"{fmt.format(ys[-1])} (spread {fmt.format(spread[-1])}, "
                                    f"{len(values)} runs)",
                                    {"flow": flow, "opportunism": level}))
            ax.fill_between(xs, [y - s for y, s in zip(ys, spread)],
                            [y + s for y, s in zip(ys, spread)], color=colour, alpha=0.12,
                            linewidth=0)
            ax.plot(xs, ys, "o-", color=colour, label=f"{flow:.0f} cars/h", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5)
            if xs:
                ax.annotate(f"{flow:.0f} cars/h", (xs[-1], ys[-1]), xytext=(8, 0),
                            textcoords="offset points", va="center", color=TEXT)
        ax.set_xlabel("opportunism of every driver: 0 rule-follower, 1 opportunist")
        ax.set_title(self.metric.get() + ". Shaded: spread between runs")
        ax.set_xlim(-0.05, 1.15)
        ax.legend(loc="upper left")
        if "%" in fmt:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")

    def _draw_mix(self, ax, rows, flow, key, fmt):
        groups = self.groups(rows)
        xs, ys, values = [], [], []
        for (_, label), group in groups.items():
            r, m, o, middle = parse_setting("mix", group[0])
            vals = [g[key] for g in group if not math.isnan(g.get(key, math.nan))]
            if not vals:
                continue
            x, y = triangle(r, m, o)
            xs.append(x)
            ys.append(y)
            values.append(mean(vals))
            self.points.append((x, y, f"{r:.0%} rule-followers, {m:.0%} middle, "
                                f"{o:.0%} opportunists: {fmt.format(values[-1])} "
                                f"({len(vals)} runs)",
                                {"flow": flow, "shares": (r, m, o), "middle": middle}))
        ax.set_axis_off()
        ax.plot([0, 1, 0.5, 0], [0, 0, SQRT3 / 2, 0], color="#bdbdbd", linewidth=1)
        if not values:
            ax.text(0.5, 0.3, "This measure is not in these results", ha="center")
            return
        size = 1800 / max(1, math.sqrt(len(values)))
        signed = key.startswith("places")
        if signed:      # around zero: blue gained places, red lost them
            reach = max(abs(v) for v in values) or 1.0
            lo, hi, cmap = -reach, reach, DIVERGING
        else:
            lo, hi, cmap = min(values), max(values), BLUES
        dots = ax.scatter(xs, ys, c=values, cmap=cmap, vmin=lo, vmax=hi, s=size, marker="o",
                          edgecolors="white", linewidths=2, zorder=3)
        if len(values) <= 28:
            for x, y, v in zip(xs, ys, values):
                if signed:
                    dark = abs(v) / reach > 0.6
                else:
                    dark = hi > lo and (v - lo) / (hi - lo) > 0.55
                ax.text(x, y, fmt.format(v), ha="center", va="center", zorder=4,
                        color="white" if dark else TEXT, fontsize=8)
        ax.text(-0.04, -0.06, "all rule-followers", ha="left", va="top", color=TEXT)
        ax.text(1.04, -0.06, "all opportunists", ha="right", va="top", color=TEXT)
        ax.text(0.5, SQRT3 / 2 + 0.06, "all middle", ha="center", va="bottom", color=TEXT)
        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.14, SQRT3 / 2 + 0.14)
        ax.set_aspect("equal")
        how = ("Red: lost places, blue: gained" if signed else "Darker is more")
        ax.set_title(f"{self.metric.get()} at {flow:.0f} cars/h, by mix of drivers. {how}",
                     loc="center")
        bar = self.chart.figure.colorbar(dots, ax=ax, shrink=0.7, pad=0.01)
        if "%" in fmt:
            bar.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")

    # ---------- hover and click ----------
    def _nearest(self, event):
        if event.inaxes is None or not self.points:
            return None
        to_screen = event.inaxes.transData.transform
        best, best_d = None, 20.0     # pixels
        for point in self.points:
            sx, sy = to_screen((point[0], point[1]))
            d = math.hypot(sx - event.x, sy - event.y)
            if d < best_d:
                best, best_d = point, d
        return best

    def _hover(self, event):
        point = self._nearest(event)
        self.chart.readout.config(text=point[2] if point else " ")

    def _click(self, event):
        point = self._nearest(event)
        if point:
            self.app.sim_tab.load(**point[3])
            self.chart.readout.config(text="On the road below: " + point[2])
