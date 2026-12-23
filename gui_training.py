"""The Training tab: run train.py in the background and watch the driver learn.

train.py writes, after every batch of driving, a snapshot of the driver
(models/driver_seedN_live.npz) and one line of statistics (..._progress.jsonl).
This tab reads both: learning curves, where the driver merges as training goes on,
and a map of what the current snapshot would do. The road below can drive it too.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from gui_common import BLUES, MODELS, ROOT, SERIES, TEXT_2, Chart, number

DISTANCES = np.linspace(1000, 0, 81)     # metres to the closure, as the road runs
SPEEDS = np.linspace(0, 22, 23)          # m/s of traffic in both lanes
SMOOTH = 10                              # batches in the rolling average


def rolling(values, n=SMOOTH):
    out = []
    for i in range(len(values)):
        window = [v for v in values[max(0, i - n + 1):i + 1] if v is not None]
        out.append(sum(window) / len(window) if window else np.nan)
    return out


class TrainingTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=6)
        self.app = app
        self.proc = None
        self.lines = queue.Queue()
        self.progress_mtime = self.live_mtime = None
        self.batches = []

        box = ttk.LabelFrame(self, text="Training run", padding=6)
        box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.seed = tk.StringVar(value="0")
        self.steps = tk.StringVar(value="1000000")
        self.envs = tk.StringVar(value="4")
        for i, (label, var, lo, hi, inc) in enumerate([
                ("Seed (which driver)", self.seed, 0, 99, 1),
                ("Total decisions", self.steps, 10000, 10 ** 8, 100000),
                ("Simulations side by side", self.envs, 1, 32, 1)]):
            ttk.Label(box, text=label).grid(row=i, column=0, sticky="w")
            ttk.Spinbox(box, from_=lo, to=hi, increment=inc, textvariable=var,
                        width=10).grid(row=i, column=1, sticky="w", pady=1)
        self.seed.trace_add("write", lambda *_: self.seed_changed())
        self.resume = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Resume from checkpoint if there is one",
                        variable=self.resume).grid(row=3, column=0, columnspan=2, sticky="w")
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Show its latest snapshot on the road",
                        variable=self.follow).grid(row=4, column=0, columnspan=2, sticky="w")
        buttons = ttk.Frame(box)
        buttons.grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.start_button = ttk.Button(buttons, text="Start", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=4)
        self.snap_button = ttk.Button(buttons, text="Snapshot checkpoint",
                                      command=self.snapshot)
        self.snap_button.pack(side="left")
        self.status = ttk.Label(box, foreground="#666666", wraplength=300, justify="left")
        self.status.grid(row=6, column=0, columnspan=2, sticky="w", pady=(6, 4))
        self.log = tk.Text(box, height=9, width=46, font=("Consolas", 8), wrap="none",
                           foreground="#444444", relief="flat", background="#f4f4f4")
        self.log.grid(row=7, column=0, columnspan=2, sticky="nsew")
        box.rowconfigure(7, weight=1)

        self.chart = Chart(self, columns=4)
        self.chart.frame.grid(row=0, column=1, sticky="nsew")
        self.chart.canvas.mpl_connect("motion_notify_event", self._hover)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.map = None
        self.seed_changed()
        self.after(500, self._poll)

    # ---------- files of the chosen seed ----------
    def base(self):
        return os.path.join(MODELS, f"driver_seed{int(number(self.seed, 0))}")

    def files(self):
        b = self.base()
        return {"checkpoint": b + "_checkpoint.zip", "live": b + "_live.npz",
                "progress": b + "_progress.jsonl", "final": b + ".npz"}

    def seed_changed(self):
        self.progress_mtime = self.live_mtime = None
        self.batches, self.map = [], None
        self.refresh(force=True)

    # ---------- the training process ----------
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def _launch(self, args, label):
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "train.py", *args], cwd=ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, creationflags=flags)
        self.proc_label = label
        proc = self.proc
        threading.Thread(target=lambda: [self.lines.put(line) for line in proc.stdout],
                         daemon=True).start()
        self.start_button.config(state="disabled")
        self.snap_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.log.delete("1.0", "end")

    def start(self):
        if self.running():
            return
        f = self.files()
        seed, steps, envs = int(number(self.seed, 0)), int(number(self.steps, 1e6)), \
            int(number(self.envs, 4))
        resume = self.resume.get() and os.path.exists(f["checkpoint"])
        if not resume:
            lost = [os.path.basename(p) for p in (f["checkpoint"], f["final"])
                    if os.path.exists(p)]
            if lost and not messagebox.askyesno(
                    "Start from scratch",
                    f"Seed {seed} will start learning from nothing, and when it finishes "
                    f"it replaces {' and '.join(lost)}.\n\nStart anyway?"):
                return
        args = ["--seed", str(seed), "--steps", str(steps), "--envs", str(envs)]
        self._launch(args + (["--resume"] if resume else []),
                     "resumed" if resume else "started")
        self.status.config(text=f"Training seed {seed} ({'resumed' if resume else 'new'}). "
                                "The first batch takes a minute or so.")

    def stop(self):
        if self.running():
            self.proc.terminate()   # the workers notice their pipe close and exit
            self.status.config(text="Stopped. The checkpoint is kept: Start resumes it.")

    def snapshot(self):
        """A driver to watch from a checkpoint saved before snapshots existed."""
        if not os.path.exists(self.files()["checkpoint"]):
            messagebox.showinfo("Snapshot", "This seed has no checkpoint.")
            return
        self._launch(["--seed", str(int(number(self.seed, 0))), "--export-only"], "snapshot")
        self.status.config(text="Reading the checkpoint (needs PyTorch, a few seconds)...")

    # ---------- watching ----------
    def _poll(self):
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                break
            self.log.insert("end", line)
            self.log.see("end")
        if self.proc is not None and self.proc.poll() is not None:
            code, self.proc = self.proc.returncode, None
            self.start_button.config(state="normal")
            self.snap_button.config(state="normal")
            self.stop_button.config(state="disabled")
            if code == 0:
                self.status.config(text="Finished." if self.proc_label != "snapshot"
                                   else "Snapshot saved.")
            elif "Stopped" not in self.status.cget("text"):
                self.status.config(text=f"train.py ended with an error ({code}): see the log.")
        self.refresh()
        self.after(2000, self._poll)

    def refresh(self, force=False):
        f = self.files()
        changed = force
        mtime = os.path.getmtime(f["progress"]) if os.path.exists(f["progress"]) else None
        if mtime != self.progress_mtime:
            self.progress_mtime, changed = mtime, True
            self.batches = []
            if mtime:
                with open(f["progress"]) as fh:
                    self.batches = [json.loads(line) for line in fh if line.strip()]
        live = f["live"] if os.path.exists(f["live"]) else (
            f["final"] if os.path.exists(f["final"]) else None)
        mtime = os.path.getmtime(live) if live else None
        if mtime != self.live_mtime:
            self.live_mtime, changed = mtime, True
            self.map = self._merge_map(live) if live else None
            if live and self.follow.get() and self.running():
                rel = os.path.relpath(live, MODELS).replace("\\", "/")
                if self.app.sim_tab.model.get() != rel:
                    self.app.sim_tab.use_model(rel)
        if changed:
            self._describe(live)
            self.draw()

    def _merge_map(self, path):
        from learning import LearnedDriver, merge_map
        try:
            return merge_map(LearnedDriver(path), DISTANCES, SPEEDS)
        except (OSError, ValueError, KeyError):
            return None     # caught half-written; the next poll tries again

    def _describe(self, live):
        if self.running() and self.proc_label != "snapshot":
            prefix = "Training. "
        else:
            prefix = ""
        b = self.batches
        target = int(number(self.steps, 1e6))
        parts = []
        if b:
            done = b[-1]["steps"]
            parts.append(f"{done:,} of {target:,} decisions ({done / target:.0%}).")
            # Speed from this session's lines only: 'seconds' restarts on resume.
            start = len(b) - 1
            while start > 0 and b[start - 1]["seconds"] < b[start]["seconds"]:
                start -= 1
            session = b[start:][-SMOOTH:]
            if len(session) >= 2 and session[-1]["seconds"] > session[0]["seconds"]:
                rate = (session[-1]["steps"] - session[0]["steps"]) / (
                    session[-1]["seconds"] - session[0]["seconds"])
                if rate > 0 and done < target and prefix:
                    parts.append(f"{rate:.0f} decisions/s, about "
                                 f"{(target - done) / rate / 60:.0f} min left.")
            recent = b[-SMOOTH:]
            trips = sum(x["trips"] for x in recent)
            crash = sum((x["crash_rate"] or 0) * x["trips"] for x in recent) / max(trips, 1)
            parts.append(f"Last {len(recent)} batches: {trips} trips, {crash:.1%} crashed.")
        elif os.path.exists(self.files()["checkpoint"]):
            parts.append("Has a checkpoint but no learning curves yet (they start with the "
                         "next batch). Snapshot checkpoint shows what it does now.")
        else:
            parts.append("Not trained yet.")
        if live:
            parts.append(f"Merge map from {os.path.basename(live)}.")
        if not self.running() or prefix:
            self.status.config(text=prefix + " ".join(parts))

    def draw(self):
        figure = self.chart.figure
        figure.clear()
        axes = self.chart.axes = [figure.add_subplot(1, 4, i + 1) for i in range(4)]
        b = self.batches
        steps = [x["steps"] / 1000 for x in b]

        for ax, key, title in ((axes[0], "reward", "Score per trip (higher is better)"),
                               (axes[1], "delay", "Delay per trip (s)")):
            values = [x[key] for x in b]
            ax.plot(steps, [np.nan if v is None else v for v in values], color=SERIES[0],
                    alpha=0.25, linewidth=1)
            ax.plot(steps, rolling(values), color=SERIES[0])
            ax.set_title(title)
            ax.set_xlabel(f"thousand decisions; bold: last {SMOOTH} batches")

        ax = axes[2]
        ax.set_title("Where it starts to merge, over training")
        if b:
            # Group batches so each column holds enough trips to show a pattern.
            groups = max(1, len(b) // 40)
            columns, edges = [], [0.0]
            for i in range(0, len(b), groups):
                chunk = b[i:i + groups]
                counts = np.sum([x["merge_histogram"] for x in chunk], axis=0)
                columns.append(counts / max(counts.sum(), 1))
                edges.append(chunk[-1]["steps"] / 1000)
            grid = np.array(columns).T
            ax.pcolormesh(edges, np.linspace(0, 1000, grid.shape[0] + 1), grid, cmap=BLUES,
                          vmin=0, vmax=max(grid.max(), 1e-9), shading="flat")
            ax.grid(False)
        ax.set_xlabel("thousand decisions")
        ax.set_ylabel("m before the closure (darker: more trips)")
        ax.set_ylim(0, 1000)

        ax = axes[3]
        ax.set_title("Chance it moves over now, with this snapshot")
        if self.map is not None:
            ax.imshow(self.map, origin="lower", aspect="auto", cmap=BLUES, vmin=0, vmax=1,
                      extent=(DISTANCES[0], DISTANCES[-1], SPEEDS[0], SPEEDS[-1]))
            ax.grid(False)
        else:
            ax.text(0.5, 0.5, "no snapshot yet", ha="center", va="center",
                    transform=ax.transAxes, color=TEXT_2)
        ax.set_xlabel("m to the closure (closure on the right, as below)")
        ax.set_ylabel("traffic speed, m/s (bottom: queue)")
        if not b:
            for a in axes[:3]:
                a.set_xticks([])
                a.set_yticks([])
                a.text(0.5, 0.5, "no learning curves yet", ha="center", va="center",
                       transform=a.transAxes, color=TEXT_2)
        self.chart.draw()

    def _hover(self, event):
        ax, text = event.inaxes, " "
        axes = self.chart.axes
        if ax is axes[3] and self.map is not None and event.xdata is not None:
            i = int(np.abs(DISTANCES - event.xdata).argmin())
            j = int(np.abs(SPEEDS - event.ydata).argmin())
            text = (f"{DISTANCES[i]:.0f} m before the closure, traffic at {SPEEDS[j]:.0f} m/s: "
                    f"moves over now with chance {self.map[j, i]:.0%}")
        elif ax in axes[:3] and self.batches and event.xdata is not None:
            x = min(self.batches, key=lambda r: abs(r["steps"] / 1000 - event.xdata))
            md = x["merge_distance"]
            text = (f"After {x['steps']:,} decisions: score {x['reward'] or 0:.1f}, "
                    f"delay {x['delay'] or 0:.0f} s, {x['trips']} trips, median merge "
                    + (f"{md:.0f} m before the closure" if md is not None else "-"))
        self.chart.readout.config(text=text)
