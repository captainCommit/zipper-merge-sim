"""Small pieces shared by the tabs of the window."""
import os
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")

# Categorical slots, in this order. Up to three on one chart.
SERIES = ("#257de0", "#f47230", "#00b894")
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# One hue, light to dark, for magnitudes such as a heatmap.
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# Two opposite directions with grey at zero: blue below, red above.
DIVERGING = LinearSegmentedColormap.from_list("diverging", [
    "#1757ac", "#519ced", "#efefef", "#eb6263", "#b3261e"])

matplotlib.rcParams.update({
    "font.size": 8, "font.family": "Segoe UI", "axes.titlesize": 9,
    "axes.titlelocation": "left", "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8,
})


class Chart:
    """A matplotlib figure inside a Tk frame, with a one-line readout for hovering."""

    def __init__(self, parent, columns=1):
        self.frame = ttk.Frame(parent)
        self.figure = Figure(figsize=(4, 3), dpi=96, layout="constrained")
        self.axes = [self.figure.add_subplot(1, columns, i + 1) for i in range(columns)]
        self.canvas = FigureCanvasTkAgg(self.figure, self.frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.readout = ttk.Label(self.frame, text=" ", foreground=TEXT_2)
        self.readout.pack(fill="x")

    def draw(self):
        self.canvas.draw_idle()


class Slider(ttk.Frame):
    """A label, a slider that snaps to `step`, and the value it is at."""

    def __init__(self, parent, text, lo, hi, step, value, fmt="{:.2f}", on_change=None,
                 length=150):
        super().__init__(parent)
        self.step, self.fmt, self.on_change = step, fmt, on_change
        self.var = tk.DoubleVar(value=value)
        ttk.Label(self, text=text, width=16).pack(side="left")
        self.scale = ttk.Scale(self, from_=lo, to=hi, variable=self.var, length=length,
                               command=self._moved)
        self.scale.pack(side="left")
        self.shown = ttk.Label(self, width=7)
        self.shown.pack(side="left", padx=(6, 0))
        self._show()

    def _moved(self, _=None):
        snapped = round(round(self.var.get() / self.step) * self.step, 6)
        changed = snapped != getattr(self, "_last", None)
        self.var.set(snapped)
        self._show()
        if changed and self.on_change:
            self.on_change()

    def _show(self):
        self._last = self.var.get()
        self.shown.config(text=self.fmt.format(self._last))

    def get(self):
        return self.var.get()

    def set(self, value):
        self.var.set(value)
        self._show()


def number(var, default):
    """A Tk variable as a float, or the default while the box holds something else."""
    try:
        return float(var.get())
    except (tk.TclError, ValueError):
        return default
