"""Shared matplotlib style for the report's charts.

Colours follow a validated categorical palette, used in fixed slot order
(slots 1-6 pass the colour-vision-deficiency checks for adjacent series);
gridlines are solid hairlines and text uses neutral ink, never series colours.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "magenta": "#e87ba4",
    "green": "#008300",
    "violet": "#6250d6",
    "red": "#e34948",
    "neutral": "#f0efec",
}
SERIES = [COLORS[k] for k in ("blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red")]

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def setup() -> None:
    plt.rcParams.update({
        "font.family": ["Google Sans", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.facecolor": SURFACE,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 5,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "svg.fonttype": "path",
        "figure.dpi": 150,
    })


def ringed(ax, x, y, color, **kwargs):
    """Line with markers that carry a surface-coloured ring (stay legible at crossings)."""
    return ax.plot(x, y, color=color, marker="o", markeredgecolor=SURFACE,
                   markeredgewidth=1.2, **kwargs)
