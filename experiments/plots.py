"""Charts for the report, drawn from ``report/data/benchmark.json``.

    python -m experiments.plots
"""

from __future__ import annotations

import json

import numpy as np

from .plotting import COLORS, INK_2, MUTED, SERIES, SURFACE, ringed, setup
from .scenes import ROOT

import matplotlib.pyplot as plt  # noqa: E402  (backend chosen in plotting)

DATA = ROOT / "report" / "data" / "benchmark.json"
OUT = ROOT / "report" / "figures" / "plots"

STAGE_LABELS = {"prepare": "Prepare", "domain": "Domain", "guidance": "Guidance",
                "assemble": "Assemble", "solve": "Solve", "compose": "Compose"}
SOLVER_NAMES = {"direct": "Sparse LU", "mgcg": "MG-preconditioned CG",
                "multigrid": "Multigrid V-cycles", "cg": "Conjugate gradients",
                "sor": "Red-black SOR", "jacobi": "Jacobi", "dst": "DST (square Ω)"}
SOLVER_COLORS = dict(zip(SOLVER_NAMES, SERIES))
OP_NAMES = {"seamless": "Seamless cloning", "mixed": "Mixed cloning",
            "monochrome": "Monochrome transfer", "flatten": "Texture flattening",
            "illumination": "Illumination change", "color": "Colour change",
            "decolorize": "Decolourisation", "tile": "Seamless tiling"}


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def _end_label(ax, x, y, text) -> None:
    ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=7.5, color=INK_2)


def plot_stages(results: dict) -> None:
    """Share of each pipeline stage, per operation (100% stacked bars)."""
    rows = results["stages"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    names = [OP_NAMES[r["operation"]] for r in rows][::-1]
    rows = rows[::-1]
    left = np.zeros(len(rows))
    for i, stage in enumerate(STAGE_LABELS):
        share = np.array([r["stages"][stage] / r["total"] * 100 for r in rows])
        ax.barh(names, share, left=left, height=0.6, color=SERIES[i], label=STAGE_LABELS[stage],
                edgecolor=SURFACE, linewidth=1.0)
        left += share
    for y, r in enumerate(rows):
        ax.annotate(f"{r['total'] * 1e3:.0f} ms · {r['unknowns'] / 1e3:.0f}k px", (100, y),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK_2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the total time (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0,
              columnspacing=1.0, fontsize=7.5)
    _save(fig, "stages.svg")


def plot_stages_vs_size(results: dict) -> None:
    """Stage shares of the sparse-LU pipeline as |Ω| grows."""
    rows = [r for r in results["scaling"] if "direct" in r["solvers"]]
    labels = [f"{r['n'] / 1e3:.0f}k" for r in rows]  # nominal sizes (1k, 3k, ...)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    bottom = np.zeros(len(rows))
    for i, stage in enumerate(STAGE_LABELS):
        share = np.array([r["solvers"]["direct"]["stages"][stage]
                          / sum(r["solvers"]["direct"]["stages"].values()) * 100 for r in rows])
        ax.bar(labels, share, bottom=bottom, width=0.55, color=SERIES[i],
               label=STAGE_LABELS[stage], edgecolor=SURFACE, linewidth=1.0)
        bottom += share
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of time (%)")
    ax.set_xlabel("Unknowns |Ω|")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0,
              columnspacing=1.0, fontsize=7.5)
    _save(fig, "stages_vs_size.svg")


def plot_scaling(results: dict) -> None:
    rows = results["scaling"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for method, name in SOLVER_NAMES.items():
        pts = [(r["solvers"][method]["n"], r["solvers"][method]["total"]) for r in rows
               if method in r["solvers"]]
        if not pts:
            continue
        x, y = map(np.array, zip(*pts))
        ringed(ax, x, y, SOLVER_COLORS[method], label=name)
        if method in ("jacobi", "sor", "cg", "dst"):  # the converging trio relies on the legend
            _end_label(ax, x[-1], y[-1], name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(right=2.5e6)
    ax.set_xlabel("Unknowns |Ω| (disk-shaped selection)")
    ax.set_ylabel("Seamless cloning, total time (s)")
    ax.legend(loc="upper left", fontsize=7.5)
    _save(fig, "scaling.svg")


def plot_convergence(results: dict) -> None:
    conv = results["convergence"]
    order = ["multigrid", "mgcg", "cg", "sor", "jacobi"]
    for name, xkey, xlabel, logx in (("convergence_iter.svg", "iter", "Iteration", True),
                                     ("convergence_time.svg", "seconds", "Time (s)", True)):
        fig, ax = plt.subplots(figsize=(3.15, 2.7))
        for method in order:
            entry = conv[method]
            res = np.array(entry["residual"])
            if xkey == "iter":
                x = np.arange(len(res)) + 1
            else:
                x = np.array(entry["seconds"]) + entry.get("setup", 0.0)
            ax.plot(x, res, color=SOLVER_COLORS[method], label=SOLVER_NAMES[method])
        ax.axhline(results.get("tolerance", 1e-6), color=MUTED, linewidth=0.8,
                   linestyle=(0, (2, 2)))
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Relative residual")
        if xkey == "iter":
            ax.legend(fontsize=7, loc="lower left")
        _save(fig, name)


def plot_interactive(results: dict) -> None:
    rows = results["interactive"]
    n = np.array([r["n"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.15, 2.7))
    series = [("First solve (LU factorisation)", [r["direct"]["first"] for r in rows],
               COLORS["blue"]),
              ("Next solves, cached LU", [r["direct"]["cached"] for r in rows], COLORS["orange"]),
              ("Next solves, cached multigrid", [r["multigrid"]["cached"] for r in rows],
               COLORS["aqua"])]
    for label, y, color in series:
        ringed(ax, n, np.array(y) * 1e3, color, label=label)
    ax.axhline(1000 / 30, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.annotate("30 fps", (n[0], 1000 / 30), xytext=(0, 3), textcoords="offset points",
                fontsize=7, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Unknowns |Ω|")
    ax.set_ylabel("Time per update (ms)")
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, "interactive.svg")


def plot_implementations(results: dict) -> None:
    impl = results["implementations"]
    rows = impl["rows"]
    n = np.array([r["n"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    series = [("Ours, sparse LU", "ours_direct", COLORS["blue"]),
              ("Ours, multigrid", "ours_multigrid", COLORS["orange"]),
              ("OpenCV seamlessClone (C++)", "opencv", COLORS["aqua"])]
    if impl.get("cheind_available"):
        series.append(("cheind/poisson-image-editing (C++)", "cheind", COLORS["yellow"]))
    for label, key, color in series:
        y = np.array([r[key] for r in rows])
        ringed(ax, n, y, color, label=label)
        _end_label(ax, n[-1], y[-1], label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(right=n[-1] * 12)
    ax.set_xlabel("Unknowns |Ω|")
    ax.set_ylabel("Seamless cloning, total time (s)")
    ax.legend(fontsize=7.5, loc="upper left")
    _save(fig, "implementations.svg")


def complexity_exponents(results: dict) -> dict:
    """Least-squares slope of log(time) against log(|Ω|) over the three largest sizes."""
    rows = results["scaling"]
    out = {}
    for method in SOLVER_NAMES:
        pts = [(r["solvers"][method]["n"], r["solvers"][method]["total"]) for r in rows
               if method in r["solvers"]]
        if len(pts) >= 3:
            x, y = np.log(np.array(pts[-3:])).T
            out[method] = float(np.polyfit(x, y, 1)[0])
    return out


def main() -> None:
    setup()
    results = json.loads(DATA.read_text())
    derived = {"exponents": complexity_exponents(results)}
    (DATA.parent / "derived.json").write_text(json.dumps(derived, indent=1) + "\n")
    print("empirical exponents:", {k: round(v, 2) for k, v in derived["exponents"].items()})
    plot_stages(results)
    plot_stages_vs_size(results)
    plot_scaling(results)
    plot_convergence(results)
    plot_interactive(results)
    plot_implementations(results)
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
