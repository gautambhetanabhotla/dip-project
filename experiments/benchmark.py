"""Runtime analysis of the Poisson editing pipeline.

    python -m experiments.benchmark            # everything (a few minutes)
    python -m experiments.benchmark --quick    # smaller sizes, fewer repeats
    python -m experiments.benchmark --only implementations   # e.g. just one part

Results are merged into ``report/data/benchmark.json``; the charts are drawn
by :mod:`experiments.plots`.

The C++ reference implementation (cheind/poisson-image-editing) is included
when the environment variable ``CHEIND_BENCH`` points at the launcher built by
``experiments/cheind/build.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import scipy

import lib
from lib.domain import Domain
from lib.masks import disk_mask
from lib.metrics import psnr
from lib.solvers import FactorCache, solve
from lib.system import assemble
from lib.guidance import gradient

from .scenes import ROOT, load_scenes

DATA = ROOT / "report" / "data"
RESULTS = DATA / "benchmark.json"

# Capped at 300k unknowns: the sparse LU factorisation needs ~2.3 GB at 1M unknowns,
# which is more than a typical laptop has to spare.
SIZES = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000]
#: largest |Ω| each solver is run on (slow solvers are capped)
CAPS = {"direct": 300_000, "multigrid": 300_000, "mgcg": 300_000, "dst": 300_000,
        "cg": 300_000, "sor": 100_000, "jacobi": 10_000}
TOL = 1e-6


def machine() -> dict:
    cpu = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
            "os": platform.system()}


def median_time(fn, repeats: int) -> tuple[float, object]:
    times, out = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), out


def canvas() -> tuple[np.ndarray, np.ndarray]:
    """A 1411x1411 destination (retina) and a source of the same size."""
    target = lib.load_image(ROOT / "samples" / "retina.jpg")
    hubble = lib.load_image(ROOT / "samples" / "hubble_deep_field.jpg")
    reps = (int(np.ceil(target.shape[0] / hubble.shape[0])),
            int(np.ceil(target.shape[1] / hubble.shape[1])), 1)
    source = np.ascontiguousarray(np.tile(hubble, reps)[: target.shape[0], : target.shape[1]])
    return source, target


def disk_for(shape, n: int) -> np.ndarray:
    h, w = shape[:2]
    return disk_mask(shape, (w / 2, h / 2), np.sqrt(n / np.pi))


def square_for(shape, n: int) -> np.ndarray:
    h, w = shape[:2]
    side = int(round(np.sqrt(n)))
    m = np.zeros((h, w), bool)
    y0, x0 = (h - side) // 2, (w - side) // 2
    m[y0:y0 + side, x0:x0 + side] = True
    return m


# --------------------------------------------------------------------------- experiments


def bench_stages(repeats: int) -> list[dict]:
    """Per-stage timings of every operation on its demo scene (direct solver, no cache)."""
    scenes = load_scenes()
    picks = [("seamless", "galaxy_sky"), ("mixed", "wall_writing"),
             ("monochrome", "emblem_shoulder"), ("flatten", "flatten_face"),
             ("illumination", "spoon_glare"), ("color", "red_rocket"),
             ("decolorize", "coffee_cup"), ("tile", "tile_wood")]
    rows = []
    for op, key in picks:
        s = scenes[key]
        d = s.load()

        def run(s=s, d=d, op=op):
            if op in ("seamless", "mixed", "monochrome"):
                fn = {"seamless": lib.seamless_clone, "mixed": lib.mixed_clone,
                      "monochrome": lib.monochrome_transfer}[op]
                return fn(d["source"], d["target"], d["source_mask"], s.offset)
            img, m = d["target"], d["target_mask"]
            if op == "flatten":
                return lib.texture_flatten(img, m, **s.params)
            if op == "illumination":
                return lib.illumination_change(img, m, **s.params)
            if op == "color":
                p = s.params
                return lib.color_change(img, m, (p["red"], p["green"], p["blue"]))
            if op == "decolorize":
                return lib.decolorize_background(img, m)
            ys, xs = np.nonzero(m)
            rect = (ys.min(), xs.min(), np.ptp(ys) + 1, np.ptp(xs) + 1)
            return lib.seamless_tile(img, rect, solver="direct")

        run()  # warm-up
        results = [run() for _ in range(repeats)]
        stages = {k: float(np.median([r.timings[k] for r in results])) for k in lib.STAGES}
        rows.append({"operation": op, "scene": key, "title": s.title,
                     "unknowns": results[0].n_unknowns, "stages": stages,
                     "total": float(sum(stages.values()))})
        print(f"  {op:12s} n={rows[-1]['unknowns']:7d} total {rows[-1]['total'] * 1e3:7.1f} ms")
    return rows


def bench_scaling(sizes: list[int], repeats: int) -> list[dict]:
    """Seamless cloning of disks of growing size with every solver."""
    source, target = canvas()
    rows = []
    for n in sizes:
        mask = disk_for(target.shape, n)
        square = square_for(target.shape, n)
        reps = repeats if n <= 100_000 else 1
        entry = {"n": int(mask.sum()), "solvers": {}}
        reference = None
        for method in ["direct", "mgcg", "multigrid", "cg", "sor", "jacobi", "dst"]:
            if n > CAPS[method]:
                continue
            m = square if method == "dst" else mask
            opts = {"tol": TOL}
            if method in ("sor", "jacobi"):
                opts.update(check_every=10, maxiter=200_000)
            if method == "cg":
                opts.update(maxiter=100_000)
            fn = lambda m=m, method=method, opts=opts: lib.seamless_clone(  # noqa: E731
                source, target, m, solver=method, solver_options=opts)
            if reps > 1:
                fn()  # warm-up
            t, res = median_time(fn, reps)
            info = res.solve_info
            item = {"total": t, "stages": res.timings, "iterations": info.iterations,
                    "residual": info.residual, "setup": info.setup_time,
                    "converged": info.converged, "n": res.n_unknowns}
            if method == "direct":
                reference = res.image
                item["fill_in"] = info.extra.get("fill_in")
            elif method != "dst" and reference is not None:
                item["max_abs_diff_vs_direct"] = float(
                    np.abs(res.image.astype(int) - reference.astype(int)).max())
            entry["solvers"][method] = item
            print(f"  n={n:8d} {method:10s} {t * 1e3:9.1f} ms  it={info.iterations}")
        # OpenCV (a C++ implementation of the paper, DST-based, on the bounding box)
        t, out = median_time(lambda m=mask: lib.opencv_seamless_clone(source, target, m), reps)
        entry["solvers"]["opencv"] = {"total": t, "psnr_vs_ours": psnr(out, reference)}
        print(f"  n={n:8d} opencv     {t * 1e3:9.1f} ms")
        rows.append(entry)
    return rows


def bench_convergence(n: int) -> dict:
    """Relative residual per iteration (and per second) of the iterative solvers."""
    source, target = canvas()
    mask = disk_for(target.shape, n)
    roi, g, omega = lib.align_source(source, mask, target.shape, (0, 0))
    d = Domain.from_mask(omega)
    A, b = assemble(d, lib.image.as_float(target[roi]), gradient(g))
    out = {"n": d.n}
    for method, opts in [("jacobi", {"maxiter": 3000}), ("sor", {"maxiter": 3000}),
                         ("cg", {"maxiter": 3000}), ("multigrid", {"maxiter": 40}),
                         ("mgcg", {"maxiter": 40})]:
        stamps = []
        start = time.perf_counter()
        _, info = solve(A, b, method, coords=(d.ys, d.xs), tol=1e-10,
                        callback=lambda it, r: stamps.append(time.perf_counter() - start),
                        **opts)
        out[method] = {"residual": info.history, "seconds": stamps,
                       "setup": info.setup_time, "iterations": info.iterations,
                       "extra": {k: v for k, v in info.extra.items() if k != "levels"}}
        print(f"  {method:10s} {info.iterations:5d} it, final residual {info.history[-1]:.1e}")
    return out


def bench_interactive(sizes: list[int], repeats: int) -> list[dict]:
    """Latency of re-solving after moving the source (same Ω, new right-hand side)."""
    source, target = canvas()
    rows = []
    for n in sizes:
        mask = disk_for(target.shape, n)
        entry = {"n": int(mask.sum())}
        for method in ("direct", "multigrid"):
            cache = FactorCache()
            first = lib.seamless_clone(source, target, mask, offset=(0, 0), solver=method,
                                       solver_options={"cache": cache, "tol": TOL})
            times = []
            for k in range(repeats):
                start = time.perf_counter()
                res = lib.seamless_clone(source, target, mask, offset=(0, 0),
                                         solver=method,
                                         solver_options={"cache": cache, "tol": TOL})
                times.append(time.perf_counter() - start)
                assert res.solve_info.cached
            entry[method] = {"first": first.total_time, "cached": float(np.median(times))}
        rows.append(entry)
        print(f"  n={entry['n']:8d} direct first {entry['direct']['first'] * 1e3:8.1f} ms, "
              f"cached {entry['direct']['cached'] * 1e3:7.1f} ms | multigrid cached "
              f"{entry['multigrid']['cached'] * 1e3:7.1f} ms")
    return rows


def bench_paper_reference(repeats: int) -> dict:
    """The paper's data point: 0.4 s per system for a 60,000-pixel disk (Pentium 4)."""
    source, target = canvas()
    mask = disk_for(target.shape, 60_000)
    out = {"n": int(mask.sum()), "paper_seconds_per_channel": 0.4}
    for method in ("direct", "multigrid", "mgcg", "sor"):
        opts = {"tol": TOL} if method != "sor" else {"tol": TOL, "check_every": 10}
        fn = lambda method=method, opts=opts: lib.seamless_clone(  # noqa: E731
            source, target, mask, solver=method, solver_options=opts)
        fn()
        t, res = median_time(fn, repeats)
        out[method] = {"total": t, "solve": res.timings["solve"],
                       "solve_per_channel": res.timings["solve"] / 3}
        print(f"  {method:10s} total {t * 1e3:7.1f} ms, solve/channel "
              f"{res.timings['solve'] / 3 * 1e3:7.1f} ms")
    return out


def bench_implementations(sizes: list[int], repeats: int) -> dict:
    """Ours vs OpenCV vs the C++ reference (cheind), on the same inputs."""
    source, target = canvas()
    launcher = os.environ.get("CHEIND_BENCH")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if launcher:
            lib.save_image(tmp / "bg.png", target)
            lib.save_image(tmp / "fg.png", source)
        for n in sizes:
            mask = disk_for(target.shape, n)
            reps = repeats if n <= 100_000 else 1
            entry = {"n": int(mask.sum())}
            t, ours = median_time(lambda m=mask: lib.seamless_clone(source, target, m), reps)
            entry["ours_direct"] = t
            t, _ = median_time(lambda m=mask: lib.seamless_clone(
                source, target, m, solver="multigrid"), reps)
            entry["ours_multigrid"] = t
            t, cv = median_time(lambda m=mask: lib.opencv_seamless_clone(source, target, m), reps)
            entry["opencv"] = t
            entry["opencv_psnr"] = psnr(cv, ours.image)
            if launcher:
                lib.save_mask(tmp / "mask.png", mask)
                proc = subprocess.run(
                    [launcher, str(tmp / "bg.png"), str(tmp / "fg.png"), str(tmp / "mask.png"),
                     "0", "0", str(reps), str(tmp / "out.png")],
                    capture_output=True, text=True, check=True)
                entry["cheind"] = json.loads(proc.stdout)["median"]
                entry["cheind_psnr"] = psnr(lib.load_image(tmp / "out.png"), ours.image)
            rows.append(entry)
            extra = f", cheind {entry['cheind'] * 1e3:8.1f} ms" if launcher else ""
            print(f"  n={entry['n']:8d} ours {entry['ours_direct'] * 1e3:8.1f} ms, "
                  f"opencv {entry['opencv'] * 1e3:8.1f} ms{extra}")
    return {"cheind_available": bool(launcher), "rows": rows}


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small sizes, fewer repeats")
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["stages", "scaling", "convergence", "interactive", "paper",
                                 "implementations"])
    args = parser.parse_args()
    sizes = SIZES[:4] if args.quick else SIZES
    repeats = 2 if args.quick else 5
    parts = args.only or ["stages", "scaling", "convergence", "interactive", "paper",
                          "implementations"]

    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results["machine"] = machine()
    results["tolerance"] = TOL
    runners = {
        "stages": lambda: bench_stages(repeats),
        "scaling": lambda: bench_scaling(sizes, repeats),
        "convergence": lambda: bench_convergence(30_000 if args.quick else 100_000),
        "interactive": lambda: bench_interactive(sizes[:6], repeats),
        "paper": lambda: bench_paper_reference(repeats),
        "implementations": lambda: bench_implementations(sizes[:6], repeats),
    }
    for part in parts:
        print(f"[{part}]")
        results[part] = runners[part]()
        DATA.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    print("results written to", RESULTS)


if __name__ == "__main__":
    main()
