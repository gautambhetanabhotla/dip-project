"""Figures and data for the mean-value-coordinates and video sections of the report.

    python -m experiments.mvc_video

writes ``report/figures/{mvc,video}/`` and ``report/data/{mvc,video}.json``.
Requires the demo clips (``python -m experiments.video_scenes``).
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
from scipy.spatial import Delaunay

import lib
from lib import mvc, tracking
from lib.masks import draw_outline
from lib.solvers import FactorCache
from lib.video import load_clip
from lib.video_editing import VideoSettings, composite_video

from .benchmark import canvas, disk_for
from .plotting import COLORS, INK_2, MUTED, SERIES, SURFACE, ringed, setup
from .scenes import ROOT, SAMPLES, load_scenes
from .video_scenes import FRAMES, load_video_presets

import matplotlib.pyplot as plt  # noqa: E402  (backend chosen in plotting)

FIG = ROOT / "report" / "figures"
DATA = ROOT / "report" / "data"
OUTLINE = (255, 64, 64)


def save(name: str, image: np.ndarray) -> None:
    path = FIG / name
    path.parent.mkdir(parents=True, exist_ok=True)
    img = lib.to_uint8(image)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])


def median_time(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), out


# --------------------------------------------------------------------------- MVC


def mvc_accuracy() -> list[dict]:
    """MVC against the Poisson solution on the cloning scenes of the report."""
    scenes = load_scenes()
    rows = []
    for key in ("galaxy_sky", "remove_tower", "remove_patch", "emblem_shoulder"):
        s = scenes[key]
        d = s.load()
        args = (d["source"], d["target"], d["source_mask"], s.offset)
        poisson = lib.seamless_clone(*args)
        omega = poisson.mask
        row = {"scene": key, "title": s.title, "unknowns": int(omega.sum())}
        for solver in ("mvc", "mvc-exact"):
            res = lib.seamless_clone(*args, solver=solver)
            diff = (res.values - poisson.values)[omega]
            row[solver] = {
                "rms": float(np.sqrt(np.mean(diff ** 2))),
                "p99": float(np.percentile(np.abs(diff), 99)),
                "psnr": lib.metrics.psnr(res.image, poisson.image),
                **{k: float(v) for k, v in res.solve_info.extra.items() if k != "suppressed"},
            }
        rows.append(row)
        print(f"  {key:16s} n={row['unknowns']:6d}  MVC RMS {row['mvc']['rms']:.2f}  "
              f"PSNR {row['mvc']['psnr']:.1f} dB")
    return rows


def mvc_figures() -> None:
    s = load_scenes()["galaxy_sky"]
    d = s.load()
    args = (d["source"], d["target"], d["source_mask"], s.offset)
    poisson = lib.seamless_clone(*args)
    m = lib.seamless_clone(*args, solver="mvc")
    box = (0, 165, 165, 345)
    y0, y1, x0, x1 = box
    save("mvc/poisson.jpg", poisson.image[y0:y1, x0:x1])
    save("mvc/mvc.jpg", m.image[y0:y1, x0:x1])

    # membranes (luminance) and their difference
    _, g, omega = lib.align_source(d["source"], d["source_mask"], d["target"].shape, s.offset)
    g = lib.image.as_float(g)
    mem_p = np.where(omega, lib.luminance(poisson.values - g), np.nan)
    mem_m = np.where(omega, lib.luminance(m.values - g), np.nan)
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3))
    lim = np.nanmax(np.abs(mem_p))
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("div", [COLORS["blue"], COLORS["neutral"],
                                                      COLORS["red"]])
    cmap.set_bad(alpha=0)
    for ax, data, title in ((axes[0], mem_p, "Laplace membrane"),
                            (axes[1], mem_m, "mean-value membrane")):
        im = ax.imshow(data, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_title(title, fontsize=8.5)
        ax.set_axis_off()
    diff = mem_m - mem_p
    dl = np.nanmax(np.abs(diff))
    im2 = axes[2].imshow(diff, cmap=cmap, norm=TwoSlopeNorm(0, -dl, dl))
    axes[2].set_title("difference", fontsize=8.5)
    axes[2].set_axis_off()
    for ax, img in ((axes[1], im), (axes[2], im2)):
        bar = fig.colorbar(img, ax=ax, fraction=0.046, pad=0.03)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "mvc" / "membranes.svg")
    plt.close(fig)

    # adaptive mesh and the boundary samples of one vertex (the paper's Fig. 3)
    b = mvc.boundary_polygons(omega)
    steiner = mvc.adaptive_vertices(omega)
    vertices = np.concatenate([b.points, steiner]).astype(float)
    tri = Delaunay(vertices)
    centre = np.array(np.nonzero(omega)).mean(axis=1)
    v = steiner[np.argmin(np.linalg.norm(steiner - centre, axis=1))].astype(float)
    a, z, _ = b.loops[0]
    loop = b.points[a:z].astype(float)
    pv, idx, _, _ = mvc._hierarchical_entries(v[None, :], loop)
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    ax.triplot(vertices[:, 1], vertices[:, 0], tri.simplices, color=MUTED, linewidth=0.35)
    ax.plot(loop[:, 1], loop[:, 0], color=INK_2, linewidth=0.8)
    ax.plot(loop[idx, 1], loop[idx, 0], "o", color=COLORS["red"], markersize=3.2,
            markeredgecolor=SURFACE, markeredgewidth=0.6, label="boundary samples")
    ax.plot([v[1]], [v[0]], "o", color=COLORS["blue"], markersize=5.5,
            markeredgecolor=SURFACE, markeredgewidth=0.8, label="mesh vertex")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_axis_off()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "mvc" / "mesh.svg")
    plt.close(fig)


#: crops ``(y0, y1, x0, x1)`` of the mixed-cloning scenes, as in experiments/figures.py
MIXED_SCENES = {"wall_writing": (165, 335, 70, 430), "galaxy_tower": (55, 255, 350, 545)}


def mvc_mixed() -> list[dict]:
    """Mixed cloning with MVC (blended potential) against Poisson mixed cloning.

    Compares, inside Ω, plain MVC seamless cloning, the single-band blend
    (``detail_sigma = 0``) and the two-band blend used by default, and times the
    first placement and a placement with cached coordinates.
    """
    scenes = load_scenes()
    variants = {"seamless": None, "single": {"detail_sigma": 0.0}, "two_band": {}}
    rows = []
    for key, box in MIXED_SCENES.items():
        s = scenes[key]
        d = s.load()
        args = (d["source"], d["target"], d["source_mask"], s.offset)
        ref = lib.mixed_clone(*args)
        omega = ref.mask
        row = {"key": key, "title": s.title, "unknowns": ref.n_unknowns,
               "poisson_ms": median_time(lambda: lib.mixed_clone(*args))[0] * 1e3}
        images = {"poisson": ref.image}
        for name, kw in variants.items():
            if kw is None:
                out = lib.seamless_clone(*args, solver="mvc")
            else:
                out = lib.mixed_clone(*args, solver="mvc", **kw)
            diff = lib.image.as_float(out.image[ref.roi]) - lib.image.as_float(ref.image[ref.roi])
            row[name] = {"rms": float(np.sqrt(np.mean(diff[omega] ** 2)))}
            images[name] = out.image
        cache = FactorCache()

        def run(c=cache):
            return lib.mixed_clone(*args, solver="mvc", solver_options={"cache": c})

        first, _ = median_time(lambda: lib.mixed_clone(*args, solver="mvc"))
        run()
        cached, res = median_time(run)
        row["two_band"].update(first_ms=first * 1e3, cached_ms=cached * 1e3,
                               blend_ms=res.timings["guidance"] * 1e3)
        rows.append(row)
        y0, y1, x0, x1 = box
        for name, img in images.items():
            save(f"mvc/mixed_{key}_{name}.jpg", img[y0:y1, x0:x1])
        print(f"  {key:13s} RMS vs Poisson mixed: seamless {row['seamless']['rms']:.2f}  "
              f"single {row['single']['rms']:.2f}  two-band {row['two_band']['rms']:.2f}  "
              f"({first * 1e3:.0f} / {cached * 1e3:.0f} ms vs {row['poisson_ms']:.0f} ms)")
    return rows


def mvc_timing() -> list[dict]:
    """Preprocessing and per-placement cost of MVC against the sparse direct solver."""
    source, target = canvas()
    rows = []
    for n in (1_000, 3_000, 10_000, 30_000, 100_000, 300_000):
        mask = disk_for(target.shape, n)
        row = {"n": int(mask.sum())}
        for solver in ("direct", "mvc"):
            cache = FactorCache()
            first = lib.seamless_clone(source, target, mask, solver=solver,
                                       solver_options={"cache": cache})
            t, res = median_time(lambda s=solver, c=cache: lib.seamless_clone(
                source, target, mask, (1, 0), solver=s, solver_options={"cache": c}))
            row[solver] = {"first": first.total_time, "setup": first.solve_info.setup_time,
                           "cached": t, "cached_solve": res.timings["solve"]}
            if solver == "mvc":
                row["mesh_vertices"] = res.solve_info.extra["mesh_vertices"]
                row["boundary"] = res.solve_info.extra["boundary_points"]
                row["samples"] = res.solve_info.extra["samples_per_vertex"]
        rows.append(row)
        print(f"  n={row['n']:7d}  LU first {row['direct']['first']*1e3:7.1f} ms, "
              f"cached {row['direct']['cached']*1e3:6.1f} | MVC first "
              f"{row['mvc']['first']*1e3:7.1f} ms, cached {row['mvc']['cached']*1e3:6.1f}")
    return rows


def plot_mvc_timing(rows) -> None:
    n = np.array([r["n"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    series = [("LU, first placement", [r["direct"]["first"] for r in rows], SERIES[0]),
              ("LU, next placements", [r["direct"]["cached"] for r in rows], SERIES[1]),
              ("MVC, first placement", [r["mvc"]["first"] for r in rows], SERIES[2]),
              ("MVC, next placements", [r["mvc"]["cached"] for r in rows], SERIES[3])]
    for label, y, color in series:
        ringed(ax, n, np.array(y) * 1e3, color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Unknowns |Ω|")
    ax.set_ylabel("Seamless cloning (ms)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "mvc" / "timing.svg")
    plt.close(fig)


# --------------------------------------------------------------------------- video


def tracking_accuracy() -> list[dict]:
    """Trackers on the galaxy clip, whose true motion is known by construction."""
    src = load_clip(SAMPLES / "video" / "galaxy_drift.avi")
    mask = lib.load_mask(SAMPLES / "video" / "masks" / "galaxy.png")
    u = np.arange(src.n) / (src.n - 1)
    truth = np.stack([100 * u, 15 * np.sin(2 * np.pi * u)], 1)
    centre = np.array([110.0, 120.0])
    rows = []
    for method in ("template", "klt", "flow"):
        t, trk = median_time(lambda m=method: tracking.track(src.frames, mask, method=m), 1)
        est = np.array([(trk.motion[k] @ np.r_[centre, 1])[:2] - centre for k in range(src.n)])
        err = np.linalg.norm(est - truth, axis=1)
        rows.append({"method": method, "label": tracking.TRACKERS[method],
                     "ms": t * 1e3 / src.n, "mean": float(err.mean()), "max": float(err.max())})
        print(f"  {method:9s} {rows[-1]['ms']:5.1f} ms/frame  error {err.mean():.2f} / "
              f"{err.max():.2f} px")
    return rows


RUNS = [("poisson", "none"), ("poisson", "average"), ("poisson", "regularized"),
        ("poisson", "spatiotemporal"), ("poisson", "blind"), ("mvc", "none"),
        ("mvc", "average"), ("opencv", "none"), ("pyramid", "none"), ("feather", "none"),
        ("naive", "none")]


#: mixed cloning of the handwriting onto the panning wall: Poisson (the preset) against MVC
#: (blend, temporal strategy, soft mixing); soft mixing applies to the Poisson solve only
WALL_RUNS = [("poisson", "none", False), ("poisson", "none", True),
             ("poisson", "regularized", False), ("poisson", "regularized", True),
             ("mvc", "none", False), ("mvc", "average", False)]


def video_runs() -> dict:
    presets = load_video_presets()
    p = presets["galaxy_launch"]
    src = load_clip(SAMPLES / p["source"])
    dst = load_clip(SAMPLES / p["target"])
    mask = lib.load_mask(SAMPLES / p["source_mask"])
    trk = tracking.track(src.frames, mask, method=p["tracker"], smooth=p["smooth"])
    offs = tracking.placement_offsets(trk, p["offset"], p["placement"])
    rows, series, outputs = [], {}, {}
    for blend, temporal in RUNS:
        timing = composite_video(src, dst, trk, offs,
                                 VideoSettings(blend=blend, temporal=temporal, metrics=False))
        res = composite_video(src, dst, trk, offs, VideoSettings(blend=blend, temporal=temporal))
        st = res.stats
        rows.append({"blend": blend, "temporal": temporal,
                     "ms": timing.stats["ms_per_frame"], "flicker": st["flicker"],
                     "warp": st["warp_error"], "seam": st["seam"],
                     "unknowns": st["unknowns"], "fallbacks": st["fallbacks"]})
        series[f"{blend}:{temporal}"] = st["series"]["flicker"]
        outputs[f"{blend}:{temporal}"] = res.frames
        print(f"  {blend:8s} {temporal:15s} {rows[-1]['ms']:6.1f} ms  flicker {st['flicker']:.2f}"
              f"  warp {st['warp_error']:.2f}  seam {st['seam']:.2f}")

    # frame strips: source with the tracked selection, and the result
    times = [0, FRAMES // 3, 2 * FRAMES // 3, FRAMES - 1]
    for i, t in enumerate(times):
        save(f"video/source_{i}.jpg", draw_outline(src.frames[t], trk.masks[t], OUTLINE, 2))
        save(f"video/result_{i}.jpg", outputs["poisson:average"][t])
        save(f"video/naive_{i}.jpg", outputs["naive:none"][t])
    # the second demo: handwriting stuck to a panning wall
    q = presets["writing_wall"]
    still = load_clip(SAMPLES / q["source"])
    wall = load_clip(SAMPLES / q["target"])
    wmask = lib.load_mask(SAMPLES / q["source_mask"])
    strk = tracking.static_track(wmask, wall.n)
    region = np.zeros(wall.shape[:2], bool)
    ys, xs = lib.bounding_box(wmask)
    region[ys.start + q["offset"][0]:ys.stop + q["offset"][0],
           xs.start + q["offset"][1]:xs.stop + q["offset"][1]] = True
    ttrk = tracking.track(wall.frames, region, method="klt")
    woffs = tracking.placement_offsets(strk, q["offset"], "target", ttrk)
    wall_rows, wall_out = [], {}
    for blend, temporal, soft in WALL_RUNS:
        def settings(metrics, blend=blend, temporal=temporal, soft=soft):
            return VideoSettings(blend=blend, mode="mixed", temporal=temporal,
                                 mixed_soft=soft, metrics=metrics)

        timing = composite_video(still, wall, strk, woffs, settings(False))
        res = composite_video(still, wall, strk, woffs, settings(True))
        st = res.stats
        wall_rows.append({"blend": blend, "temporal": temporal, "soft": soft,
                          "ms": timing.stats["ms_per_frame"], "warp": st["warp_error"],
                          "flicker": st["flicker"], "seam": st["seam"]})
        wall_out[(blend, temporal, soft)] = res
        print(f"  wall {blend:8s} {temporal:12s} {'soft' if soft else 'hard'} "
              f"{wall_rows[-1]['ms']:6.1f} ms  flicker {st['flicker']:.2f}  "
              f"warp {st['warp_error']:.2f}  seam {st['seam']:.2f}")
    wres = wall_out[("poisson", "regularized", False)]
    sres = wall_out[("poisson", "regularized", True)]
    mres = wall_out[("mvc", "average", False)]
    for i, t in enumerate((0, FRAMES // 2, FRAMES - 1)):
        save(f"video/wall_{i}.jpg", wres.frames[t])
        save(f"video/wall_mvc_{i}.jpg", mres.frames[t])
    # where hard and soft mixing differ most on the middle frame, enlarged four times
    mid = FRAMES // 2
    diff = np.abs(wres.frames[mid].astype(float) - sres.frames[mid]).sum(axis=-1)
    y, x = np.unravel_index(np.argmax(cv2.blur(diff, (40, 40))), diff.shape)
    y = int(np.clip(y, 25, diff.shape[0] - 25))
    x = int(np.clip(x, 40, diff.shape[1] - 40))
    for name, res in (("hard", wres), ("soft", sres)):
        crop = res.frames[mid][y - 25:y + 25, x - 40:x + 40]
        big = np.kron(crop, np.ones((4, 4, 1), np.uint8))
        path = FIG / "video" / f"wall_zoom_{name}.png"
        cv2.imwrite(str(path), cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    return {"runs": rows, "series": series, "wall": wres.stats | {"series": None},
            "wall_runs": wall_rows,
            "times": times, "frames": FRAMES, "unknowns": rows[0]["unknowns"]}


def plot_flicker(series: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    names = [("poisson:none", "Frame by frame"), ("poisson:average", "Membrane averaging"),
             ("poisson:regularized", "Temporal prior"), ("poisson:spatiotemporal", "Space-time")]
    for (key, label), color in zip(names, SERIES):
        pts = np.array(series[key])
        ax.plot(pts[:, 0], pts[:, 1], color=color, label=label)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Correction change (grey levels)")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5,
              handlelength=1.4, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "video" / "flicker.svg")
    plt.close(fig)


def main() -> None:
    setup()
    DATA.mkdir(parents=True, exist_ok=True)
    print("[mvc accuracy]")
    accuracy = mvc_accuracy()
    print("[mvc figures]")
    mvc_figures()
    print("[mvc timing]")
    timing = mvc_timing()
    plot_mvc_timing(timing)
    print("[mvc mixed cloning]")
    mixed = mvc_mixed()
    (DATA / "mvc.json").write_text(json.dumps({"accuracy": accuracy, "timing": timing,
                                               "mixed": mixed}, indent=1) + "\n")
    print("[tracking]")
    tracks = tracking_accuracy()
    print("[video]")
    video = video_runs()
    plot_flicker(video["series"])
    video["tracking"] = tracks
    (DATA / "video.json").write_text(json.dumps(video, indent=1) + "\n")
    print("written", DATA / "mvc.json", DATA / "video.json")


if __name__ == "__main__":
    main()
