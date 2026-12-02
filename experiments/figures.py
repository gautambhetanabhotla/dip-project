"""Qualitative figures and quality metrics for the report.

    python -m experiments.figures

writes image panels to ``report/figures/`` and metrics to ``report/data/``.
Every figure is produced from the scenes in :mod:`experiments.scenes`, i.e.
from exactly the inputs that the GUI's *Examples* menu loads.
"""

from __future__ import annotations

import json
import time
from typing import Callable

import cv2
import numpy as np

import lib
from lib.guidance import gradient
from lib.masks import draw_outline
from lib.metrics import band_energy, composite_field, guidance_energy, laplacian_residual, psnr

from .scenes import ROOT, SAMPLES, load_scenes, write_presets

FIGURES = ROOT / "report" / "figures"
DATA = ROOT / "report" / "data"
BAND = 12  # width (px) of the band around Ω used by the quality metric

OUTLINE = (255, 64, 64)
OUTLINE_2 = (64, 220, 255)


def save(name: str, image: np.ndarray, box: tuple[int, int, int, int] | None = None) -> None:
    """Save a panel (optionally cropped to ``box = (y0, y1, x0, x1)``)."""
    img = lib.to_uint8(image)
    if box is not None:
        y0, y1, x0, x1 = box
        img = img[y0:y1, x0:x1]
    path = FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, 93] if path.suffix == ".jpg" else []
    cv2.imwrite(str(path), img, params)


def timed(fn: Callable[[], np.ndarray], repeats: int = 3) -> tuple[np.ndarray, float]:
    """Run ``fn`` a few times; return its output and the median wall time."""
    times, out = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return out, float(np.median(times))


def placed_mask(scene, data) -> np.ndarray:
    roi, _, omega = lib.align_source(data["source"], data["source_mask"],
                                     data["target"].shape, scene.offset)
    full = np.zeros(data["target"].shape[:2], bool)
    full[roi] = omega
    return full


def write_json(name: str, payload) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / name).write_text(json.dumps(payload, indent=2) + "\n")


# --------------------------------------------------------------------------- cloning


def cloning_comparison(scene, data) -> dict:
    """Seamless cloning against the baselines, with the energy of eq. (6)."""
    src, dst, mask, off = data["source"], data["target"], data["source_mask"], scene.offset
    methods: dict[str, Callable[[], np.ndarray]] = {
        "Cut and paste": lambda: lib.naive_paste(src, dst, mask, off),
        "Feathering": lambda: lib.feathered_paste(src, dst, mask, off, radius=6),
        "Laplacian pyramid": lambda: lib.pyramid_blend(src, dst, mask, off, levels=5),
        "OpenCV seamlessClone": lambda: lib.opencv_seamless_clone(src, dst, mask, off),
        "Poisson (ours)": lambda: lib.seamless_clone(src, dst, mask, off).image,
    }
    full_mask = placed_mask(scene, data)
    g_full = lib.image.as_float(dst).copy()
    roi, g_roi, _ = lib.align_source(src, mask, dst.shape, off)
    g_full[roi] = lib.image.as_float(g_roi)
    ideal = composite_field(g_full, dst, full_mask)
    rows, outputs = [], {}
    for name, fn in methods.items():
        out, seconds = timed(fn)
        outputs[name] = out
        e = band_energy(out, full_mask, ideal, band=BAND)
        eq6 = guidance_energy(out, full_mask, gradient(g_full))
        lap = laplacian_residual(out, full_mask, ideal, band=BAND)
        rows.append({"method": name, **e.as_dict(), "eq6_energy": eq6.energy,
                     "laplacian": lap, "ms": seconds * 1e3})
    ours = outputs["Poisson (ours)"]
    for row in rows:
        row["psnr_vs_ours"] = None if row["method"] == "Poisson (ours)" else \
            psnr(outputs[row["method"]], ours)
    return {"scene": scene.key, "title": scene.title, "unknowns": int(full_mask.sum()),
            "rows": rows, "outputs": outputs}


def fig_teaser(scenes) -> None:
    """The three panels of the introductory figure."""
    s = scenes["cat_coffee"]
    d = s.load()
    src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
    box = (10, 290, 90, 510)  # the cup
    # outline the selection on the full-resolution photograph the face was cut from
    cat = lib.load_image(ROOT / "samples" / "chelsea.png")
    face = cv2.resize(mask.astype(np.uint8), (320, 260), interpolation=cv2.INTER_NEAREST)
    selection = np.zeros(cat.shape[:2], bool)
    selection[40:300, 60:380] = face > 0
    save("teaser/source.jpg", draw_outline(cat, selection, OUTLINE, 3))
    save("teaser/naive.jpg", lib.naive_paste(src, dst, mask, off), box)
    save("teaser/poisson.jpg", lib.seamless_clone(src, dst, mask, off).image, box)


def fig_insertion(scenes) -> dict:
    s = scenes["galaxy_sky"]
    d = s.load()
    cmp = cloning_comparison(s, d)
    out = cmp.pop("outputs")
    save("insertion/source.jpg", draw_outline(d["source"], d["source_mask"], OUTLINE, 2))
    save("insertion/target.jpg", d["target"])
    names = {"Cut and paste": "naive", "Feathering": "feathered",
             "Laplacian pyramid": "pyramid", "OpenCV seamlessClone": "opencv",
             "Poisson (ours)": "poisson"}
    box = (0, 165, 165, 345)
    for k, v in names.items():
        save(f"insertion/{v}.jpg", out[k], box)
    save("insertion/poisson_full.jpg", out["Poisson (ours)"])
    save("insertion/naive_full.jpg", out["Cut and paste"])

    # the correction f~ = f - g is a membrane (eq. 5): show its luminance
    res = lib.seamless_clone(d["source"], d["target"], d["source_mask"], s.offset)
    roi, g, omega = lib.align_source(d["source"], d["source_mask"], d["target"].shape, s.offset)
    corr = lib.luminance(res.values) - lib.luminance(lib.image.as_float(g))
    write_json("correction.json", {"min": float(corr[omega].min()), "max": float(corr[omega].max())})
    np.save(FIGURES / "insertion" / "correction.npy", np.where(omega, corr, np.nan))
    save("insertion/g_roi.jpg", g)
    save("insertion/f_roi.jpg", res.values)
    return cmp


def fig_concealment(scenes) -> list[dict]:
    tables = []
    s = scenes["remove_tower"]
    d = s.load()
    cmp = cloning_comparison(s, d)
    out = cmp.pop("outputs")
    tables.append(cmp)
    marked = draw_outline(d["target"], d["source_mask"], OUTLINE_2, 2)
    marked = draw_outline(marked, placed_mask(s, d), OUTLINE, 2)
    save("concealment/input.jpg", marked)
    save("concealment/naive.jpg", out["Cut and paste"])
    save("concealment/poisson.jpg", out["Poisson (ours)"])
    save("concealment/opencv.jpg", out["OpenCV seamlessClone"])

    # mission patch: membrane interpolation (v = 0) against guided interpolation
    s = scenes["remove_patch"]
    d = s.load()
    cmp = cloning_comparison(s, d)
    out = cmp.pop("outputs")
    tables.append(cmp)
    dest = placed_mask(s, d)
    box = (300, 512, 30, 260)
    marked = draw_outline(d["target"], dest, OUTLINE, 2)
    marked = draw_outline(marked, d["source_mask"], OUTLINE_2, 2)
    save("membrane/input.jpg", marked, box)
    save("membrane/membrane.jpg", lib.membrane_fill(d["target"], dest).image, box)
    save("membrane/naive.jpg", out["Cut and paste"], box)
    save("membrane/poisson.jpg", out["Poisson (ours)"], box)
    return tables


def fig_mixing(scenes) -> None:
    s = scenes["wall_writing"]
    d = s.load()
    src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
    box = (165, 335, 70, 430)
    save("wall/source.jpg", draw_outline(src, mask, OUTLINE, 2))
    save("wall/target.jpg", dst, box)
    save("wall/naive.jpg", lib.naive_paste(src, dst, mask, off), box)
    save("wall/seamless.jpg", lib.seamless_clone(src, dst, mask, off).image, box)
    save("wall/averaged.jpg", lib.blended_clone(src, dst, mask, off, weight=0.5).image, box)
    save("wall/mixed.jpg", lib.mixed_clone(src, dst, mask, off).image, box)
    save("wall/opencv_mixed.jpg", lib.opencv_seamless_clone(src, dst, mask, off, "mixed"), box)

    # the same comparison on the inputs of the paper's Fig. 6
    s = scenes["paper_fig6"]
    d = s.load()
    src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
    save("paper_fig6/source.jpg", draw_outline(src, mask, OUTLINE, 2))
    save("paper_fig6/target.jpg", dst)
    save("paper_fig6/naive.jpg", lib.naive_paste(src, dst, mask, off))
    save("paper_fig6/seamless.jpg", lib.seamless_clone(src, dst, mask, off).image)
    save("paper_fig6/averaged.jpg", lib.blended_clone(src, dst, mask, off, weight=0.5).image)
    save("paper_fig6/mixed.jpg", lib.mixed_clone(src, dst, mask, off).image)

    s = scenes["galaxy_tower"]
    d = s.load()
    src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
    box = (55, 255, 350, 545)
    save("tower/naive.jpg", lib.naive_paste(src, dst, mask, off), box)
    save("tower/seamless.jpg", lib.seamless_clone(src, dst, mask, off).image, box)
    save("tower/mixed.jpg", lib.mixed_clone(src, dst, mask, off).image, box)


#: soft mixed cloning: (label, keyword arguments of lib.mixed_clone); k = 0 is the average
SOFT_VARIANTS = [("hard", {}), ("k4", {"soft": True, "soft_sharpness": 4.0}),
                 ("k2", {"soft": True, "soft_sharpness": 2.0}),
                 ("k1", {"soft": True, "soft_sharpness": 1.0}),
                 ("k0", {"soft": True, "soft_sharpness": 0.0})]


def _detail(image: np.ndarray, mask: np.ndarray) -> float:
    """Mean ``|Laplacian|`` of the luminance inside ``mask``: how much texture is kept."""
    lum = lib.luminance(lib.image.as_float(image))
    return float(np.abs(cv2.Laplacian(lum, cv2.CV_64F))[mask].mean())


def soft_mixing(scenes) -> list[dict]:
    """Hard (eq. 13) against magnitude-weighted mixed gradients, with Poisson solves.

    For each mixing scene: RMS to the hard choice inside Ω, the detail kept,
    the share of edges whose two magnitudes are within a factor 2 (where the
    hard choice is a close call), and the times.  Saves 4x zooms of the hard
    and k = 1 results: on the wall where they differ most, on the glass over
    the flutes, where the difference is easiest to see.
    """
    rows = []
    # folder and fixed crop centre (y, x) in destination pixels; None: where they differ most
    zooms = {"wall_writing": ("wall", None), "glass_gravel": ("glass", (302, 226))}
    for key in ("wall_writing", "galaxy_tower", "glass_gravel"):
        s = scenes[key]
        d = s.load()
        src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
        roi, g, omega = lib.align_source(src, mask, dst.shape, off)
        f = lib.image.as_float(dst[roi])
        df, dg = gradient(f), gradient(lib.image.as_float(g))
        inner = omega[:, :-1] & omega[:, 1:]
        ma, mb = np.abs(df.vx[inner]), np.abs(dg.vx[inner])
        strong = np.maximum(ma, mb) > 2.0
        close = strong & (np.maximum(ma, mb) < 2.0 * np.minimum(ma, mb))
        full = placed_mask(s, d)
        row = {"key": key, "title": s.title, "unknowns": int(omega.sum()),
               "close_calls": float(close.sum() / max(strong.sum(), 1)), "variants": {}}
        images = {}
        for name, kw in SOFT_VARIANTS:
            res, t = timed(lambda kw=kw: lib.mixed_clone(src, dst, mask, off, **kw))
            images[name] = res.image
            row["variants"][name] = {"ms": t * 1e3, "detail": _detail(res.image, full),
                                     "guidance_ms": res.timings["guidance"] * 1e3}
        hard = lib.image.as_float(images["hard"])
        for name, img in images.items():
            diff = lib.image.as_float(img) - hard
            row["variants"][name]["rms"] = float(np.sqrt(np.mean(diff[full] ** 2)))
        if key in zooms:
            folder, centre = zooms[key]
            if centre is None:
                diff = np.abs(lib.image.as_float(images["k1"]) - hard).sum(axis=-1)
                centre = np.unravel_index(np.argmax(cv2.blur(diff, (40, 40))), diff.shape)
            y, x = centre
            y = int(np.clip(y, 25, dst.shape[0] - 25))
            x = int(np.clip(x, 40, dst.shape[1] - 40))
            for name in ("hard", "k1"):
                crop = lib.to_uint8(images[name])[y - 25:y + 25, x - 40:x + 40]
                save(f"{folder}/zoom_{name}.png", np.kron(crop, np.ones((4, 4, 1), np.uint8)))
        rows.append(row)
        v = row["variants"]
        print(f"  soft mixing {key:13s} close calls {row['close_calls']:.0%}  " + "  ".join(
            f"{n}: rms {v[n]['rms']:.2f} detail {v[n]['detail']:.2f}" for n, _ in SOFT_VARIANTS))
    return rows


def dst_rectangles(scenes) -> list[dict]:
    """The DST solver against sparse LU and MG-CG on the rectangular selections.

    Mixed cloning of the two handwriting scenes, whose loose selections are
    rectangles away from the image border.  For each solver: the time of the
    solve stage and of the whole pipeline, the relative residual and the largest
    difference of the 8-bit result from sparse LU.
    """
    rows = []
    for key in ("wall_writing", "paper_fig6"):
        s = scenes[key]
        d = s.load()
        src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
        row = {"key": key, "title": s.title, "solvers": {}}
        reference = None
        for method in ("direct", "mgcg", "dst"):
            res, t = timed(lambda m=method: lib.mixed_clone(src, dst, mask, off, solver=m))
            if reference is None:
                reference = res.image
            row["unknowns"] = res.n_unknowns
            row["solvers"][method] = {
                "total_ms": t * 1e3, "solve_ms": res.timings["solve"] * 1e3,
                "residual": res.solve_info.residual,
                "max_abs_diff_vs_direct": int(np.abs(res.image.astype(int)
                                                     - reference.astype(int)).max())}
        rows.append(row)
        v = row["solvers"]
        print(f"  DST {key:13s} |Ω| = {row['unknowns']}  " + "  ".join(
            f"{m}: solve {v[m]['solve_ms']:.1f} ms, diff {v[m]['max_abs_diff_vs_direct']}"
            for m in v))
    return rows


def fig_glass(scenes) -> None:
    """A transparent object: the glass of water on gravel, and on two other textures."""
    s = scenes["glass_gravel"]
    d = s.load()
    src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
    save("glass/source.jpg", draw_outline(src, mask, OUTLINE, 2), (340, 620, 220, 480))
    box = (170, 430, 136, 376)
    save("glass/naive.jpg", lib.naive_paste(src, dst, mask, off), box)
    save("glass/seamless.jpg", lib.seamless_clone(src, dst, mask, off).image, box)
    save("glass/mixed.jpg", lib.mixed_clone(src, dst, mask, off).image, box)
    save("glass/soft.jpg", lib.mixed_clone(src, dst, mask, off, soft=True).image, box)
    save("glass/mvc.jpg", lib.mixed_clone(src, dst, mask, off, solver="mvc").image, box)
    for name in ("brick", "grass"):
        other = lib.load_image(SAMPLES / f"{name}.png")
        save(f"glass/soft_{name}.jpg",
             lib.mixed_clone(src, other, mask, off, soft=True).image, box)


def fig_monochrome(scenes) -> dict:
    """Colour vs monochrome transfer; the chroma shift is the mean CIELAB
    distance in (a*, b*) between the result and the destination inside Ω."""
    shifts = {}
    for key, box, folder in (("emblem_shoulder", (225, 375, 0, 180), "monochrome"),
                             ("fur_suit", (215, 395, 20, 260), "monochrome_fur")):
        s = scenes[key]
        d = s.load()
        src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
        colour = lib.seamless_clone(src, dst, mask, off).image
        mono = lib.monochrome_transfer(src, dst, mask, off).image
        marked = draw_outline(src, mask, OUTLINE, 2)
        if src is dst or key == "emblem_shoulder":
            marked = draw_outline(marked, placed_mask(s, d), OUTLINE_2, 2)
        save(f"{folder}/source.jpg", marked)
        save(f"{folder}/naive.jpg", lib.naive_paste(src, dst, mask, off), box)
        save(f"{folder}/colour.jpg", colour, box)
        save(f"{folder}/mono.jpg", mono, box)
        full = placed_mask(s, d)
        lab_dst = cv2.cvtColor(dst, cv2.COLOR_RGB2LAB).astype(float)

        def chroma_shift(img, full=full, lab_dst=lab_dst):
            diff = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(float)[..., 1:] - lab_dst[..., 1:]
            return float(np.sqrt((diff**2).sum(-1))[full].mean())

        shifts[key] = {"colour": chroma_shift(colour), "monochrome": chroma_shift(mono)}
    write_json("monochrome.json", shifts)
    return shifts


# --------------------------------------------------------------------------- selection editing


def fig_selection_editing(scenes) -> dict:
    info = {}
    s = scenes["flatten_face"]
    d = s.load()
    img, mask = d["target"], d["target_mask"]
    box = (20, 210, 140, 310)
    res = lib.texture_flatten(img, mask, **s.params)
    edges = np.zeros(img.shape[:2], bool)
    edges[res.roi] = res.extra["edges"] & res.mask
    edge_img = np.full(img.shape, 255, np.uint8)
    edge_img[edges] = (20, 20, 20)
    edge_img = draw_outline(edge_img, mask, OUTLINE, 1)
    save("flatten/input.jpg", draw_outline(img, mask, OUTLINE, 2), box)
    save("flatten/edges.png", edge_img, box)
    save("flatten/poisson.jpg", res.image, box)
    save("flatten/strong.jpg", lib.texture_flatten(img, mask, low_threshold=60,
                                                    high_threshold=150).image, box)
    save("flatten/opencv.jpg", lib.opencv_texture_flattening(img, mask), box)
    info["flatten_edge_fraction"] = float(edges[mask].mean())

    for key, box in (("helmet_glare", (378, 502, 298, 428)), ("spoon_glare", (228, 342, 308, 424))):
        s = scenes[key]
        d = s.load()
        img, mask = d["target"], d["target_mask"]
        res = lib.illumination_change(img, mask, **s.params)
        save(f"illumination/{key}_input.jpg", draw_outline(img, mask, OUTLINE, 1), box)
        save(f"illumination/{key}_poisson.jpg", res.image, box)
        save(f"illumination/{key}_opencv.jpg", lib.opencv_illumination_change(img, mask), box)
        info[f"{key}_alpha"] = [float(a) for a in res.extra["alpha"]]

    s = scenes["red_rocket"]
    d = s.load()
    img, mask = d["target"], d["target_mask"]
    box = (95, 365, 245, 405)
    p = s.params
    save("color/input.jpg", draw_outline(img, mask, OUTLINE, 2), box)
    save("color/red.jpg", lib.color_change(img, mask, (p["red"], p["green"], p["blue"])).image, box)
    save("color/blue.jpg", lib.color_change(img, mask, (0.5, 0.9, 1.7)).image, box)
    save("color/opencv.jpg", lib.opencv_color_change(img, mask, (p["red"], p["green"], p["blue"])), box)
    # the same recolouring fails on the suit, whose selection boundary lies on the suit itself
    ast = lib.load_image(ROOT / "samples" / "astronaut.png")
    suit = lib.polygon_mask(ast.shape, [(30, 240), (120, 195), (170, 240), (250, 290), (300, 250),
                                        (350, 300), (370, 420), (330, 512), (20, 512), (10, 400)])
    save("color/suit_input.jpg", draw_outline(ast, suit, OUTLINE, 2))
    save("color/suit_poisson.jpg", lib.color_change(ast, suit, (0.45, 0.8, 1.6)).image)
    save("color/suit_direct.jpg", np.where(suit[..., None], np.clip(ast * np.array([0.45, 0.8, 1.6]), 0, 255), ast))

    for key in ("cat_eyes", "coffee_cup"):
        s = scenes[key]
        d = s.load()
        res = lib.decolorize_background(d["target"], d["target_mask"])
        save(f"decolorize/{key}_input.jpg", draw_outline(d["target"], d["target_mask"], OUTLINE, 2))
        save(f"decolorize/{key}.jpg", res.image)
        naive = np.where(d["target_mask"][..., None], d["target"],
                         lib.image.gray3(d["target"]))
        save(f"decolorize/{key}_naive.jpg", naive)

    for key in ("tile_fur", "tile_wood"):
        s = scenes[key]
        d = s.load()
        img, mask = d["target"], d["target_mask"]
        ys, xs = np.nonzero(mask)
        rect = (int(ys.min()), int(xs.min()), int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1)
        y, x, h, w = rect
        n = s.params.get("repeat", 3)
        tile = lib.seamless_tile(img, rect).image
        save(f"tiling/{key}_naive.jpg", lib.tile_image(img[y:y + h, x:x + w], n, n))
        save(f"tiling/{key}_poisson.jpg", lib.tile_image(tile, n, n))
        save(f"tiling/{key}_input.jpg", draw_outline(img, mask, OUTLINE, 2))
    return info


def fig_limitation(scenes) -> None:
    s = scenes["rocket_in_space"]
    d = s.load()
    src, dst, mask, off = d["source"], d["target"], d["source_mask"], s.offset
    box = (285, 555, 410, 590)
    save("limitation/naive.jpg", lib.naive_paste(src, dst, mask, off), box)
    save("limitation/seamless.jpg", lib.seamless_clone(src, dst, mask, off).image, box)
    save("limitation/mixed.jpg", lib.mixed_clone(src, dst, mask, off).image, box)


def fig_correction_plot() -> None:
    """Render the correction membrane f~ = f - g with a diverging colour map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from .plotting import COLORS, setup

    setup()
    corr = np.load(FIGURES / "insertion" / "correction.npy")
    cmap = LinearSegmentedColormap.from_list(
        "div", [COLORS["blue"], COLORS["neutral"], COLORS["red"]])
    cmap.set_bad(alpha=0)
    lim = np.nanmax(np.abs(corr))
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    im = ax.imshow(corr, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    ax.set_axis_off()
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("f̃ = f − g (luminance)")
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "insertion" / "correction.svg")
    plt.close(fig)


def main() -> None:
    write_presets()
    scenes = load_scenes()
    fig_teaser(scenes)
    tables = [fig_insertion(scenes)]
    tables += fig_concealment(scenes)
    write_json("cloning_quality.json", tables)
    fig_mixing(scenes)
    write_json("soft_mixing.json", soft_mixing(scenes))
    write_json("dst.json", dst_rectangles(scenes))
    fig_glass(scenes)
    mono = fig_monochrome(scenes)
    info = fig_selection_editing(scenes)
    fig_limitation(scenes)
    fig_correction_plot()
    write_json("figures_info.json", {**info, "monochrome_chroma_shift": mono})
    for t in tables:
        print(f"\n{t['title']}  (|Ω| = {t['unknowns']})")
        for r in t["rows"]:
            ps = "" if r["psnr_vs_ours"] is None else f"  PSNR vs ours {r['psnr_vs_ours']:.1f} dB"
            print(f"  {r['method']:22s} seam {r['seam']:6.2f}  in {r['interior']:5.2f}  "
                  f"out {r['exterior']:5.2f}  band {r['total']:5.2f}  "
                  f"lap(in/ring/out) {r['laplacian']['inside']:5.2f}/{r['laplacian']['ring']:5.2f}/"
                  f"{r['laplacian']['outside']:5.2f}  {r['ms']:6.1f} ms{ps}")
    print("\nmonochrome chroma shift (ΔE ab, mean over Ω):", mono)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
