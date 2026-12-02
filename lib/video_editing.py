"""Seamless cloning of a tracked subject from one video into another.

Each frame is composited with one of the image methods (:data:`BLENDS`).
Cloning every frame independently produces seams-free frames, but the
correction ``c_t = f_t - g_t`` (the membrane added to the source) depends on
the boundary of every frame separately, so camera noise, exposure changes
and jitter of the selection make the inserted subject flicker.  The
:data:`TEMPORAL` strategies make the correction coherent over time:

``average``
    Farbman et al. 2009, section 5.1: the membrane of a frame is a weighted
    average of the membranes of the last ``history`` frames (weights
    ``dt^-decay``), with the older membranes faded out near the boundary so
    that the result still meets the destination exactly there.
``regularized``
    A temporal prior on the correction, solved causally frame by frame::

        min_f  sum_<p,q> (f_p - f_q - v_pq)^2 + lam * sum_p (c_t(p) - W c_{t-1}(p))^2

    i.e. the screened system ``(A + lam I) f = b + lam (g + W c_{t-1})`` with
    the usual Dirichlet boundary, ``W`` warping along the subject's motion.
``spatiotemporal``
    The 3D (space-time) Poisson problem of Wang et al. (2004/2007): the energy
    above summed over all frames with temporal links to both neighbours, so
    the whole clip is solved jointly (offline).  It is solved by block
    Gauss-Seidel sweeps over time; each block is an exact 2D screened solve.
``blind``
    Bonneel et al. 2015, "Blind video temporal consistency": a post-process for
    any per-frame method.  Around the subject the output ``O_t`` minimises
    ``|grad O - grad P_t|^2 + w |O - W O_{t-1}|^2`` where ``P_t`` is the
    per-frame result and ``W`` warps with the optical flow of the
    cut-and-paste video.  Solved exactly with a sine transform.

Temporal correspondence follows the tracked motion of the subject
(:class:`lib.tracking.Track`) composed with the per-frame placement offsets.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from scipy import fft

from . import baselines
from .editing import align_source, guided_interpolation
from .guidance import import_gradients, mixed_gradients, mixed_potential, soft_mixed_gradients
from .image import as_float, gray3, to_uint8
from .metrics import band_energy, composite_field
from .solvers import FactorCache
from .timing import StageTimer
from .tracking import Track
from .video import Clip, check_cancel

BLENDS = {
    "poisson": "Poisson (solve the system)",
    "mvc": "Mean-value coordinates",
    "opencv": "OpenCV seamlessClone",
    "pyramid": "Laplacian pyramid (multiband)",
    "feather": "Feathering",
    "naive": "Cut and paste",
}
MODES = {"seamless": "Seamless", "mixed": "Mixed gradients", "monochrome": "Monochrome transfer"}
TEMPORAL = {
    "none": "None (frame by frame)",
    "average": "Membrane averaging (Farbman et al.)",
    "regularized": "Temporal prior on the correction",
    "spatiotemporal": "Spatio-temporal Poisson (Wang et al.)",
    "blind": "Blind temporal consistency (Bonneel et al.)",
}
MEMBRANE_BLENDS = {"poisson", "mvc"}

Progress = Callable[[int, int, str], None]


def supported_modes(blend: str) -> list[str]:
    """Editing modes available for a blending method."""
    if blend == "poisson" or blend == "opencv":
        return ["seamless", "mixed", "monochrome"]
    if blend == "mvc":  # mixed: MVC clones a blended potential (lib.guidance.mixed_potential)
        return ["seamless", "mixed", "monochrome"]
    return ["seamless"]


def supported_temporal(blend: str) -> list[str]:
    """Temporal strategies available for a blending method."""
    if blend == "poisson":
        return list(TEMPORAL)
    if blend == "mvc":
        return ["none", "average", "blind"]
    return ["none", "blind"]


@dataclass
class VideoSettings:
    """Choices of a video compositing run (see the module docstring)."""

    blend: str = "poisson"
    mode: str = "seamless"
    solver: str = "direct"
    temporal: str = "none"
    history: int = 8
    decay: float = 0.75
    falloff: float = 8.0
    lam: float = 0.5
    sweeps: int = 3
    blind_weight: float = 0.2
    blind_margin: int = 12
    feather_radius: float = 6.0
    pyramid_levels: int = 5
    suppress: bool = False
    kappa: float = 3.0
    mixed_sharpness: float = 2.0  # MVC mixed: see lib.guidance.mixed_potential
    mixed_sigma: float = 2.0
    mixed_detail_sigma: float = 8.0
    mixed_soft: bool = False  # Poisson mixed: weighted instead of hard choice
    mixed_soft_sharpness: float = 1.0
    metrics: bool = True

    def validate(self) -> None:
        """Raise ``ValueError`` for combinations that do not make sense."""
        if self.blend not in BLENDS:
            raise ValueError(f"unknown blending method {self.blend!r}")
        if self.mode not in supported_modes(self.blend):
            raise ValueError(f"{BLENDS[self.blend]} does not support the {self.mode} mode")
        if self.temporal not in supported_temporal(self.blend):
            raise ValueError(f"{TEMPORAL[self.temporal]} is not available for "
                             f"{BLENDS[self.blend]}")


@dataclass
class VideoResult:
    """Composited frames with timings and quality statistics."""

    frames: list[np.ndarray]
    stats: dict[str, Any] = field(default_factory=dict)
    frame_ms: list[float] = field(default_factory=list)
    stages: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- geometry


def _translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


@dataclass
class _Frame:
    """What a frame needs to be composited and linked to its neighbours."""

    t: int
    roi: tuple[slice, slice]
    omega: np.ndarray
    offset: tuple[int, int]

    @property
    def origin(self) -> tuple[int, int]:
        """``(x, y)`` of the ROI's top-left corner in the target frame."""
        return self.roi[1].start, self.roi[0].start

    @property
    def shape(self) -> tuple[int, int]:
        """ROI size ``(h, w)``."""
        return self.omega.shape


class _Context:
    """Shared state of one compositing run."""

    def __init__(self, source: Clip, target: Clip, track: Track,
                 offsets: Sequence[tuple[int, int]], settings: VideoSettings) -> None:
        self.source, self.target, self.track = source, target, track
        self.offsets = [tuple(int(v) for v in o) for o in offsets]
        self.s = settings
        self.n = len(self.offsets)
        self.cache = FactorCache(maxsize=8)
        self.timer = StageTimer()
        self._potentials: dict[tuple, np.ndarray] = {}  # MVC mixed: g' per frame

    def mask(self, t: int) -> np.ndarray:
        return self.track.masks[min(t, self.track.n - 1)]

    def frame_info(self, t: int) -> _Frame | None:
        try:
            roi, _, omega = align_source(self.source.frame(t), self.mask(t),
                                         self.target.frame(t).shape, self.offsets[t])
        except ValueError:  # the subject is outside the destination in this frame
            return None
        return _Frame(t, roi, omega, self.offsets[t])

    def inputs(self, fr: _Frame) -> tuple[np.ndarray, np.ndarray]:
        """Source ``g`` and destination ``f*`` on the ROI of a frame (float).

        For MVC in mixed mode ``g`` is the blended potential ``g'`` of
        :func:`lib.guidance.mixed_potential`, so every correction ``f - g``
        (membrane averaging, blind pass, metrics) is relative to what MVC clones.
        """
        _, g, _ = align_source(self.source.frame(fr.t), self.mask(fr.t),
                               self.target.frame(fr.t).shape, fr.offset)
        g = as_float(g)
        f_star = as_float(self.target.frame(fr.t)[fr.roi])
        if g.shape[2] != f_star.shape[2]:
            g = np.repeat(g[..., :1], f_star.shape[2], axis=2)
        if self.s.mode == "monochrome":
            g = gray3(g)
        if self.s.mode == "mixed" and self.s.blend == "mvc":
            key = (fr.t, *fr.origin, *fr.shape, *fr.offset)  # slices are unhashable < 3.12
            if key not in self._potentials:
                with self.timer.stage("guidance"):
                    self._potentials[key] = mixed_potential(
                        f_star, g, sharpness=self.s.mixed_sharpness, sigma=self.s.mixed_sigma,
                        detail_sigma=self.s.mixed_detail_sigma)
            g = self._potentials[key]
        return g, f_star

    def map_between(self, t: int, s: int) -> np.ndarray:
        """Target coordinates at frame ``t`` -> target coordinates at frame ``s``."""
        dy_t, dx_t = self.offsets[t]
        dy_s, dx_s = self.offsets[s]
        tt, ts = min(t, self.track.n - 1), min(s, self.track.n - 1)
        return (_translation(dx_s, dy_s) @ self.track.between(tt, ts)
                @ _translation(-dx_t, -dy_t))

    def warp(self, values: np.ndarray, valid: np.ndarray, src: _Frame,
             dst: _Frame) -> tuple[np.ndarray, np.ndarray]:
        """Resample an ROI array of frame ``src`` onto the ROI grid of frame ``dst``."""
        ox_s, oy_s = src.origin
        ox_d, oy_d = dst.origin
        m = _translation(-ox_s, -oy_s) @ self.map_between(dst.t, src.t) @ _translation(ox_d, oy_d)
        h, w = dst.shape
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        out = cv2.warpAffine(values.astype(np.float32), m[:2], (w, h), flags=flags)
        if out.ndim == 2:
            out = out[..., None]
        ok = cv2.warpAffine(valid.astype(np.float32), m[:2], (w, h), flags=flags) > 0.999
        return out.astype(np.float64), ok


def _support(omega: np.ndarray) -> np.ndarray:
    """Omega plus its boundary ring (where the correction is defined)."""
    from .domain import boundary_of

    return omega | boundary_of(omega)


# --------------------------------------------------------------------------- one frame


def _membrane_solve(ctx: _Context, fr: _Frame, g: np.ndarray, f_star: np.ndarray,
                    prior=None) -> tuple[np.ndarray, Any]:
    s = ctx.s
    if s.mode == "mixed" and s.blend != "mvc":
        if s.mixed_soft:
            field_ = soft_mixed_gradients(f_star, g, sharpness=s.mixed_soft_sharpness)
        else:
            field_ = mixed_gradients(f_star, g)
        source = None
    else:
        field_, source = import_gradients(g), g
    solver = "mvc" if s.blend == "mvc" else s.solver
    options: dict[str, Any] = {"cache": ctx.cache}
    if s.blend == "mvc" and s.suppress:
        options.update(suppress="auto", kappa=s.kappa)
    values, info, _ = guided_interpolation(f_star, fr.omega, field_, solver=solver,
                                           solver_options=options, x0=g, timer=ctx.timer,
                                           source=source, prior=prior)
    return values, info


def _inside(mask: np.ndarray, offset, target_shape, margin: int = 2) -> np.ndarray:
    """The part of a source selection that lands at least ``margin`` px inside the target."""
    dy, dx = offset
    h, w = target_shape[:2]
    ys, xs = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    keep = ((ys + dy >= margin) & (ys + dy < h - margin)
            & (xs + dx >= margin) & (xs + dx < w - margin))
    clipped = mask & keep
    if not clipped.any():
        raise ValueError("the subject lies outside the destination in this frame")
    return clipped


def _baseline_frame(ctx: _Context, t: int) -> np.ndarray:
    s = ctx.s
    src, dst, mask, off = ctx.source.frame(t), ctx.target.frame(t), ctx.mask(t), ctx.offsets[t]
    if s.mode == "monochrome":
        src = to_uint8(gray3(src))
    if s.blend == "opencv":
        mode = {"seamless": "normal", "mixed": "mixed", "monochrome": "monochrome"}[s.mode]
        return baselines.opencv_seamless_clone(src, dst, _inside(mask, off, dst.shape), off, mode)
    if s.blend == "pyramid":
        return baselines.pyramid_blend(src, dst, mask, off, levels=s.pyramid_levels)
    if s.blend == "feather":
        return baselines.feathered_paste(src, dst, mask, off, radius=s.feather_radius)
    return baselines.naive_paste(src, dst, mask, off)


def composite_frame(source: Clip, target: Clip, track: Track,
                    offsets: Sequence[tuple[int, int]], t: int, settings: VideoSettings,
                    cache: FactorCache | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Composite a single frame without temporal coherence (used for previews)."""
    settings.validate()
    ctx = _Context(source, target, track, offsets, settings)
    if cache is not None:
        ctx.cache = cache
    start = time.perf_counter()
    info: dict[str, Any] = {}
    if settings.blend in MEMBRANE_BLENDS:
        fr = ctx.frame_info(t)
        if fr is None:
            raise ValueError("the subject lies outside the destination in this frame")
        g, f_star = ctx.inputs(fr)
        values, sinfo = _membrane_solve(ctx, fr, g, f_star)
        out = target.frame(t).copy()
        out[fr.roi] = to_uint8(values)
        info.update(unknowns=int(fr.omega.sum()), cached=sinfo.cached, solver=sinfo.method)
    else:
        out = _baseline_frame(ctx, t)
    info["ms"] = (time.perf_counter() - start) * 1e3
    info["stages"] = ctx.timer.as_dict()
    return out, info


# --------------------------------------------------------------------------- temporal strategies


def _boundary_falloff(omega: np.ndarray, falloff: float) -> np.ndarray:
    """0 at the boundary, rising to 1 inside: how much older membranes may count.

    Farbman et al. reduce the weight of older membranes near the boundary "by
    a factor 2^-d" (d: normalised distance); we use ``1 - 2^(-falloff * d)``
    so that the membrane still interpolates the current boundary exactly.
    """
    dist = cv2.distanceTransform(omega.astype(np.uint8), cv2.DIST_L2, 5)
    d = dist / max(float(dist.max()), 1.0)
    return 1.0 - np.power(2.0, -falloff * d)


def _run_spatial(ctx: _Context, progress, cancel, offset_steps: int, total: int):
    """Per-frame membranes (possibly with membrane averaging or the causal prior)."""
    s = ctx.s
    frames: list[_Frame | None] = []
    corrections: list[np.ndarray | None] = []
    history: deque = deque(maxlen=max(1, s.history))
    previous = None  # (frame, correction, support) for the causal prior
    for t in range(ctx.n):
        check_cancel(cancel)
        fr = ctx.frame_info(t)
        frames.append(fr)
        if fr is None:
            corrections.append(None)
            previous = None
            continue
        g, f_star = ctx.inputs(fr)
        support = _support(fr.omega)
        prior = None
        if s.temporal == "regularized" and previous is not None:
            pf, pc, ps = previous
            wc, ok = ctx.warp(pc, ps, pf, fr)
            weights = np.where(ok & fr.omega, s.lam, 0.0)
            prior = (weights, g + wc)
        values, _ = _membrane_solve(ctx, fr, g, f_star, prior)
        corr = (values - g).astype(np.float32)
        if s.temporal == "average":
            raw = corr
            fall = _boundary_falloff(fr.omega, s.falloff)
            num = raw.astype(np.float64)
            den = np.ones(fr.shape)
            for hf, hc, hs in history:
                wc, ok = ctx.warp(hc, hs, hf, fr)
                wgt = (t - hf.t) ** (-s.decay) * fall * ok
                num += wgt[..., None] * wc
                den += wgt
            avg = num / den[..., None]
            corr = np.where(fr.omega[..., None], avg, raw).astype(np.float32)
            history.append((fr, raw, support))
        corrections.append(corr)
        previous = (fr, corr, support)
        if progress:
            progress(offset_steps + t + 1, total, f"compositing frame {t + 1}/{ctx.n}")
    return frames, corrections


def _spatiotemporal(ctx: _Context, frames, corrections, progress, cancel, done: int, total: int):
    """Block Gauss-Seidel sweeps over time for the space-time Poisson energy."""
    s = ctx.s
    supports = [None if f is None else _support(f.omega) for f in frames]
    sizes = [int(f.omega.sum()) for f in frames if f is not None]
    avg = max(1.0, float(np.mean(sizes))) if sizes else 1.0
    ctx.cache = FactorCache(maxsize=int(max(4, min(ctx.n, 2.0e8 / (avg * 150.0)))))
    for sweep in range(s.sweeps):
        order = range(ctx.n) if sweep % 2 == 0 else range(ctx.n - 1, -1, -1)
        for t in order:
            check_cancel(cancel)
            fr = frames[t]
            if fr is None:
                continue
            g, f_star = ctx.inputs(fr)
            weights = np.zeros(fr.shape)
            target_sum = np.zeros(g.shape)
            for nb in (t - 1, t + 1):
                if 0 <= nb < ctx.n and frames[nb] is not None:
                    wc, ok = ctx.warp(corrections[nb], supports[nb], frames[nb], fr)
                    w = s.lam * (ok & fr.omega)
                    weights += w
                    target_sum += w[..., None] * (g + wc)
            prior = None
            if weights.any():
                prior = (weights, target_sum / np.maximum(weights, 1e-12)[..., None])
            values, _ = _membrane_solve(ctx, fr, g, f_star, prior)
            corrections[t] = (values - g).astype(np.float32)
            done += 1
            if progress:
                progress(done, total, f"space-time sweep {sweep + 1}/{s.sweeps}")
    return corrections, done


def _screened_dst(rhs: np.ndarray, weight: float) -> np.ndarray:
    """Solve ``(-Laplace + weight) e = rhs`` on a rectangle with ``e = 0`` around it."""
    h, w = rhs.shape[:2]
    ly = 2.0 - 2.0 * np.cos(np.pi * np.arange(1, h + 1) / (h + 1))
    lx = 2.0 - 2.0 * np.cos(np.pi * np.arange(1, w + 1) / (w + 1))
    spec = fft.dstn(rhs, type=1, axes=(0, 1), norm="ortho")
    spec /= (ly[:, None] + lx[None, :] + weight)[..., None]
    return fft.idstn(spec, type=1, axes=(0, 1), norm="ortho")


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2GRAY)


_FLOW = (None, 0.5, 4, 15, 3, 5, 1.1, 0)


def _flows(a: np.ndarray, b: np.ndarray):
    """Backward flow ``b -> a`` and the forward-backward consistency mask (at ``b``)."""
    ga, gb = _gray(a), _gray(b)
    back = cv2.calcOpticalFlowFarneback(gb, ga, *_FLOW)
    fwd = cv2.calcOpticalFlowFarneback(ga, gb, *_FLOW)
    h, w = ga.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = gx + back[..., 0], gy + back[..., 1]
    fwd_at = cv2.remap(fwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err = np.hypot(back[..., 0] + fwd_at[..., 0], back[..., 1] + fwd_at[..., 1])
    inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return (mx, my), inside & (err < 1.0)


def _region(fr: _Frame, margin: int, shape) -> tuple[slice, slice]:
    h, w = shape[:2]
    return (slice(max(fr.roi[0].start - margin, 0), min(fr.roi[0].stop + margin, h)),
            slice(max(fr.roi[1].start - margin, 0), min(fr.roi[1].stop + margin, w)))


def _blind(ctx: _Context, frames, processed, naive, progress, cancel, done, total):
    """Bonneel et al. 2015 restricted to a rectangle around the subject."""
    s = ctx.s
    out = [p.copy() for p in processed]
    for t in range(1, ctx.n):
        check_cancel(cancel)
        fr = frames[t]
        if fr is None or frames[t - 1] is None:
            continue
        ry, rx = _region(fr, s.blind_margin, out[t].shape)
        if ry.stop - ry.start < 3 or rx.stop - rx.start < 3:
            continue
        (mx, my), ok = _flows(naive[t - 1][ry, rx], naive[t][ry, rx])
        prev = cv2.remap(out[t - 1][ry, rx].astype(np.float32), mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        p = as_float(processed[t][ry, rx])
        diff = np.where(ok[..., None], prev - p, 0.0)
        e = _screened_dst(s.blind_weight * diff[1:-1, 1:-1], s.blind_weight)
        res = p.copy()
        res[1:-1, 1:-1] += e
        out[t][ry, rx] = to_uint8(res)
        done += 1
        if progress:
            progress(done, total, f"temporal consistency {t + 1}/{ctx.n}")
    return out, done


# --------------------------------------------------------------------------- metrics


def video_metrics(ctx: _Context, frames, outputs, naive) -> dict[str, float]:
    """Correction flicker, temporal warping error (Lai et al. 2018) and seam error."""
    flicker, warp_err, seam = [], [], []
    series: dict[str, list] = {"flicker": [], "warp_error": []}
    prev = None
    for t in range(ctx.n):
        fr = frames[t]
        if fr is None:
            prev = None
            continue
        g, f_star = ctx.inputs(fr)
        out = as_float(outputs[t][fr.roi])
        corr = out - g
        support = _support(fr.omega)
        seam.append(band_energy(out, fr.omega, composite_field(g, f_star, fr.omega),
                                band=2).seam)
        if prev is not None:
            pf, pc, ps = prev
            wc, ok = ctx.warp(pc, ps, pf, fr)
            sel = ok & fr.omega
            if sel.any():
                flicker.append(float(np.sqrt(np.mean((corr[sel] - wc[sel]) ** 2))))
                series["flicker"].append((t, flicker[-1]))
            ry, rx = _region(fr, ctx.s.blind_margin, outputs[t].shape)
            (mx, my), okf = _flows(naive[t - 1][ry, rx], naive[t][ry, rx])
            warped = cv2.remap(as_float(outputs[t - 1][ry, rx]).astype(np.float32), mx, my,
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d = as_float(outputs[t][ry, rx]) - warped
            if okf.any():
                warp_err.append(float(np.sqrt(np.mean(d[okf] ** 2))))
                series["warp_error"].append((t, warp_err[-1]))
        prev = (fr, corr.astype(np.float32), support)

    def mean(v):
        return float(np.mean(v)) if v else float("nan")

    return {"flicker": mean(flicker), "warp_error": mean(warp_err), "seam": mean(seam),
            "series": series}


# --------------------------------------------------------------------------- driver


def composite_video(source: Clip, target: Clip, track: Track,
                    offsets: Sequence[tuple[int, int]], settings: VideoSettings,
                    progress: Progress | None = None, cancel=None) -> VideoResult:
    """Clone the tracked subject of ``source`` into every frame of ``target``.

    ``offsets[t] = (dy, dx)`` places the source frame ``t`` (with selection
    ``track.masks[t]``) in target frame ``t``; ``len(offsets)`` frames are made.
    """
    settings.validate()
    ctx = _Context(source, target, track, offsets, settings)
    n = ctx.n
    start = time.perf_counter()
    membrane = settings.blend in MEMBRANE_BLENDS
    total = n
    if settings.temporal == "spatiotemporal":
        total += n * settings.sweeps
    if settings.temporal == "blind":
        total += n
    fallbacks = 0
    frame_ms: list[float] = []
    if membrane:
        t0 = time.perf_counter()
        frames, corrections = _run_spatial(ctx, progress, cancel, 0, total)
        done = n
        if settings.temporal == "spatiotemporal":
            corrections, done = _spatiotemporal(ctx, frames, corrections, progress, cancel,
                                                done, total)
        outputs = []
        for t, fr in enumerate(frames):
            out = target.frame(t).copy()
            if fr is not None:  # f = g + c on Omega, the destination everywhere else
                g, _ = ctx.inputs(fr)
                roi_values = as_float(out[fr.roi])
                roi_values[fr.omega] = (g + corrections[t])[fr.omega]
                out[fr.roi] = to_uint8(roi_values)
            outputs.append(out)
        frame_ms = [(time.perf_counter() - t0) * 1e3 / max(n, 1)] * n
    else:
        frames = [ctx.frame_info(t) for t in range(n)]
        outputs = []
        done = 0
        for t in range(n):
            check_cancel(cancel)
            t0 = time.perf_counter()
            try:
                outputs.append(_baseline_frame(ctx, t))
            except ValueError:  # e.g. OpenCV needs the whole box inside the frame
                fallbacks += 1
                outputs.append(baselines.naive_paste(source.frame(t), target.frame(t),
                                                     ctx.mask(t), ctx.offsets[t]))
            frame_ms.append((time.perf_counter() - t0) * 1e3)
            done += 1
            if progress:
                progress(done, total, f"compositing frame {t + 1}/{n}")
    naive = None
    if settings.temporal == "blind" or settings.metrics:
        naive = []
        for t in range(n):
            try:
                naive.append(baselines.naive_paste(source.frame(t), target.frame(t),
                                                   ctx.mask(t), ctx.offsets[t]))
            except ValueError:
                naive.append(target.frame(t).copy())
    if settings.temporal == "blind":
        outputs, done = _blind(ctx, frames, outputs, naive, progress, cancel, done, total)
    elapsed = time.perf_counter() - start
    stats: dict[str, Any] = {
        "frames": n,
        "total_s": elapsed,
        "ms_per_frame": elapsed * 1e3 / max(n, 1),
        "unknowns": float(np.mean([f.omega.sum() for f in frames if f is not None] or [0])),
        "skipped": sum(f is None for f in frames),
        "fallbacks": fallbacks,
    }
    if settings.metrics:
        check_cancel(cancel)
        stats.update(video_metrics(ctx, frames, outputs, naive))
    return VideoResult(outputs, stats, frame_ms, ctx.timer.as_dict())
