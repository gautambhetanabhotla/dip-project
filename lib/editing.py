"""Poisson image editing operations (Pérez et al. 2003, §3 and §4).

Every operation follows the same pipeline, timed stage by stage:

1. **prepare**  - convert to float, align the source with the destination and
   crop everything to the region of interest (bounding box of Ω plus a one
   pixel margin, which contains ∂Ω);
2. **domain**   - number the unknowns of Ω and identify ∂Ω;
3. **guidance** - build the guidance field ``v`` for the chosen operation;
4. **assemble** - build the sparse system of eq. (7);
5. **solve**    - solve it for every colour channel;
6. **compose**  - write the solution back into the output image.

Cropping to the region of interest does not change the problem: eq. (7) only
involves pixels of Ω and their 4-neighbours.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse as sp

from . import guidance as gd
from . import mvc
from .domain import Domain, bounding_box
from .image import as_float, cast_like, gray3, luminance
from .solvers import SolveInfo, solve
from .system import laplacian_matrix, right_hand_side
from .timing import StageTimer

Offset = Sequence[int]  # (dy, dx): source pixel (y, x) lands on target pixel (y + dy, x + dx)


@dataclass
class EditResult:
    """Output of an editing operation.

    Attributes
    ----------
    image:
        The edited image (same dtype and rank as the input destination).
    roi:
        Slices of ``image`` that contain Ω and ∂Ω (everything else is untouched).
    mask:
        Ω on the ROI grid.
    values:
        Float solution on the ROI grid, ``(h, w, C)``, in the 0-255 range
        before clipping (pixels outside Ω hold the boundary data).
    timings:
        Seconds spent in each pipeline stage (see :mod:`lib.timing`).
    solve_info:
        Solver diagnostics.
    """

    image: np.ndarray
    roi: tuple[slice, slice]
    mask: np.ndarray
    values: np.ndarray
    timings: dict[str, float]
    solve_info: SolveInfo
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_unknowns(self) -> int:
        """Number of unknowns in Ω (the size of the linear system)."""
        return int(self.mask.sum())

    @property
    def total_time(self) -> float:
        """Total time spent in the pipeline (seconds)."""
        return sum(self.timings.values())

    @property
    def mask_full(self) -> np.ndarray:
        """Ω in the coordinates of :attr:`image`."""
        full = np.zeros(self.image.shape[:2], dtype=bool)
        full[self.roi] = self.mask
        return full


# --------------------------------------------------------------------------- alignment


def align_source(
    source: np.ndarray,
    mask: np.ndarray,
    target_shape: Sequence[int],
    offset: Offset = (0, 0),
    margin: int = 1,
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """Translate a selection of ``source`` into the frame of the destination.

    Parameters
    ----------
    source, mask:
        Source image ``g`` and the selection Ω, both in source coordinates.
    target_shape:
        Shape of the destination image.
    offset:
        ``(dy, dx)``; source pixel ``(y, x)`` is pasted at ``(y + dy, x + dx)``.
    margin:
        Margin added around the bounding box of the pasted selection (``1``
        is enough to contain ∂Ω).

    Returns
    -------
    roi:
        Slices of the destination covering the pasted selection plus margin.
    g:
        Source values on the ROI grid (edge-replicated outside the source).
    omega:
        Ω on the ROI grid (pixels falling outside the destination are dropped).
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != source.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match source {source.shape[:2]}")
    h, w = target_shape[:2]
    dy, dx = int(offset[0]), int(offset[1])
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("the selection is empty")
    ty, tx = ys + dy, xs + dx
    inside = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    if not inside.any():
        raise ValueError("the pasted selection does not overlap the destination image")
    ty, tx = ty[inside], tx[inside]
    y0, y1 = max(int(ty.min()) - margin, 0), min(int(ty.max()) + margin + 1, h)
    x0, x1 = max(int(tx.min()) - margin, 0), min(int(tx.max()) + margin + 1, w)
    omega = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    omega[ty - y0, tx - x0] = True
    sy = np.clip(np.arange(y0, y1) - dy, 0, source.shape[0] - 1)
    sx = np.clip(np.arange(x0, x1) - dx, 0, source.shape[1] - 1)
    g = source[sy[:, None], sx[None, :]]
    return (slice(y0, y1), slice(x0, x1)), g, omega


def _roi_of(mask: np.ndarray) -> tuple[tuple[slice, slice], np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    roi = bounding_box(mask, margin=1)
    return roi, mask[roi]


# --------------------------------------------------------------------------- core


def guided_interpolation(
    boundary: np.ndarray,
    omega: np.ndarray,
    guidance: gd.GuidanceField | Callable[[Domain], gd.GuidanceField],
    *,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
    x0: np.ndarray | None = None,
    timer: StageTimer | None = None,
    source: np.ndarray | None = None,
    prior: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, SolveInfo, Domain]:
    """Solve ``Δf = div v`` over Ω with ``f = f*`` on ∂Ω (paper eq. 4).

    Parameters
    ----------
    boundary:
        ``f*`` on the grid, ``(H, W, C)`` float (only values on ∂Ω matter).
    omega:
        Ω, boolean ``(H, W)``.
    guidance:
        The guidance field, or a callable building it from the domain (so that
        its construction is timed as the ``guidance`` stage).
    x0:
        Optional initial guess on the full grid (used by iterative solvers).
    source:
        The image ``g`` when the guidance is its gradient ``v = ∇g``.  Required
        by the mean-value-coordinates solvers (``"mvc"``, ``"mvc-exact"``),
        which interpolate the mismatch ``f* - g`` instead of solving a system.
    prior:
        ``(weights, values)`` on the grid: adds ``Σ_p w_p (f_p - h_p)²`` to the
        energy (a screened Poisson problem, used for temporal coherence in
        video).  The system becomes ``(A + diag(w)) f = b + w h``.

    Returns
    -------
    values:
        ``(H, W, C)`` array equal to ``boundary`` off Ω and to the solution on Ω.
    """
    timer = timer if timer is not None else StageTimer()
    if solver in mvc.MVC_SOLVERS:
        return _mvc_path(boundary, omega, source, solver, solver_options, timer, prior)
    with timer.stage("domain"):
        domain = Domain.from_mask(omega)
    with timer.stage("guidance"):
        v = guidance(domain) if callable(guidance) else guidance
    with timer.stage("assemble"):
        A = laplacian_matrix(domain)
        b = right_hand_side(domain, boundary, v)
        key = domain.key
        if prior is not None:
            weights = np.asarray(prior[0], dtype=np.float64)[domain.ys, domain.xs]
            if np.any(weights > 0):
                A = (A + sp.diags_array(weights)).tocsr()
                b = b + weights[:, None] * domain.gather(np.asarray(prior[1], np.float64))
                digest = hashlib.blake2b(weights.tobytes(), digest_size=12).hexdigest()
                key = f"{key}:prior:{digest}"
    with timer.stage("solve"):
        options = dict(solver_options or {})
        options.setdefault("key", key)
        if x0 is not None:
            options.setdefault("x0", domain.gather(np.asarray(x0, dtype=np.float64)))
        x, info = solve(A, b, solver, coords=(domain.ys, domain.xs), **options)
    with timer.stage("compose"):
        values = np.array(boundary, dtype=np.float64, copy=True)
        values[domain.ys, domain.xs] = x
    return values, info, domain


MVC_NEEDS_GRADIENT = (
    "mean-value coordinates only apply when the guidance is the gradient of an image "
    "(seamless cloning, monochrome transfer, averaged gradients, colour change, "
    "decolourisation, tiling) or, approximately, for mixed cloning; use a Poisson "
    "solver for this operation"
)


def _mvc_path(boundary, omega, source, solver, solver_options, timer, prior):
    """Mean-value cloning (Farbman et al. 2009): ``f = g + r`` with an MVC membrane ``r``."""
    if source is None:
        raise ValueError(MVC_NEEDS_GRADIENT)
    if prior is not None:
        raise ValueError("mean-value coordinates cannot take a temporal prior")
    opts = dict(solver_options or {})
    with timer.stage("domain"):
        domain = Domain.from_mask(omega)
    with timer.stage("guidance"):
        g = as_float(source)
        f_star = as_float(boundary)
    with timer.stage("assemble"):  # the coordinates replace the system matrix
        coords, info = mvc.cached_coordinates(
            omega, mode=mvc.MVC_SOLVERS[solver], hierarchical=opts.get("hierarchical", True),
            cache=opts.get("cache"), key=domain.key)
    with timer.stage("solve"):
        values, n_sup = mvc.apply_membrane(coords, f_star, g, domain,
                                           suppress=opts.get("suppress"),
                                           kappa=opts.get("kappa", 3.0))
        info.extra["suppressed"] = n_sup
    return values, info, domain


def _finish(
    canvas: np.ndarray,
    roi: tuple[slice, slice],
    omega: np.ndarray,
    values: np.ndarray,
    info: SolveInfo,
    timer: StageTimer,
    **extra: Any,
) -> EditResult:
    with timer.stage("compose"):
        out = canvas.copy()
        out[roi] = cast_like(values, canvas)
    return EditResult(out, roi, omega, values, timer.as_dict(), info, dict(extra))


# --------------------------------------------------------------------------- §3 cloning


def _clone(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset,
    make_field: Callable[[np.ndarray, np.ndarray], gd.GuidanceField],
    *,
    monochrome: bool,
    solver: str,
    solver_options: dict[str, Any] | None,
    potential: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> EditResult:
    timer = StageTimer()
    with timer.stage("prepare"):
        target = np.asarray(target)
        roi, g, omega = align_source(np.asarray(source), mask, target.shape, offset)
        g = as_float(g)
        f_star = as_float(target[roi])
        if g.shape[2] != f_star.shape[2]:
            if g.shape[2] == 1:
                g = np.repeat(g, f_star.shape[2], axis=2)
            else:
                g = gray3(g)[..., : f_star.shape[2]]
        if monochrome:
            g = gray3(g)
    pot = None
    if potential is not None:
        with timer.stage("guidance"):  # the potential stands in for the guidance field
            pot = potential(f_star, g)
    values, info, _ = guided_interpolation(
        f_star, omega, lambda _d: make_field(f_star, g),
        solver=solver, solver_options=solver_options, x0=g, timer=timer, source=pot,
    )
    return _finish(target, roi, omega, values, info, timer)


def seamless_clone(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset = (0, 0),
    *,
    monochrome: bool = False,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Seamless cloning by importing source gradients, ``v = ∇g`` (paper eq. 9-11).

    ``mask`` selects Ω in ``source``; the selection is pasted into ``target``
    displaced by ``offset = (dy, dx)``.  With ``source is target`` this is the
    concealment tool of Fig. 2.  ``monochrome=True`` turns the source to
    grey first (monochrome transfer, Fig. 5).
    """
    return _clone(
        source, target, mask, offset, lambda f, g: gd.import_gradients(g),
        monochrome=monochrome, solver=solver, solver_options=solver_options,
        potential=lambda f, g: g,
    )


def monochrome_transfer(source, target, mask, offset=(0, 0), **kwargs) -> EditResult:
    """Seamless cloning of the source's luminance only (paper Fig. 5)."""
    return seamless_clone(source, target, mask, offset, monochrome=True, **kwargs)


def mixed_clone(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset = (0, 0),
    *,
    per_channel: bool = True,
    monochrome: bool = False,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
    soft: bool = False,
    soft_sharpness: float = 1.0,
    sharpness: float = 2.0,
    sigma: float = 2.0,
    detail_sigma: float = 8.0,
) -> EditResult:
    """Mixed seamless cloning: keep the stronger of ``∇f*`` and ``∇g`` (eq. 12-13).

    With ``soft=True`` the Poisson solvers use the weighted field
    ``w ∇g + (1 - w) ∇f*`` of :func:`lib.guidance.soft_mixed_gradients`
    instead of the hard choice, with ``w`` from the edge magnitudes raised to
    ``soft_sharpness`` (1: weights proportional to the magnitudes).

    The mixed field is not a gradient, so with the MVC solvers (``"mvc"``,
    ``"mvc-exact"``) an approximation is cloned instead (always soft): the
    blend ``alpha g + (1 - alpha) f*``, done separately for base colour and
    detail (:func:`lib.guidance.mixed_potential`).  ``sharpness`` and ``sigma``
    set how hard and how smooth the per-pixel choice is, ``detail_sigma``
    where base colour ends and detail begins.  The Poisson solvers ignore these
    three, and MVC ignores ``soft`` and ``soft_sharpness``.
    """
    potential = None
    if solver in mvc.MVC_SOLVERS:
        def potential(f, g):
            return gd.mixed_potential(f, g, per_channel, sharpness, sigma, detail_sigma)

    def field(f, g):
        if soft:
            return gd.soft_mixed_gradients(f, g, per_channel=per_channel,
                                           sharpness=soft_sharpness)
        return gd.mixed_gradients(f, g, per_channel=per_channel)

    return _clone(
        source, target, mask, offset, field,
        monochrome=monochrome, solver=solver, solver_options=solver_options,
        potential=potential,
    )


def blended_clone(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset = (0, 0),
    *,
    weight: float = 0.5,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Cloning with averaged gradients ``v = w∇g + (1-w)∇f*`` (Fig. 6c baseline)."""
    return _clone(
        source, target, mask, offset,
        lambda f, g: gd.blended_gradients(f, g, weight),
        monochrome=False, solver=solver, solver_options=solver_options,
        potential=lambda f, g: weight * g + (1.0 - weight) * f,
    )


# --------------------------------------------------------------------------- §4 selection editing


def texture_flatten(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    low_threshold: float = 30.0,
    high_threshold: float = 90.0,
    edge_dilation: int = 0,
    edges: np.ndarray | None = None,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Texture flattening: keep gradients only across edges (paper eq. 14-15).

    The sieve ``M`` is a Canny edge map (thresholds on the 0-255 scale) unless
    an explicit boolean ``edges`` image is given.
    """
    timer = StageTimer()
    with timer.stage("prepare"):
        image = np.asarray(image)
        roi, omega = _roi_of(mask)
        f = as_float(image[roi])
        pad = 4  # context so that Canny is not affected by the crop
        ys = slice(max(roi[0].start - pad, 0), min(roi[0].stop + pad, image.shape[0]))
        xs = slice(max(roi[1].start - pad, 0), min(roi[1].stop + pad, image.shape[1]))
        inner = (slice(roi[0].start - ys.start, roi[0].stop - ys.start),
                 slice(roi[1].start - xs.start, roi[1].stop - xs.start))
        context = image[ys, xs]
    used: dict[str, np.ndarray] = {}

    def make_field(_d: Domain) -> gd.GuidanceField:
        if edges is not None:
            sieve = np.asarray(edges, dtype=bool)[roi]
        else:
            sieve = gd.edge_map(
                context, low_threshold, high_threshold, dilation=edge_dilation
            )[inner]
        used["edges"] = sieve
        return gd.sparse_gradients(f, sieve)

    values, info, _ = guided_interpolation(
        f, omega, make_field, solver=solver, solver_options=solver_options, x0=f, timer=timer
    )
    return _finish(image, roi, omega, values, info, timer, edges=used["edges"])


def illumination_change(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.2,
    beta: float = 0.2,
    epsilon: float = 1.0,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Local illumination change in the log domain (paper eq. 16).

    ``v = α^β |∇f*|^{-β} ∇f*`` on ``log(f* + ε)``, with ``α = alpha`` times the
    mean gradient norm over Ω.  The solution is exponentiated back.
    """
    timer = StageTimer()
    with timer.stage("prepare"):
        image = np.asarray(image)
        roi, omega = _roi_of(mask)
        log_f = np.log(as_float(image[roi]) + epsilon)
    used = {}

    def make_field(_d: Domain) -> gd.GuidanceField:
        v, used["alpha"] = gd.compressed_gradients(log_f, omega, alpha, beta)
        return v

    log_values, info, _ = guided_interpolation(
        log_f, omega, make_field, solver=solver, solver_options=solver_options,
        x0=log_f, timer=timer,
    )
    with timer.stage("compose"):
        values = np.exp(log_values) - epsilon
    return _finish(image, roi, omega, values, info, timer, alpha=used["alpha"])


def color_change(
    image: np.ndarray,
    mask: np.ndarray,
    factors: Sequence[float] = (1.5, 0.5, 0.5),
    *,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Local colour change (paper §4, Fig. 11 right).

    The destination ``f*`` is the original image, the source ``g`` is the
    original with its RGB channels multiplied by ``factors``.
    """
    timer = StageTimer()
    with timer.stage("prepare"):
        image = np.asarray(image)
        roi, omega = _roi_of(mask)
        f_star = as_float(image[roi])
        k = np.asarray(factors, dtype=np.float64).reshape(-1)
        if k.size != f_star.shape[2]:
            k = np.resize(k, f_star.shape[2])
        g = f_star * k
    values, info, _ = guided_interpolation(
        f_star, omega, lambda _d: gd.import_gradients(g),
        solver=solver, solver_options=solver_options, x0=g, timer=timer, source=g,
    )
    return _finish(image, roi, omega, values, info, timer)


def decolorize_background(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Keep a loosely selected object in colour and turn the rest grey (Fig. 11 centre).

    ``f*`` is the luminance of the image (outside Ω), ``g`` the colour image.
    """
    timer = StageTimer()
    with timer.stage("prepare"):
        image = np.asarray(image)
        roi, omega = _roi_of(mask)
        grey = cast_like(gray3(image), image) if image.ndim == 3 else image.copy()
        f_star = as_float(grey[roi])
        g = as_float(image[roi])
    values, info, _ = guided_interpolation(
        f_star, omega, lambda _d: gd.import_gradients(g),
        solver=solver, solver_options=solver_options, x0=g, timer=timer, source=g,
    )
    return _finish(grey, roi, omega, values, info, timer)


def seamless_tile(
    image: np.ndarray,
    rect: Sequence[int] | None = None,
    *,
    solver: str = "auto",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Make a rectangular region tileable (paper §4, Fig. 12).

    ``rect = (y, x, h, w)`` (default: the whole image).  The boundary values
    are made periodic, ``f*_north = f*_south = (g_north + g_south) / 2`` and
    likewise east/west, and ``Δf = Δg`` is solved inside.  The returned image
    is the periodic tile of size ``(h - 1, w - 1)`` (the last row/column
    duplicates the first one and is dropped).
    """
    timer = StageTimer()
    with timer.stage("prepare"):
        image = np.asarray(image)
        y, x, h, w = (0, 0, *image.shape[:2]) if rect is None else (int(v) for v in rect)
        if h < 3 or w < 3:
            raise ValueError("the tile must be at least 3 x 3 pixels")
        g = as_float(image[y:y + h, x:x + w])
        if g.shape[:2] != (h, w):
            raise ValueError("the rectangle must lie inside the image")
        f_star = g.copy()
        north_south = 0.5 * (g[0] + g[-1])
        east_west = 0.5 * (g[:, 0] + g[:, -1])
        f_star[0], f_star[-1] = north_south, north_south
        f_star[:, 0], f_star[:, -1] = east_west, east_west
        corners = 0.25 * (g[0, 0] + g[0, -1] + g[-1, 0] + g[-1, -1])
        for cy, cx in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
            f_star[cy, cx] = corners
        omega = np.zeros((h, w), dtype=bool)
        omega[1:-1, 1:-1] = True
    values, info, _ = guided_interpolation(
        f_star, omega, lambda _d: gd.import_gradients(g),
        solver=solver, solver_options=solver_options, x0=g, timer=timer, source=g,
    )
    with timer.stage("compose"):
        tile_values = values[:-1, :-1]
        tile = cast_like(tile_values, image)
    full = (slice(0, h - 1), slice(0, w - 1))
    return EditResult(tile, full, omega[:-1, :-1], tile_values, timer.as_dict(), info,
                      {"rect": (y, x, h, w), "solution": values})


def membrane_fill(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> EditResult:
    """Membrane interpolant (``v = 0``, paper eq. 1-2): smooth filling of Ω."""
    timer = StageTimer()
    with timer.stage("prepare"):
        image = np.asarray(image)
        roi, omega = _roi_of(mask)
        f_star = as_float(image[roi])
    values, info, _ = guided_interpolation(
        f_star, omega, lambda _d: gd.zero_field(f_star.shape),
        solver=solver, solver_options=solver_options, x0=f_star, timer=timer,
        source=np.zeros_like(f_star),
    )
    return _finish(image, roi, omega, values, info, timer)


__all__ = [
    "EditResult", "align_source", "guided_interpolation", "seamless_clone",
    "monochrome_transfer", "mixed_clone", "blended_clone", "texture_flatten",
    "illumination_change", "color_change", "decolorize_background", "seamless_tile",
    "membrane_fill", "luminance",
]
