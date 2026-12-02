"""Mean-value coordinates (MVC) cloning.

Farbman, Hoffer, Lipman, Cohen-Or and Lischinski, "Coordinates for Instant Image
Cloning", SIGGRAPH 2009.

Poisson cloning adds to the source ``g`` the harmonic membrane that interpolates
the boundary mismatch ``f* - g`` (Perez et al., eq. 5).  MVC cloning replaces
that membrane by the mean-value interpolant (Farbman et al., eq. 1-2 and 7)

    r(x) = sum_i lambda_i(x) (f* - g)(p_i),     lambda_i = w_i / sum_j w_j,
    w_i  = (tan(alpha_{i-1} / 2) + tan(alpha_i / 2)) / |p_i - x|,

where ``p_0 .. p_{m-1}`` are the boundary pixels and ``alpha_i`` is the angle
``p_i, x, p_{i+1}``; the result is ``f = g + r``.  No linear system is solved.

The two accelerations of the paper are implemented:

* **adaptive mesh** - the coordinates are computed only at the vertices of a
  graded triangulation of the region (dense at the boundary, coarse inside);
  every pixel interpolates the membrane linearly inside its triangle;
* **hierarchical boundary sampling** - each mesh vertex uses only a subset of
  the boundary: dense nearby, sparse far away.  The hierarchy halves the
  boundary at each level down to fewer than 16 points, a sample is refined
  unless ``|x - p| > eps_dist`` and both adjacent angles are below
  ``eps_ang`` (``eps_dist = m / (16 * 2.5^k)``, ``eps_ang = 0.75 * 0.8^k``),
  and the boundary values are low-pass filtered for each level.

The coordinates depend only on the shape of the region, so they are computed
once per selection and reused for every placement and every video frame.
*Selective boundary suppression* (paper section 5.3) zeroes the weights of
chosen boundary points and renormalises the others.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree

from .domain import Domain, boundary_of

#: the hierarchy stops when a level has fewer points than this (paper: 16)
COARSEST = 16
#: largest spacing of the interior mesh vertices (pixels)
MAX_SPACING = 64


# --------------------------------------------------------------------------- boundary


def _signed_area(loop: np.ndarray) -> float:
    y, x = loop[:, 0].astype(float), loop[:, 1].astype(float)
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@dataclass
class Boundary:
    """Closed boundary polygons of a region, grouped by connected component.

    ``points`` concatenates all loops; ``loops[i] = (start, stop, component)``.
    Outer loops have positive signed area, holes negative, as required for
    mean-value coordinates of polygons with holes (Hormann and Floater 2006).
    """

    points: np.ndarray  # (m, 2) int, (y, x)
    loops: list[tuple[int, int, int]]
    labels: np.ndarray  # component label of every pixel of the ring Omega + dOmega

    @property
    def m(self) -> int:
        """Total number of boundary points."""
        return int(len(self.points))


def boundary_polygons(omega: np.ndarray) -> Boundary:
    """Ordered boundary loops of the region ``Omega u dOmega``.

    The loop pixels are the pixels of ``dOmega`` (one pixel outside Omega), as
    in the Dirichlet condition of Poisson cloning.  Where Omega touches the
    border of the grid the loop runs along pixels of Omega instead.
    """
    omega = np.asarray(omega, dtype=bool)
    ring = (omega | boundary_of(omega)).astype(np.uint8)
    contours, hierarchy = cv2.findContours(np.pad(ring, 1), cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_NONE)
    _, labels = cv2.connectedComponents(ring, connectivity=8)
    pts, loops, start = [], [], 0
    for i, contour in enumerate(contours):
        loop = contour.reshape(-1, 2)[:, ::-1] - 1  # (y, x), undo the padding
        if len(loop) < 3:
            continue
        hole = hierarchy[0][i][3] != -1
        if (_signed_area(loop) < 0) != hole:
            loop = loop[::-1]
        comp = int(labels[loop[0, 0], loop[0, 1]])
        pts.append(loop)
        loops.append((start, start + len(loop), comp))
        start += len(loop)
    if not pts:
        raise ValueError("the selection has no usable boundary")
    return Boundary(np.concatenate(pts).astype(np.int64), loops, labels)


def _mvc_weights(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Unnormalised mean-value weights of ``points`` (P, 2) w.r.t. one closed loop (k, 2).

    Uses ``tan(alpha / 2) = sin(alpha) / (1 + cos(alpha))`` written with the
    signed cross and dot products, which is valid for arbitrary polygons.
    """
    dy = loop[None, :, 0] - points[:, None, 0]
    dx = loop[None, :, 1] - points[:, None, 1]
    r = np.hypot(dx, dy)
    dx1, dy1, r1 = np.roll(dx, -1, 1), np.roll(dy, -1, 1), np.roll(r, -1, 1)
    cross = dx * dy1 - dy * dx1
    dot = dx * dx1 + dy * dy1
    tan_half = cross / np.maximum(r * r1 + dot, 1e-12)
    return (np.roll(tan_half, 1, axis=1) + tan_half) / np.maximum(r, 1e-12)


# --------------------------------------------------------------------------- hierarchical sampling


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unsigned angle between vectors ``a`` and ``b`` (rows of (N, 2) arrays)."""
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return np.abs(np.arctan2(cross, np.einsum("ij,ij->i", a, b)))


def _hierarchical_entries(points: np.ndarray, loop: np.ndarray):
    """Hierarchically sampled boundary points of one loop for every point.

    Returns ``(point, index, step, weight)`` arrays: the samples chosen for
    each point, the step of the hierarchy level they were taken at (which
    sets the low-pass filter of their value) and their unnormalised MVC
    weight with respect to the sub-polygon of chosen samples.
    """
    k = len(loop)
    levels = max(0, math.ceil(math.log2(k / COARSEST))) if k > COARSEST else 0
    n_pts = len(points)
    step = 2**levels
    idx0 = np.arange(0, k, step)
    vv = np.repeat(np.arange(n_pts), len(idx0))
    pos = np.tile(np.arange(len(idx0)), n_pts)
    out_v, out_i, out_s = [], [], []
    for j in range(levels + 1):
        s = 2 ** (levels - j)
        idx_level = np.arange(0, k, s)
        n_level = len(idx_level)
        i = idx_level[pos]
        if j == levels:
            out_v.append(vv)
            out_i.append(i)
            out_s.append(np.full(len(vv), s))
            break
        x = points[vv]
        prev_p = loop[idx_level[(pos - 1) % n_level]] - x
        here = loop[i] - x
        next_p = loop[idx_level[(pos + 1) % n_level]] - x
        eps_dist = k / (16.0 * 2.5**j)
        eps_ang = 0.75 * 0.8**j
        ok = ((np.hypot(here[:, 0], here[:, 1]) > eps_dist)
              & (_angle(prev_p, here) < eps_ang) & (_angle(here, next_p) < eps_ang))
        out_v.append(vv[ok])
        out_i.append(i[ok])
        out_s.append(np.full(int(ok.sum()), s))
        # refine: the sample and the two new points beside it at the next level
        rv, ri = vv[~ok], i[~ok]
        half = s // 2
        cv = np.concatenate([rv, rv, rv])
        ci = np.concatenate([ri, ri - half, ri + half])
        keep = (ci >= 0) & (ci < k)
        keys = np.unique(cv[keep] * (k + 1) + ci[keep])
        vv, ci = keys // (k + 1), keys % (k + 1)
        pos = ci // half
        if len(vv) == 0:
            break
    v = np.concatenate(out_v)
    idx = np.concatenate(out_i)
    stp = np.concatenate(out_s)
    # a sample may have been accepted at several levels: keep the finest
    order = np.lexsort((stp, idx, v))
    v, idx, stp = v[order], idx[order], stp[order]
    first = np.r_[True, (v[1:] != v[:-1]) | (idx[1:] != idx[:-1])]
    v, idx, stp = v[first], idx[first], stp[first]
    # MVC weights w.r.t. the polygon of the chosen samples (cyclic order per point)
    n = np.arange(len(v))
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    ends = np.r_[starts[1:], len(v)]
    g_start = np.repeat(starts, ends - starts)
    g_end = np.repeat(ends, ends - starts)
    nxt = np.where(n + 1 == g_end, g_start, n + 1)
    prv = np.where(n == g_start, g_end - 1, n - 1)
    s0 = loop[idx] - points[v]
    s1 = s0[nxt]
    r0 = np.hypot(s0[:, 0], s0[:, 1])
    r1 = r0[nxt]
    cross = s0[:, 1] * s1[:, 0] - s0[:, 0] * s1[:, 1]  # x/y cross of (dx, dy)
    dot = np.einsum("ij,ij->i", s0, s1)
    tan_half = cross / np.maximum(r0 * r1 + dot, 1e-12)
    w = (tan_half[prv] + tan_half) / np.maximum(r0, 1e-12)
    return v, idx, stp, w


# --------------------------------------------------------------------------- mesh


def adaptive_vertices(omega: np.ndarray, max_spacing: int = MAX_SPACING) -> np.ndarray:
    """Interior mesh vertices whose spacing grows with the distance to the boundary.

    Grid points of spacing ``h = 2, 4, 8, ...`` are used where the distance to
    the boundary lies in ``[1.5 h, 3 h)``; the grids are nested, so the
    triangulation grades smoothly from the boundary pixels inwards.
    """
    dist = cv2.distanceTransform(np.asarray(omega, np.uint8), cv2.DIST_L2, 5)
    h_img, w_img = dist.shape
    pts = []
    h = 2
    while h <= max_spacing:
        ys, xs = np.mgrid[0:h_img:h, 0:w_img:h]
        d = dist[ys, xs]
        upper = 3 * h if h < max_spacing else np.inf
        sel = (d >= 1.5 * h) & (d < upper)
        pts.append(np.column_stack([ys[sel], xs[sel]]))
        h *= 2
    return np.concatenate(pts) if pts else np.zeros((0, 2), np.int64)


def _barycentric(vertices: np.ndarray, pixels: np.ndarray) -> sp.csr_array:
    """Linear interpolation matrix (pixels x vertices) on a Delaunay triangulation."""
    tri = Delaunay(vertices.astype(np.float64))
    pix = pixels.astype(np.float64)
    simplex = tri.find_simplex(pix)
    missing = simplex < 0
    if missing.any():  # numerically on the hull: snap to the nearest vertex
        simplex[missing] = 0
    t = tri.transform[simplex]
    b = np.einsum("nij,nj->ni", t[:, :2, :], pix - t[:, 2, :])
    bary = np.column_stack([b, 1.0 - b.sum(axis=1)])
    cols = tri.simplices[simplex]
    if missing.any():
        nearest = cKDTree(vertices).query(pix[missing])[1]
        bary[missing] = (1.0, 0.0, 0.0)
        cols[missing] = np.column_stack([nearest, nearest, nearest])
    rows = np.repeat(np.arange(len(pix)), 3)
    return sp.csr_array((bary.ravel(), (rows, cols.ravel())), shape=(len(pix), len(vertices)))


# --------------------------------------------------------------------------- coordinates


@dataclass
class MVCCoordinates:
    """Precomputed mean-value coordinates of one region (on its ROI grid).

    ``evaluate(diff)`` turns the boundary mismatch ``f* - g`` (one row per
    boundary point) into the membrane at the pixels of Omega (domain order).
    """

    boundary: Boundary
    operators: list[tuple[int, Any]]  # (filter step, rows x m matrix)
    interp: sp.csr_array | None  # pixels x vertices (None: rows are pixels already)
    n_boundary_vertices: int  # leading rows that are boundary points (identity)
    mode: str
    stats: dict[str, float] = field(default_factory=dict)

    def _filtered(self, values: np.ndarray, s: int) -> np.ndarray:
        """Circular moving average of width ~s along each loop (s = 1: unchanged)."""
        if s <= 1:
            return values
        half = s // 2
        out = np.empty_like(values)
        for start, stop, _ in self.boundary.loops:
            v = values[start:stop]
            k = len(v)
            if k <= 2 * half:
                out[start:stop] = v.mean(axis=0)
                continue
            ext = np.concatenate([v[-half:], v, v[:half]])
            c = np.cumsum(np.concatenate([np.zeros((1,) + v.shape[1:]), ext]), axis=0)
            out[start:stop] = (c[2 * half + 1:] - c[:-2 * half - 1]) / (2 * half + 1)
        return out

    def _apply(self, values: np.ndarray) -> np.ndarray:
        return sum(op @ self._filtered(values, s) for s, op in self.operators)

    def evaluate(self, diff: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
        """Membrane at the pixels of Omega for boundary values ``diff`` (m, C).

        ``keep`` (m,) marks the boundary points that take part in the
        interpolation (selective boundary suppression); the weights of the
        others are set to zero and the rest renormalised.
        """
        diff = np.asarray(diff, dtype=np.float64)
        if keep is None or keep.all():
            vertex_values = self._apply(diff)
        else:
            keep_f = keep.astype(np.float64)[:, None]
            num = self._apply(diff * keep_f)
            den = self._apply(np.repeat(keep_f, diff.shape[1], axis=1))
            vertex_values = num / np.maximum(den, 1e-9)
            nb = self.n_boundary_vertices
            if nb:
                vertex_values[:nb] = _fill_suppressed(diff, keep, self.boundary)
        return vertex_values if self.interp is None else self.interp @ vertex_values


def _fill_suppressed(diff: np.ndarray, keep: np.ndarray, boundary: Boundary) -> np.ndarray:
    """Boundary values with suppressed points interpolated along their loop."""
    out = diff.copy()
    for start, stop, _ in boundary.loops:
        k_mask = keep[start:stop]
        if k_mask.all() or not k_mask.any():
            continue
        k = stop - start
        known = np.flatnonzero(k_mask)
        pos = np.arange(k)
        xp = np.concatenate([known - k, known, known + k])
        for c in range(diff.shape[1]):
            fp = np.tile(diff[start:stop, c][known], 3)
            out[start:stop, c] = np.interp(pos, xp, fp)
    return out


def _component_rows(points: np.ndarray, comps: np.ndarray, boundary: Boundary,
                    hierarchical: bool, chunk: int = 4_000_000):
    """Normalised coordinate entries (row, col, step, value) for ``points``."""
    rows, cols, steps, vals = [], [], [], []
    for comp in np.unique(comps):
        sel = np.flatnonzero(comps == comp)
        if len(sel) == 0:
            continue
        loops = [(a, b) for a, b, c in boundary.loops if c == comp]
        if not loops:
            continue
        p = points[sel].astype(np.float64)
        if hierarchical:
            parts = []
            for a, b in loops:
                v, idx, stp, w = _hierarchical_entries(p, boundary.points[a:b].astype(np.float64))
                parts.append((v, idx + a, stp, w))
            v = np.concatenate([q[0] for q in parts])
            col = np.concatenate([q[1] for q in parts])
            stp = np.concatenate([q[2] for q in parts])
            w = np.concatenate([q[3] for q in parts])
            total = np.bincount(v, weights=w, minlength=len(sel))
            rows.append(sel[v])
            cols.append(col)
            steps.append(stp)
            vals.append(w / total[v])
        else:
            m_comp = sum(b - a for a, b in loops)
            block = max(1, chunk // max(m_comp, 1))
            for c0 in range(0, len(p), block):
                pc = p[c0:c0 + block]
                w = np.concatenate([_mvc_weights(pc, boundary.points[a:b].astype(np.float64))
                                    for a, b in loops], axis=1)
                lam = w / w.sum(axis=1, keepdims=True)
                col = np.concatenate([np.arange(a, b) for a, b in loops])
                r = np.repeat(sel[c0:c0 + block], len(col))
                rows.append(r)
                cols.append(np.tile(col, len(pc)))
                steps.append(np.ones(len(r), np.int64))
                vals.append(lam.ravel())
    return (np.concatenate(rows), np.concatenate(cols), np.concatenate(steps),
            np.concatenate(vals))


def build_coordinates(omega: np.ndarray, *, mode: str = "mesh",
                      hierarchical: bool = True) -> MVCCoordinates:
    """Precompute mean-value coordinates for the region ``omega``.

    ``mode="mesh"`` uses the adaptive mesh (the paper's method); ``"exact"``
    evaluates the coordinates at every pixel of Omega (O(n m), a reference).
    """
    start = time.perf_counter()
    omega = np.asarray(omega, dtype=bool)
    boundary = boundary_polygons(omega)
    m = boundary.m
    pixels = np.column_stack(np.nonzero(omega))
    if mode == "exact":
        comps = boundary.labels[pixels[:, 0], pixels[:, 1]]
        r, c, s, v = _component_rows(pixels, comps, boundary, hierarchical)
        n_rows, interp, nb = len(pixels), None, 0
    elif mode == "mesh":
        steiner = adaptive_vertices(omega)
        vertices = np.concatenate([boundary.points, steiner])
        comps = boundary.labels[steiner[:, 0], steiner[:, 1]] if len(steiner) else np.zeros(0)
        n_rows = len(vertices)
        if len(steiner):
            r, c, s, v = _component_rows(steiner, comps, boundary, hierarchical)
            r = r + m
        else:
            r = c = s = np.zeros(0, np.int64)
            v = np.zeros(0)
        # boundary vertices carry the boundary values themselves
        r = np.concatenate([np.arange(m), r])
        c = np.concatenate([np.arange(m), c])
        s = np.concatenate([np.ones(m, np.int64), s])
        v = np.concatenate([np.ones(m), v])
        interp = _barycentric(vertices, pixels)
        nb = m
    else:
        raise ValueError(f"unknown MVC mode {mode!r}")
    operators = []
    for step in np.unique(s):
        sel = s == step
        operators.append((int(step), sp.csr_array((v[sel], (r[sel], c[sel])),
                                                  shape=(n_rows, m))))
    interior_rows = n_rows - nb
    stats = {
        "boundary_points": m,
        "mesh_vertices": n_rows if mode == "mesh" else 0,
        "samples_per_vertex": (len(v) - nb) / max(interior_rows, 1),
        "build_time": time.perf_counter() - start,
    }
    return MVCCoordinates(boundary, operators, interp, nb, mode, stats)


# --------------------------------------------------------------------------- cloning


def outlier_boundary(diff: np.ndarray, boundary: Boundary, kappa: float = 3.0,
                     floor: float = 8.0) -> np.ndarray:
    """Boundary points whose mismatch is an outlier within their loop (to suppress).

    A point is an outlier when its mismatch differs from the loop's median by
    more than ``kappa`` robust standard deviations (1.4826 MAD) and by more
    than ``floor`` grey levels.  Returns the boolean ``keep`` mask.
    """
    keep = np.ones(len(diff), dtype=bool)
    for start, stop, _ in boundary.loops:
        d = diff[start:stop]
        dev = np.linalg.norm(d - np.median(d, axis=0), axis=1)
        scale = 1.4826 * np.median(dev)
        keep[start:stop] = ~((dev > kappa * max(scale, 1e-9)) & (dev > floor))
    if not keep.any():
        keep[:] = True
    return keep


#: solver names that select MVC instead of a linear solve
MVC_SOLVERS = {"mvc": "mesh", "mvc-exact": "exact"}


def cached_coordinates(omega: np.ndarray, *, mode: str = "mesh", hierarchical: bool = True,
                       cache=None, key: str | None = None):
    """``(coordinates, info)`` for ``omega``, reusing ``cache`` when the shape repeats.

    ``info`` is a :class:`lib.solvers.SolveInfo` with the build time.
    """
    from .solvers import SolveInfo  # local import: solvers does not depend on mvc

    info = SolveInfo("mvc" if mode == "mesh" else "mvc-exact", residual=float("nan"))
    cache_key = None if key is None else f"{key}:mvc:{mode}:{int(hierarchical)}"
    coords = cache.get(cache_key) if (cache is not None and cache_key) else None
    if coords is None:
        coords = build_coordinates(omega, mode=mode, hierarchical=hierarchical)
        info.setup_time = coords.stats["build_time"]
        if cache is not None and cache_key:
            cache.put(cache_key, coords)
    else:
        info.cached = True
    info.extra.update({k: coords.stats[k] for k in
                       ("boundary_points", "mesh_vertices", "samples_per_vertex")})
    return coords, info


def apply_membrane(coords: MVCCoordinates, f_star: np.ndarray, g: np.ndarray,
                   domain: Domain, *, suppress: str | np.ndarray | None = None,
                   kappa: float = 3.0) -> tuple[np.ndarray, int]:
    """``f* `` off Omega and ``g + r`` on Omega; also returns the number of suppressed points.

    ``suppress`` is ``None``, ``"auto"`` (:func:`outlier_boundary`) or a
    boolean image marking boundary pixels whose weights are set to zero.
    """
    by, bx = coords.boundary.points[:, 0], coords.boundary.points[:, 1]
    diff = f_star[by, bx] - g[by, bx]
    keep = None
    if isinstance(suppress, str):
        if suppress == "auto":
            keep = outlier_boundary(diff, coords.boundary, kappa)
    elif suppress is not None:
        keep = ~np.asarray(suppress, dtype=bool)[by, bx]
    membrane = coords.evaluate(diff, keep)
    values = np.array(f_star, dtype=np.float64, copy=True)
    values[domain.ys, domain.xs] = g[domain.ys, domain.xs] + membrane
    return values, (0 if keep is None else int((~keep).sum()))


def mvc_interpolation(boundary_values: np.ndarray, omega: np.ndarray, source: np.ndarray,
                      *, mode: str = "mesh", hierarchical: bool = True,
                      suppress: str | np.ndarray | None = None, kappa: float = 3.0,
                      cache=None, key: str | None = None) -> tuple[np.ndarray, Any]:
    """MVC counterpart of the Poisson solve for a conservative guidance ``v = grad g``.

    Returns the values on the grid and a :class:`lib.solvers.SolveInfo`.
    """
    domain = Domain.from_mask(omega)
    coords, info = cached_coordinates(omega, mode=mode, hierarchical=hierarchical,
                                      cache=cache, key=key)
    values, n_sup = apply_membrane(coords, np.asarray(boundary_values, np.float64),
                                   np.asarray(source, np.float64), domain,
                                   suppress=suppress, kappa=kappa)
    info.extra["suppressed"] = n_sup
    return values, info
