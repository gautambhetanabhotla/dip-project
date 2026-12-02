"""Solvers for the sparse Poisson system ``A f = b`` of eq. (7).

``A`` is symmetric positive definite (every connected component of Ω touches
∂Ω), so many methods apply.  The paper used Gauss-Seidel with successive
over-relaxation and V-cycle multigrid; we implement those two from scratch
together with Jacobi, conjugate gradients (optionally multigrid
preconditioned), a sparse direct LU factorisation (SuperLU, via SciPy) and an
exact O(n log n) sine-transform solver for rectangular domains.

Every solver accepts a right-hand side with one column per colour channel and
solves all columns simultaneously.  All of them return ``(x, SolveInfo)``.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import fft

Coords = tuple[np.ndarray, np.ndarray]

#: Human readable names, in the order used by the GUI and the report.
SOLVER_LABELS = {
    "auto": "Auto (DST for rectangles, else LU)",
    "direct": "Sparse LU (direct)",
    "mgcg": "Multigrid-preconditioned CG",
    "multigrid": "Multigrid V-cycle",
    "cg": "Conjugate gradients",
    "sor": "Red-black SOR",
    "jacobi": "Jacobi",
    "dst": "Fast sine transform (rectangles)",
    "mvc": "Mean-value coordinates (MVC)",
    "mvc-exact": "MVC, exact (every pixel)",
}

DEFAULT_TOL = 1e-6


@dataclass
class SolveInfo:
    """Diagnostics returned by every solver."""

    method: str
    iterations: int = 0
    residual: float = 0.0  # final relative residual max_c ||b_c - A x_c|| / ||b_c||
    converged: bool = True
    setup_time: float = 0.0  # factorisation / multigrid hierarchy construction
    cached: bool = False  # True if a cached factorisation was reused
    history: list[float] = field(default_factory=list)  # relative residual per iteration
    extra: dict[str, Any] = field(default_factory=dict)


class FactorCache:
    """Small LRU cache of sparse LU factorisations keyed by :attr:`Domain.key`.

    Dragging a source patch over the destination does not change Ω, hence it
    does not change ``A``: with the cache only the triangular solves are
    repeated, which makes live previews interactive.
    """

    def __init__(self, maxsize: int = 6) -> None:
        self.maxsize = maxsize
        self._store: OrderedDict[str, Any] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        value = self._store.get(key)
        if value is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


# --------------------------------------------------------------------------- helpers


def _as_2d(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    return b[:, None] if b.ndim == 1 else b


def _col_norms(r: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->j", r, r))


def _reference_norms(b: np.ndarray) -> np.ndarray:
    norms = _col_norms(b)
    return np.where(norms > 0, norms, 1.0)


def relative_residual(A: sp.sparray, x: np.ndarray, b: np.ndarray) -> float:
    """``max_c ||b_c - A x_c|| / ||b_c||`` over the columns (channels)."""
    b2, x2 = _as_2d(b), _as_2d(x)
    return float((_col_norms(b2 - A @ x2) / _reference_norms(b2)).max())


def _initial_guess(x0: np.ndarray | None, b: np.ndarray) -> np.ndarray:
    if x0 is None:
        return np.zeros_like(b)
    x = _as_2d(x0).astype(np.float64, copy=True)
    if x.shape != b.shape:
        raise ValueError(f"x0 has shape {x.shape}, expected {b.shape}")
    return x


def _colour_blocks(A: sp.csr_array, labels: np.ndarray) -> list[tuple]:
    """Per colour: (indices, rows of A, diagonal) for block Gauss-Seidel updates."""
    diag = A.diagonal()
    blocks = []
    for colour in np.unique(labels):
        idx = np.flatnonzero(labels == colour)
        blocks.append((idx, A[idx], diag[idx][:, None]))
    return blocks


def optimal_sor_omega(coords: Coords) -> float:
    """Optimal SOR factor for the bounding rectangle of the domain.

    For the 5-point Laplacian on an ``h x w`` rectangle the Jacobi iteration
    has spectral radius ``ρ = (cos(π/(h+1)) + cos(π/(w+1))) / 2`` and the
    optimal relaxation is ``ω = 2 / (1 + sqrt(1 - ρ²))`` (Young's theorem).
    """
    ys, xs = coords
    h = int(ys.max() - ys.min()) + 1
    w = int(xs.max() - xs.min()) + 1
    rho = 0.5 * (math.cos(math.pi / (h + 1)) + math.cos(math.pi / (w + 1)))
    return 2.0 / (1.0 + math.sqrt(max(1.0 - rho * rho, 0.0)))


# --------------------------------------------------------------------------- direct


def factorize(A: sp.sparray):
    """Sparse LU factorisation of the SPD matrix ``A`` (SuperLU).

    Symmetric mode with a minimum-degree ordering of ``A + Aᵀ`` and no
    pivoting is appropriate (and fastest) for SPD matrices.
    """
    return spla.splu(
        sp.csc_matrix(A),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )


def solve_direct(
    A: sp.sparray,
    b: np.ndarray,
    *,
    cache: FactorCache | None = None,
    key: str | None = None,
    **_: Any,
) -> tuple[np.ndarray, SolveInfo]:
    info = SolveInfo("direct")
    lu = cache.get(key) if (cache is not None and key is not None) else None
    if lu is None:
        start = time.perf_counter()
        lu = factorize(A)
        info.setup_time = time.perf_counter() - start
        if cache is not None and key is not None:
            cache.put(key, lu)
    else:
        info.cached = True
    x = lu.solve(b)
    info.residual = relative_residual(A, x, b)
    info.extra["fill_in"] = (lu.L.nnz + lu.U.nnz) / max(A.nnz, 1)
    return x, info


# --------------------------------------------------------------------------- stationary


def solve_jacobi(
    A: sp.sparray,
    b: np.ndarray,
    *,
    x0: np.ndarray | None = None,
    tol: float = DEFAULT_TOL,
    maxiter: int = 5000,
    omega: float = 1.0,
    check_every: int = 1,
    callback: Callable[[int, float], None] | None = None,
    **_: Any,
) -> tuple[np.ndarray, SolveInfo]:
    """(Weighted) Jacobi iteration ``x ← x + ω D⁻¹ (b - A x)``."""
    info = SolveInfo("jacobi", converged=False)
    x = _initial_guess(x0, b)
    d = A.diagonal()[:, None]
    ref = _reference_norms(b)
    for it in range(maxiter + 1):
        r = b - A @ x
        if it % check_every == 0 or it == maxiter:
            rel = float((_col_norms(r) / ref).max())
            info.history.append(rel)
            if callback:
                callback(it, rel)
            if rel < tol:
                info.converged = True
                break
        if it == maxiter:
            break
        x += omega * r / d
        info.iterations = it + 1
    info.residual = info.history[-1]
    return x, info


def solve_sor(
    A: sp.sparray,
    b: np.ndarray,
    *,
    coords: Coords,
    x0: np.ndarray | None = None,
    tol: float = DEFAULT_TOL,
    maxiter: int = 5000,
    omega: float | None = None,
    check_every: int = 1,
    callback: Callable[[int, float], None] | None = None,
    **_: Any,
) -> tuple[np.ndarray, SolveInfo]:
    """Gauss-Seidel with successive over-relaxation in red-black ordering.

    With the 5-point stencil, pixels with ``x + y`` even only couple to pixels
    with ``x + y`` odd, so each half-sweep updates one colour at once:
    ``x_i ← x_i + ω (b_i - (A x)_i) / A_ii``.
    """
    ys, xs = coords
    if omega is None:
        omega = optimal_sor_omega(coords)
    info = SolveInfo("sor", converged=False, extra={"omega": omega})
    x = _initial_guess(x0, b)
    A = sp.csr_array(A)
    blocks = _colour_blocks(A, (ys + xs) & 1)
    ref = _reference_norms(b)
    for it in range(maxiter + 1):
        if it % check_every == 0 or it == maxiter:
            rel = float((_col_norms(b - A @ x) / ref).max())
            info.history.append(rel)
            if callback:
                callback(it, rel)
            if rel < tol:
                info.converged = True
                break
        if it == maxiter:
            break
        for idx, rows, diag in blocks:
            x[idx] += omega * (b[idx] - rows @ x) / diag
        info.iterations = it + 1
    info.residual = info.history[-1]
    return x, info


# --------------------------------------------------------------------------- Krylov


def _pcg(
    A: sp.sparray,
    b: np.ndarray,
    x: np.ndarray,
    tol: float,
    maxiter: int,
    precondition: Callable[[np.ndarray], np.ndarray] | None,
    info: SolveInfo,
    callback: Callable[[int, float], None] | None,
) -> np.ndarray:
    """(Preconditioned) conjugate gradients on all columns of ``b`` at once."""
    ref = _reference_norms(b)
    r = b - A @ x
    rel = float((_col_norms(r) / ref).max())
    info.history.append(rel)
    if callback:
        callback(0, rel)
    if rel < tol:
        info.converged = True
        return x
    z = precondition(r) if precondition else r
    p = z.copy()
    rz = np.einsum("ij,ij->j", r, z)
    for it in range(1, maxiter + 1):
        Ap = A @ p
        pAp = np.einsum("ij,ij->j", p, Ap)
        alpha = np.divide(rz, pAp, out=np.zeros_like(rz), where=pAp > 0)
        x += alpha * p
        r -= alpha * Ap
        info.iterations = it
        rel = float((_col_norms(r) / ref).max())
        info.history.append(rel)
        if callback:
            callback(it, rel)
        if rel < tol:
            info.converged = True
            break
        z = precondition(r) if precondition else r
        rz_new = np.einsum("ij,ij->j", r, z)
        beta = np.divide(rz_new, rz, out=np.zeros_like(rz), where=rz > 0)
        p *= beta
        p += z
        rz = rz_new
    return x


def solve_cg(
    A: sp.sparray,
    b: np.ndarray,
    *,
    x0: np.ndarray | None = None,
    tol: float = DEFAULT_TOL,
    maxiter: int = 5000,
    callback: Callable[[int, float], None] | None = None,
    **_: Any,
) -> tuple[np.ndarray, SolveInfo]:
    """Conjugate gradients (``A`` is SPD)."""
    info = SolveInfo("cg", converged=False)
    x = _pcg(A, b, _initial_guess(x0, b), tol, maxiter, None, info, callback)
    info.residual = relative_residual(A, x, b)  # true, not recursive, residual
    return x, info


# --------------------------------------------------------------------------- multigrid


def bilinear_prolongation(coords: Coords) -> tuple[sp.csr_array, Coords] | None:
    """Bilinear interpolation from a coarse grid to the unknowns ``coords``.

    The coarse unknowns are the fine unknowns with both coordinates even
    (vertex-centred coarsening).  A fine unknown receives weight 1, 1/2 or 1/4
    from the (up to four) surrounding coarse unknowns; weights of coarse
    nodes that do not exist are dropped, i.e. the coarse-grid correction is
    zero outside Ω, consistent with the homogeneous Dirichlet condition of the
    error equation.  ``P`` contains an identity block so it has full column
    rank and the Galerkin operator ``Pᵀ A P`` stays SPD.
    """
    ys, xs = coords
    even = ((ys & 1) == 0) & ((xs & 1) == 0)
    cy, cx = ys[even] >> 1, xs[even] >> 1
    nc = int(cy.size)
    if nc == 0:
        return None
    cindex = np.full((int(ys.max() >> 1) + 2, int(xs.max() >> 1) + 2), -1, dtype=np.int64)
    cindex[cy, cx] = np.arange(nc)
    oy, ox = ys & 1, xs & 1
    y0, x0 = ys >> 1, xs >> 1
    weight = np.where(oy == 1, 0.5, 1.0) * np.where(ox == 1, 0.5, 1.0)
    fine = np.arange(ys.size)
    rows, cols, vals = [], [], []
    for sy in (0, 1):
        for sx in (0, 1):
            valid = ((sy == 0) | (oy == 1)) & ((sx == 0) | (ox == 1))
            c = cindex[y0[valid] + sy, x0[valid] + sx]
            ok = c >= 0
            rows.append(fine[valid][ok])
            cols.append(c[ok])
            vals.append(weight[valid][ok])
    P = sp.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(ys.size, nc),
    )
    return P, (cy, cx)


@dataclass
class _Level:
    A: sp.csr_array
    blocks: list
    P: sp.csr_array | None = None
    R: sp.csr_array | None = None


class Multigrid:
    """Geometric multigrid hierarchy for a masked 5-point Laplacian.

    * prolongation: bilinear (:func:`bilinear_prolongation`), restriction ``Pᵀ``;
    * coarse operators: Galerkin products ``A_{k+1} = Pᵀ A_k P`` (9-point);
    * smoother: Gauss-Seidel in four-colour ordering (``(x mod 2, y mod 2)``),
      which is a valid multicolour ordering for 9-point stencils; the post
      smoother runs the colours in reverse so the V-cycle is symmetric and can
      precondition CG;
    * coarsest level: sparse LU.
    """

    def __init__(
        self,
        A: sp.sparray,
        coords: Coords,
        *,
        pre: int = 2,
        post: int = 2,
        coarse_size: int = 400,
        max_levels: int = 20,
    ) -> None:
        self.pre, self.post = pre, post
        self.levels: list[_Level] = []
        A = sp.csr_array(A)
        ys, xs = coords
        while True:
            level = _Level(A=A, blocks=_colour_blocks(A, ((ys & 1) << 1) | (xs & 1)))
            self.levels.append(level)
            if A.shape[0] <= coarse_size or len(self.levels) >= max_levels:
                break
            coarse = bilinear_prolongation((ys, xs))
            if coarse is None or coarse[0].shape[1] > 0.75 * A.shape[0]:
                break
            P, (ys, xs) = coarse
            R = sp.csr_array(P.T)
            level.P, level.R = P, R
            A = sp.csr_array(R @ (A @ P))
        self._coarse_lu = factorize(self.levels[-1].A)

    @property
    def sizes(self) -> list[int]:
        return [lvl.A.shape[0] for lvl in self.levels]

    @staticmethod
    def _smooth(level: _Level, x: np.ndarray, b: np.ndarray, sweeps: int, reverse: bool) -> None:
        blocks = level.blocks[::-1] if reverse else level.blocks
        for _ in range(sweeps):
            for idx, rows, diag in blocks:
                x[idx] += (b[idx] - rows @ x) / diag

    def vcycle(self, x: np.ndarray, b: np.ndarray, k: int = 0) -> np.ndarray:
        """One V-cycle for ``A_k x = b`` starting from ``x`` (updated in place)."""
        level = self.levels[k]
        if k == len(self.levels) - 1:
            x[...] = self._coarse_lu.solve(b)
            return x
        self._smooth(level, x, b, self.pre, reverse=False)
        residual = b - level.A @ x
        correction = np.zeros((level.R.shape[0], b.shape[1]))
        self.vcycle(correction, level.R @ residual, k + 1)
        x += level.P @ correction
        self._smooth(level, x, b, self.post, reverse=True)
        return x

    def precondition(self, r: np.ndarray) -> np.ndarray:
        """Apply one V-cycle to ``A z = r`` from ``z = 0`` (an SPD preconditioner)."""
        return self.vcycle(np.zeros_like(r), r)


def _hierarchy(
    A: sp.sparray,
    coords: Coords,
    pre: int,
    post: int,
    coarse_size: int,
    cache: FactorCache | None,
    key: str | None,
    info: SolveInfo,
) -> Multigrid:
    """Build (or fetch from ``cache``) the multigrid hierarchy for ``A``."""
    cache_key = None if key is None else f"{key}:mg:{pre}:{post}:{coarse_size}"
    mg = cache.get(cache_key) if (cache is not None and cache_key is not None) else None
    if mg is None:
        start = time.perf_counter()
        mg = Multigrid(A, coords, pre=pre, post=post, coarse_size=coarse_size)
        info.setup_time = time.perf_counter() - start
        if cache is not None and cache_key is not None:
            cache.put(cache_key, mg)
    else:
        info.cached = True
    info.extra["levels"] = mg.sizes
    return mg


def solve_multigrid(
    A: sp.sparray,
    b: np.ndarray,
    *,
    coords: Coords,
    x0: np.ndarray | None = None,
    tol: float = DEFAULT_TOL,
    maxiter: int = 100,
    pre: int = 2,
    post: int = 2,
    coarse_size: int = 400,
    callback: Callable[[int, float], None] | None = None,
    cache: FactorCache | None = None,
    key: str | None = None,
    **_: Any,
) -> tuple[np.ndarray, SolveInfo]:
    """Repeated multigrid V-cycles (the paper's second solver)."""
    info = SolveInfo("multigrid", converged=False)
    mg = _hierarchy(A, coords, pre, post, coarse_size, cache, key, info)
    x = _initial_guess(x0, b)
    ref = _reference_norms(b)
    for it in range(maxiter + 1):
        rel = float((_col_norms(b - A @ x) / ref).max())
        info.history.append(rel)
        if callback:
            callback(it, rel)
        if rel < tol:
            info.converged = True
            break
        if it == maxiter:
            break
        mg.vcycle(x, b)
        info.iterations = it + 1
    info.residual = info.history[-1]
    return x, info


def solve_mgcg(
    A: sp.sparray,
    b: np.ndarray,
    *,
    coords: Coords,
    x0: np.ndarray | None = None,
    tol: float = DEFAULT_TOL,
    maxiter: int = 200,
    pre: int = 1,
    post: int = 1,
    coarse_size: int = 400,
    callback: Callable[[int, float], None] | None = None,
    cache: FactorCache | None = None,
    key: str | None = None,
    **_: Any,
) -> tuple[np.ndarray, SolveInfo]:
    """Conjugate gradients preconditioned by one symmetric V-cycle."""
    info = SolveInfo("mgcg", converged=False)
    mg = _hierarchy(A, coords, pre, post, coarse_size, cache, key, info)
    x = _pcg(A, b, _initial_guess(x0, b), tol, maxiter, mg.precondition, info, callback)
    info.residual = relative_residual(A, x, b)
    return x, info


# --------------------------------------------------------------------------- fast Poisson


def is_interior_rectangle(A: sp.sparray, coords: Coords) -> bool:
    """True if Ω is a rectangle whose pixels all have four neighbours in S."""
    ys, xs = coords
    h = int(ys.max() - ys.min()) + 1
    w = int(xs.max() - xs.min()) + 1
    return h * w == ys.size and bool(np.all(A.diagonal() == 4))


def solve_dst(
    A: sp.sparray, b: np.ndarray, *, coords: Coords, **_: Any
) -> tuple[np.ndarray, SolveInfo]:
    """Exact solver for rectangular Ω using the type-I discrete sine transform.

    On an ``h x w`` rectangle ``A = T_h ⊗ I + I ⊗ T_w`` with
    ``T = tridiag(-1, 2, -1)``, whose eigenvectors are the DST-I basis with
    eigenvalues ``2 - 2 cos(π k / (m + 1))``.  Diagonalising, dividing and
    transforming back costs ``O(n log n)``.
    """
    if not is_interior_rectangle(A, coords):
        raise ValueError("the DST solver needs a rectangular Ω away from the image border")
    ys, xs = coords
    h = int(ys.max() - ys.min()) + 1
    w = int(xs.max() - xs.min()) + 1
    B = b.reshape(h, w, -1)
    ly = 2.0 - 2.0 * np.cos(np.pi * np.arange(1, h + 1) / (h + 1))
    lx = 2.0 - 2.0 * np.cos(np.pi * np.arange(1, w + 1) / (w + 1))
    spectrum = fft.dstn(B, type=1, axes=(0, 1), norm="ortho")
    spectrum /= (ly[:, None] + lx[None, :])[..., None]
    x = fft.idstn(spectrum, type=1, axes=(0, 1), norm="ortho").reshape(b.shape)
    info = SolveInfo("dst")
    info.residual = relative_residual(A, x, b)
    return x, info


# --------------------------------------------------------------------------- dispatch

SOLVERS: dict[str, Callable[..., tuple[np.ndarray, SolveInfo]]] = {
    "direct": solve_direct,
    "jacobi": solve_jacobi,
    "sor": solve_sor,
    "cg": solve_cg,
    "multigrid": solve_multigrid,
    "mgcg": solve_mgcg,
    "dst": solve_dst,
}


def solve(
    A: sp.sparray,
    b: np.ndarray,
    method: str = "direct",
    *,
    coords: Coords | None = None,
    **options: Any,
) -> tuple[np.ndarray, SolveInfo]:
    """Solve ``A x = b`` (``b`` may have one column per channel).

    ``method`` is one of :data:`SOLVERS` or ``"auto"`` (DST when Ω is an
    interior rectangle, sparse LU otherwise).  ``coords`` (the pixel
    coordinates of the unknowns) is required by the geometric solvers
    (``sor``, ``multigrid``, ``mgcg``, ``dst``).
    """
    b2 = _as_2d(b)
    if method == "auto":
        method = "dst" if coords is not None and is_interior_rectangle(A, coords) else "direct"
    try:
        solver = SOLVERS[method]
    except KeyError:
        raise ValueError(f"unknown solver {method!r}; choose from {sorted(SOLVERS)}") from None
    if method in ("sor", "multigrid", "mgcg", "dst") and coords is None:
        raise ValueError(f"solver {method!r} needs the pixel coordinates of the unknowns")
    if coords is not None:
        options["coords"] = coords
    x, info = solver(A, b2, **options)
    return (x[:, 0] if np.ndim(b) == 1 else x), info
