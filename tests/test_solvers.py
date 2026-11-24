"""Every solver must reproduce the exact solution of A f = b."""

import numpy as np
import pytest
import scipy.sparse as sp

from lib.domain import Domain
from lib.guidance import gradient
from lib.solvers import (
    FactorCache,
    Multigrid,
    bilinear_prolongation,
    optimal_sor_omega,
    relative_residual,
    solve,
)
from lib.system import assemble

from conftest import blob_mask, random_mask


def problem(rng, mask):
    shape = mask.shape
    d = Domain.from_mask(mask)
    A, b = assemble(d, rng.uniform(0, 255, shape + (3,)), gradient(rng.uniform(0, 255, shape + (3,))))
    return d, A, b


@pytest.fixture(params=["blob", "random", "border"])
def system(request, rng):
    if request.param == "blob":
        mask = blob_mask((60, 70), (30, 33), (24, 29))
    elif request.param == "random":
        mask = random_mask(rng, (40, 45), density=0.7)
    else:
        mask = blob_mask((50, 50), (0, 25), (30, 20))  # touches the image border
    return problem(rng, mask)


@pytest.mark.parametrize("method", ["cg", "sor", "jacobi", "multigrid", "mgcg"])
def test_iterative_solvers_match_direct(system, method):
    d, A, b = system
    x_ref, info_ref = solve(A, b, "direct")
    assert info_ref.residual < 1e-12
    x, info = solve(A, b, method, coords=(d.ys, d.xs), tol=1e-10, maxiter=100000)
    assert info.converged
    assert info.residual < 1e-10
    np.testing.assert_allclose(x, x_ref, atol=1e-5 * np.abs(x_ref).max())


def test_single_rhs_vector(system):
    d, A, b = system
    x, _ = solve(A, b[:, 0], "mgcg", coords=(d.ys, d.xs), tol=1e-10)
    assert x.shape == (d.n,)
    assert relative_residual(A, x, b[:, 0]) < 1e-9


def test_dst_solver_on_rectangle(rng):
    mask = np.zeros((40, 52), bool)
    mask[4:33, 6:47] = True
    d, A, b = problem(rng, mask)
    x_ref, _ = solve(A, b, "direct")
    x, info = solve(A, b, "dst", coords=(d.ys, d.xs))
    np.testing.assert_allclose(x, x_ref, atol=1e-9)
    _, auto = solve(A, b, "auto", coords=(d.ys, d.xs))
    assert auto.method == "dst"


def test_dst_rejects_non_rectangles(rng):
    d, A, b = problem(rng, blob_mask((30, 30), (15, 15), (9, 9)))
    with pytest.raises(ValueError):
        solve(A, b, "dst", coords=(d.ys, d.xs))
    _, auto = solve(A, b, "auto", coords=(d.ys, d.xs))
    assert auto.method == "direct"


def test_prolongation_has_full_column_rank_and_galerkin_is_spd(rng):
    mask = random_mask(rng, (30, 34), density=0.8)
    d, A, _ = problem(rng, mask)
    P, _ = bilinear_prolongation((d.ys, d.xs))
    assert np.linalg.matrix_rank(P.toarray()) == P.shape[1]
    Ac = (P.T @ A @ P).toarray()
    np.testing.assert_allclose(Ac, Ac.T, atol=1e-12)
    assert np.linalg.eigvalsh(Ac).min() > 0


def test_multigrid_converges_fast(rng):
    d, A, b = problem(rng, blob_mask((180, 200), (90, 100), (80, 92)))
    mg = Multigrid(A, (d.ys, d.xs))
    assert len(mg.sizes) >= 3 and mg.sizes[0] == d.n
    _, info = solve(A, b, "multigrid", coords=(d.ys, d.xs), tol=1e-8)
    assert info.converged and info.iterations <= 15
    # the convergence factor per V-cycle should be small (grid-independent behaviour)
    rates = np.array(info.history[1:]) / np.array(info.history[:-1])
    assert np.median(rates) < 0.25


def test_vcycle_is_symmetric(rng):
    """A symmetric V-cycle is required for its use as a CG preconditioner."""
    d, A, _ = problem(rng, blob_mask((40, 40), (20, 20), (15, 17)))
    mg = Multigrid(A, (d.ys, d.xs), pre=1, post=1, coarse_size=50)
    M = np.column_stack([mg.precondition(e[:, None])[:, 0] for e in np.eye(d.n)])
    np.testing.assert_allclose(M, M.T, atol=1e-10)


def test_optimal_omega_range():
    ys, xs = np.mgrid[0:50, 0:80]
    omega = optimal_sor_omega((ys.ravel(), xs.ravel()))
    assert 1.8 < omega < 2.0


def test_factor_cache_reuses_factorisation(system):
    d, A, b = system
    cache = FactorCache()
    _, first = solve(A, b, "direct", cache=cache, key=d.key)
    _, second = solve(A, b * 2, "direct", cache=cache, key=d.key)
    assert not first.cached and second.cached
    assert cache.hits == 1


def test_unknown_solver_rejected(system):
    _, A, b = system
    with pytest.raises(ValueError):
        solve(A, b, "nope")


def test_zero_rhs_gives_zero(system):
    d, A, b = system
    for method in ["cg", "multigrid", "mgcg", "sor"]:
        x, info = solve(A, np.zeros_like(b), method, coords=(d.ys, d.xs))
        assert info.converged
        np.testing.assert_array_equal(x, 0)


def test_relative_residual_of_exact_solution_is_tiny():
    A = sp.csr_array(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    x = np.array([[1.0], [2.0]])
    assert relative_residual(A, x, A @ x) == 0
