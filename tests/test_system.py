"""The assembled system must be exactly the paper's eq. (7)."""

import numpy as np
import pytest

from lib.domain import OFFSETS, Domain, boundary_of, bounding_box, neighbour_count
from lib.guidance import gradient, zero_field
from lib.system import assemble, dirichlet_sum, laplacian_matrix

from conftest import random_mask


def literal_system(mask, f_star, g):
    """Eq. (7) written with explicit loops over p ∈ Ω and q ∈ N_p, with v_pq = g_p - g_q."""
    d = Domain.from_mask(mask)
    h, w = mask.shape
    A = np.zeros((d.n, d.n))
    b = np.zeros((d.n, f_star.shape[2]))
    for k, (y, x) in enumerate(zip(d.ys, d.xs)):
        for dy, dx in OFFSETS:
            qy, qx = y + dy, x + dx
            if not (0 <= qy < h and 0 <= qx < w):
                continue  # q ∉ S: truncated neighbourhood
            A[k, k] += 1  # |N_p|
            b[k] += g[y, x] - g[qy, qx]  # Σ_{q ∈ N_p} v_pq
            if mask[qy, qx]:
                A[k, d.index[qy, qx]] -= 1
            else:
                b[k] += f_star[qy, qx]  # q ∈ ∂Ω
    return A, b


@pytest.mark.parametrize("ensure_border", [False, True])
def test_assembly_matches_equation_7(rng, ensure_border):
    shape = (17, 23)
    mask = random_mask(rng, shape, ensure_border=ensure_border)
    f_star = rng.uniform(0, 255, shape + (3,))
    g = rng.uniform(0, 255, shape + (3,))
    A, b = assemble(Domain.from_mask(mask), f_star, gradient(g))
    A_ref, b_ref = literal_system(mask, f_star, g)
    np.testing.assert_array_equal(A.toarray(), A_ref)
    np.testing.assert_allclose(b, b_ref, rtol=0, atol=1e-9)


def test_matrix_is_symmetric_positive_definite(rng):
    mask = random_mask(rng, (15, 18), ensure_border=True)
    A = laplacian_matrix(Domain.from_mask(mask)).toarray()
    np.testing.assert_array_equal(A, A.T)
    assert np.linalg.eigvalsh(A).min() > 0


def test_boundary_definition():
    mask = np.zeros((7, 7), bool)
    mask[2:5, 2:5] = True
    expected = np.zeros_like(mask)
    expected[1, 2:5] = expected[5, 2:5] = expected[2:5, 1] = expected[2:5, 5] = True
    np.testing.assert_array_equal(boundary_of(mask), expected)


def test_neighbour_count():
    count = neighbour_count((3, 4))
    assert count[1, 1] == 4 and count[0, 1] == 3 and count[0, 0] == 2


def test_dirichlet_sum_without_guidance_reproduces_constant(rng):
    """With v = 0 and constant boundary c, A f = b is solved by f = c."""
    mask = random_mask(rng, (12, 12))
    d = Domain.from_mask(mask)
    A = laplacian_matrix(d)
    b = dirichlet_sum(d, np.full((12, 12, 1), 7.0))
    np.testing.assert_allclose(A @ np.full((d.n, 1), 7.0), b)
    A2, b2 = assemble(d, np.full((12, 12, 1), 7.0), zero_field((12, 12, 1)))
    np.testing.assert_allclose(b2, b)


def test_domain_rejects_degenerate_masks():
    with pytest.raises(ValueError):
        Domain.from_mask(np.zeros((4, 4), bool))
    with pytest.raises(ValueError):
        Domain.from_mask(np.ones((4, 4), bool))


def test_bounding_box_margin_is_clipped():
    mask = np.zeros((10, 10), bool)
    mask[0, 3] = mask[4, 6] = True
    assert bounding_box(mask, margin=2) == (slice(0, 7), slice(1, 9))


def test_domain_key_depends_only_on_mask():
    m = np.zeros((6, 6), bool)
    m[2:4, 2:4] = True
    assert Domain.from_mask(m).key == Domain.from_mask(m.copy()).key
    m2 = m.copy()
    m2[1, 1] = True
    assert Domain.from_mask(m).key != Domain.from_mask(m2).key
