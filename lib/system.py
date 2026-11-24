"""Assembly of the discrete Poisson system (Pérez et al. 2003, eq. 6-7).

Minimising the discrete energy

    E(f) = Σ_{⟨p,q⟩ ∩ Ω ≠ ∅} (f_p - f_q - v_pq)²,   f_p = f*_p for p ∈ ∂Ω     (6)

and setting ∂E/∂f_p = 0 for every p ∈ Ω gives the linear system

    |N_p| f_p - Σ_{q ∈ N_p ∩ Ω} f_q = Σ_{q ∈ N_p ∩ ∂Ω} f*_q + Σ_{q ∈ N_p} v_pq  (7)

i.e. ``A f = b`` with the sparse, symmetric, positive-definite matrix

    A_pp = |N_p|,   A_pq = -1 if q ∈ N_p ∩ Ω,   0 otherwise.

``A`` depends only on the shape of Ω (and on which neighbours exist in S),
so one factorisation can be reused for every colour channel and for every
placement of the same selection.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .domain import Domain, neighbour_count
from .guidance import GuidanceField


def laplacian_matrix(domain: Domain) -> sp.csr_array:
    """The matrix ``A`` of eq. (7) for the unknowns of ``domain``."""
    m, idx = domain.mask, domain.index
    n = domain.n
    # pairs of horizontally / vertically adjacent unknowns
    h = m[:, :-1] & m[:, 1:]
    v = m[:-1, :] & m[1:, :]
    p_h, q_h = idx[:, :-1][h], idx[:, 1:][h]
    p_v, q_v = idx[:-1, :][v], idx[1:, :][v]
    diag = np.arange(n)
    rows = np.concatenate([p_h, q_h, p_v, q_v, diag])
    cols = np.concatenate([q_h, p_h, q_v, p_v, diag])
    degree = neighbour_count(m.shape)[domain.ys, domain.xs].astype(np.float64)
    data = np.concatenate([-np.ones(rows.size - n), degree])
    return sp.csr_array((data, (rows, cols)), shape=(n, n))


def dirichlet_sum(domain: Domain, boundary_values: np.ndarray) -> np.ndarray:
    """``Σ_{q ∈ N_p ∩ ∂Ω} f*_q`` for every unknown ``p``, shape ``(n, C)``."""
    f = np.asarray(boundary_values, dtype=np.float64)
    if f.ndim == 2:
        f = f[..., None]
    outside = np.where(domain.mask[..., None], 0.0, f)  # keep values off Ω only
    acc = np.zeros_like(outside)
    acc[:, :-1] += outside[:, 1:]  # right neighbour
    acc[:, 1:] += outside[:, :-1]  # left neighbour
    acc[:-1, :] += outside[1:, :]  # neighbour below
    acc[1:, :] += outside[:-1, :]  # neighbour above
    return acc[domain.ys, domain.xs]


def right_hand_side(
    domain: Domain, boundary_values: np.ndarray, guidance: GuidanceField
) -> np.ndarray:
    """The vector ``b`` of eq. (7): Dirichlet terms plus ``Σ_q v_pq = -div v``."""
    if guidance.shape[:2] != domain.shape:
        raise ValueError(
            f"guidance field grid {guidance.shape[:2]} does not match domain {domain.shape}"
        )
    div = guidance.divergence()[domain.ys, domain.xs]
    return dirichlet_sum(domain, boundary_values) - div


def assemble(
    domain: Domain, boundary_values: np.ndarray, guidance: GuidanceField
) -> tuple[sp.csr_array, np.ndarray]:
    """Return ``(A, b)`` for the guided interpolation problem on ``domain``."""
    return laplacian_matrix(domain), right_hand_side(domain, boundary_values, guidance)
