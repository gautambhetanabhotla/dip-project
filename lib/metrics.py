"""Quantitative measures used in the experimental evaluation.

The discrete energy of the paper (eq. 6) is the natural yardstick: Poisson
editing minimises it exactly, and splitting it into edges that *cross* ∂Ω and
edges *inside* Ω shows where each method pays its price (a cut-and-paste is
perfect inside but concentrates all of the error on the seam).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .guidance import GuidanceField, gradient
from .image import as_float


@dataclass
class EnergyReport:
    """RMS guidance residual ``f_p - f_q - v_pq`` over different edge sets."""

    total: float  # all edges touching Ω (the objective of eq. 6, as an RMS)
    seam: float  # edges between Ω and ∂Ω
    interior: float  # edges with both pixels in Ω
    energy: float  # the raw sum of squares of eq. (6)

    def as_dict(self) -> dict[str, float]:
        return {"total": self.total, "seam": self.seam, "interior": self.interior,
                "energy": self.energy}


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2))) if values.size else 0.0


def guidance_energy(image: np.ndarray, mask: np.ndarray, field: GuidanceField) -> EnergyReport:
    """Evaluate eq. (6) for ``image`` against the guidance ``field`` over Ω = ``mask``.

    ``image``, ``mask`` and ``field`` must share the same grid.
    """
    grad = gradient(as_float(image))
    rx = grad.vx - field.vx
    ry = grad.vy - field.vy
    m = np.asarray(mask, dtype=bool)
    ax, bx = m[:, :-1], m[:, 1:]
    ay, by = m[:-1, :], m[1:, :]
    touch = np.concatenate([rx[ax | bx].ravel(), ry[ay | by].ravel()])
    seam = np.concatenate([rx[ax ^ bx].ravel(), ry[ay ^ by].ravel()])
    inner = np.concatenate([rx[ax & bx].ravel(), ry[ay & by].ravel()])
    return EnergyReport(_rms(touch), _rms(seam), _rms(inner), float(np.sum(touch**2)))


def composite_field(source: np.ndarray, target: np.ndarray, mask: np.ndarray) -> GuidanceField:
    """The structure an ideal composite should have.

    Edges touching Ω carry the source gradient ``∇g`` (as in eq. 6), every
    other edge the destination gradient ``∇f*``.  Unlike eq. (6), this also
    judges what a method does *outside* the selection.
    """
    gs, gt = gradient(as_float(source)), gradient(as_float(target))
    m = np.asarray(mask, dtype=bool)
    tx = (m[:, :-1] | m[:, 1:])[..., None]
    ty = (m[:-1, :] | m[1:, :])[..., None]
    return GuidanceField(np.where(tx, gs.vx, gt.vx), np.where(ty, gs.vy, gt.vy))


@dataclass
class BandReport:
    """RMS deviation from a composite field in a band around Ω."""

    seam: float  # edges crossing ∂Ω
    interior: float  # edges inside Ω
    exterior: float  # edges outside Ω, within the band
    total: float  # all edges of the band

    def as_dict(self) -> dict[str, float]:
        return {"seam": self.seam, "interior": self.interior, "exterior": self.exterior,
                "total": self.total}


def band_energy(image: np.ndarray, mask: np.ndarray, field: GuidanceField,
                band: int = 12) -> BandReport:
    """Deviation of ``image``'s gradients from ``field`` on edges within ``band``
    pixels of Ω, split into seam / interior / exterior edges."""
    import cv2

    m = np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    near = cv2.dilate(m.astype(np.uint8), kernel) > 0
    grad = gradient(as_float(image))
    rx, ry = grad.vx - field.vx, grad.vy - field.vy
    ax, bx, ay, by = m[:, :-1], m[:, 1:], m[:-1, :], m[1:, :]
    nx = near[:, :-1] | near[:, 1:]
    ny = near[:-1, :] | near[1:, :]

    def pick(sel_x, sel_y):
        return np.concatenate([rx[sel_x].ravel(), ry[sel_y].ravel()])

    return BandReport(
        seam=_rms(pick(ax ^ bx, ay ^ by)),
        interior=_rms(pick(ax & bx, ay & by)),
        exterior=_rms(pick(~ax & ~bx & nx, ~ay & ~by & ny)),
        total=_rms(pick(nx, ny)),
    )


def laplacian_residual(image: np.ndarray, mask: np.ndarray, field: GuidanceField,
                       band: int = 12) -> dict[str, float]:
    """RMS of ``Δf - div v`` (second-order structure, which the paper argues is what
    perception is most sensitive to) over the band around Ω, split into Ω, the
    one-pixel ring ∂Ω and the rest of the band.

    A Poisson solution satisfies eq. (7), i.e. ``Δf = div v`` exactly at every
    pixel of Ω, so its residual is confined to ∂Ω.
    """
    import cv2

    from .domain import boundary_of

    m = np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    near = cv2.dilate(m.astype(np.uint8), kernel) > 0
    ring = boundary_of(m)
    r = gradient(as_float(image)).divergence() - field.divergence()
    return {"inside": _rms(r[m]), "ring": _rms(r[ring]), "outside": _rms(r[near & ~m & ~ring]),
            "total": _rms(r[near])}


def boundary_mismatch(target: np.ndarray, source: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute difference ``|f* - g|`` on ∂Ω: how much the two images
    disagree where they meet (what seamless cloning has to absorb)."""
    from .domain import boundary_of

    edge = boundary_of(mask)
    return float(np.abs(as_float(target)[edge] - as_float(source)[edge]).mean())


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    mse = float(np.mean((as_float(a) - as_float(b)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(peak * peak / mse)
