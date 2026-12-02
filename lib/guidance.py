"""Guidance vector fields ``v`` (Pérez et al. 2003, §3 and §4).

A discrete guidance field is stored on the *edges* of the pixel grid, which is
exactly what the discrete energy (paper eq. 6) needs:

* ``vx[y, x]`` lives on the edge between ``(y, x)`` and ``(y, x + 1)`` and is
  the desired value of ``f(y, x + 1) - f(y, x)``;
* ``vy[y, x]`` lives on the edge between ``(y, x)`` and ``(y + 1, x)`` and is
  the desired value of ``f(y + 1, x) - f(y, x)``.

With this convention the paper's ``v_pq`` (the desired ``f_p - f_q``) is
``-vx[p]`` when ``q`` is the right neighbour of ``p``, ``+vx[q]`` when ``q`` is
the left neighbour, and similarly for ``vy``.  Summing over the four
neighbours gives ``Σ_q v_pq = -div v (p)`` with the divergence taken as the
backward difference of the edge values (see :meth:`GuidanceField.divergence`).

Every function works on multi-channel images ``(H, W, C)``; channels are
treated independently, as in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .image import as_float, luminance, to_uint8


@dataclass
class GuidanceField:
    """Edge-sampled guidance field; see the module docstring for the layout."""

    vx: np.ndarray  # (H, W - 1, C)
    vy: np.ndarray  # (H - 1, W, C)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the shape of the pixel grid (H, W, C)."""
        h, wm1, c = self.vx.shape
        return h, wm1 + 1, c

    def divergence(self) -> np.ndarray:
        """``div v`` at every pixel (backward differences of the edge values).

        Edges that would leave the grid carry no flux, which corresponds to the
        truncated neighbourhoods ``|N_p| < 4`` on the image border.
        """
        h, w, c = self.shape
        div = np.zeros((h, w, c))
        div[:, :-1] += self.vx
        div[:, 1:] -= self.vx
        div[:-1, :] += self.vy
        div[1:, :] -= self.vy
        return div

    def scaled(self, factor: float | np.ndarray) -> "GuidanceField":
        """Scale the field by a scalar or per-channel factor (``(C,)``)."""
        return GuidanceField(self.vx * factor, self.vy * factor)

    def __add__(self, other: "GuidanceField") -> "GuidanceField":
        return GuidanceField(self.vx + other.vx, self.vy + other.vy)


def zero_field(shape: tuple[int, ...]) -> GuidanceField:
    """``v = 0``: the membrane interpolant of paper eq. (1)-(2)."""
    h, w = shape[:2]
    c = shape[2] if len(shape) == 3 else 1
    return GuidanceField(np.zeros((h, w - 1, c)), np.zeros((h - 1, w, c)))


def gradient(image: np.ndarray) -> GuidanceField:
    """Forward-difference gradient ``∇image`` sampled on the edges."""
    f = as_float(image)
    return GuidanceField(np.diff(f, axis=1), np.diff(f, axis=0))


def import_gradients(source: np.ndarray) -> GuidanceField:
    """Seamless cloning: ``v = ∇g`` (paper eq. 9), i.e. ``v_pq = g_p - g_q`` (eq. 11)."""
    return gradient(source)


def _magnitude_select(a: np.ndarray, b: np.ndarray, per_channel: bool) -> np.ndarray:
    """Pick, edge by edge, whichever of ``a`` / ``b`` has the larger magnitude."""
    if per_channel:
        return np.where(np.abs(a) > np.abs(b), a, b)
    stronger = (a * a).sum(axis=-1, keepdims=True) > (b * b).sum(axis=-1, keepdims=True)
    return np.where(stronger, a, b)


def mixed_gradients(
    destination: np.ndarray, source: np.ndarray, per_channel: bool = True
) -> GuidanceField:
    """Mixed seamless cloning (paper eq. 12-13).

    On every edge keep the destination difference ``f*_p - f*_q`` if it is
    stronger than the source difference ``g_p - g_q``, otherwise keep the
    source one.  ``per_channel=True`` follows the paper literally (the three
    channels are independent scalar problems); ``False`` makes the choice once
    per edge using the colour-vector magnitude, which avoids hue shifts.
    """
    d, s = gradient(destination), gradient(source)
    return GuidanceField(
        _magnitude_select(d.vx, s.vx, per_channel),
        _magnitude_select(d.vy, s.vy, per_channel),
    )


def blended_gradients(
    destination: np.ndarray, source: np.ndarray, weight: float = 0.5
) -> GuidanceField:
    """Linear combination ``v = w ∇g + (1 - w) ∇f*``.

    This is the "seamless cloning and destination averaged" alternative of the
    paper's Fig. 6(c), shown there to wash out textures.
    """
    d, s = gradient(destination), gradient(source)
    return s.scaled(weight) + d.scaled(1.0 - weight)


def edge_map(
    image: np.ndarray,
    low_threshold: float = 30.0,
    high_threshold: float = 90.0,
    aperture: int = 3,
    dilation: int = 0,
) -> np.ndarray:
    """Canny edge map of the luminance of ``image`` (boolean ``(H, W)``)."""
    gray = to_uint8(luminance(image))
    edges = cv2.Canny(gray, low_threshold, high_threshold, apertureSize=aperture) > 0
    if dilation > 0:
        kernel = np.ones((2 * dilation + 1, 2 * dilation + 1), np.uint8)
        edges = cv2.dilate(edges.astype(np.uint8), kernel) > 0
    return edges


def sparse_gradients(image: np.ndarray, edges: np.ndarray) -> GuidanceField:
    """Texture flattening (paper eq. 14-15).

    ``v_pq = f_p - f_q`` if an edge lies between ``p`` and ``q`` (i.e. one of
    the two pixels is marked in the binary edge map ``M``), and ``0`` otherwise.
    """
    grad = gradient(image)
    e = np.asarray(edges, dtype=bool)
    keep_x = (e[:, :-1] | e[:, 1:])[..., None]
    keep_y = (e[:-1, :] | e[1:, :])[..., None]
    return GuidanceField(np.where(keep_x, grad.vx, 0.0), np.where(keep_y, grad.vy, 0.0))


def pixel_gradient_norm(image: np.ndarray) -> np.ndarray:
    """``|∇f|`` at pixel centres (central differences), per channel ``(H, W, C)``."""
    f = as_float(image)
    gy, gx = np.gradient(f, axis=(0, 1))
    return np.sqrt(gx * gx + gy * gy)


def edge_gradient_norm(field: GuidanceField) -> tuple[np.ndarray, np.ndarray]:
    """``|v|`` on the horizontal and vertical edges of a staggered field.

    On a horizontal edge the transverse component is the mean of the four
    surrounding vertical-edge values (zero outside the grid), and vice versa.
    """
    h, w, c = field.shape
    vy = np.zeros((h + 1, w, c))
    vy[1:-1] = field.vy
    vy_on_x = 0.25 * (vy[:-1, :-1] + vy[1:, :-1] + vy[:-1, 1:] + vy[1:, 1:])
    vx = np.zeros((h, w + 1, c))
    vx[:, 1:-1] = field.vx
    vx_on_y = 0.25 * (vx[:-1, :-1] + vx[:-1, 1:] + vx[1:, :-1] + vx[1:, 1:])
    return np.hypot(field.vx, vy_on_x), np.hypot(field.vy, vx_on_y)


def _attenuation(norm: np.ndarray, alpha: np.ndarray, beta: float) -> np.ndarray:
    """``α^β |∇|^{-β}`` (0 where the gradient vanishes, since then ``v = 0`` anyway)."""
    safe = np.where(norm > 0, norm, 1.0)
    return np.where(norm > 0, alpha**beta * safe ** (-beta), 0.0)


def compressed_gradients(
    log_image: np.ndarray,
    mask: np.ndarray,
    alpha_scale: float = 0.2,
    beta: float = 0.2,
) -> tuple[GuidanceField, np.ndarray]:
    """Local illumination change (paper eq. 16), applied to a log-image.

    ``v = α^β |∇f*|^{-β} ∇f*`` where ``α = alpha_scale`` times the average
    gradient norm of ``f*`` over ``Ω`` (the paper uses 0.2) and ``β = 0.2``.
    Gradients weaker than ``α`` are amplified, stronger ones attenuated.

    Returns the field and the per-channel ``α`` actually used.
    """
    grad = gradient(log_image)
    m = np.asarray(mask, dtype=bool)
    alpha = alpha_scale * pixel_gradient_norm(log_image)[m].mean(axis=0)  # one α per channel
    nx, ny = edge_gradient_norm(grad)
    return (
        GuidanceField(
            grad.vx * _attenuation(nx, alpha, beta), grad.vy * _attenuation(ny, alpha, beta)
        ),
        alpha,
    )
