"""Rasterisation of selections (lasso polygons, ellipses, brush strokes...)."""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

Point = Sequence[float]  # (x, y)


def _blank(shape: Sequence[int]) -> np.ndarray:
    return np.zeros(tuple(shape[:2]), dtype=np.uint8)


def polygon_mask(shape: Sequence[int], points: Iterable[Point]) -> np.ndarray:
    """Filled polygon given by ``(x, y)`` vertices (a lasso selection)."""
    pts = np.rint(np.asarray(list(points), dtype=np.float64)).astype(np.int32)
    img = _blank(shape)
    if len(pts) >= 3:
        cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8)
    return img.astype(bool)


def ellipse_mask(
    shape: Sequence[int], center: Point, axes: Sequence[float], angle: float = 0.0
) -> np.ndarray:
    """Filled ellipse with semi-axes ``axes = (ax, ay)`` rotated by ``angle`` degrees."""
    img = _blank(shape)
    cv2.ellipse(
        img,
        (int(round(center[0])), int(round(center[1]))),
        (max(int(round(axes[0])), 0), max(int(round(axes[1])), 0)),
        angle, 0, 360, 1, thickness=-1,
    )
    return img.astype(bool)


def rectangle_mask(shape: Sequence[int], top_left: Point, size: Sequence[int]) -> np.ndarray:
    """Axis-aligned rectangle with top-left corner ``(x, y)`` and ``size = (w, h)``."""
    m = np.zeros(tuple(shape[:2]), dtype=bool)
    x, y = (int(round(v)) for v in top_left)
    w, h = (int(round(v)) for v in size)
    m[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)] = True
    return m


def disk_mask(shape: Sequence[int], center: Point, radius: float) -> np.ndarray:
    """Disk of the given radius (exact Euclidean test, used by the benchmarks)."""
    h, w = shape[:2]
    yy, xx = np.ogrid[:h, :w]
    return (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius**2


def stroke_mask(shape: Sequence[int], points: Iterable[Point], radius: float) -> np.ndarray:
    """Brush stroke: a poly-line of the given radius through ``(x, y)`` points."""
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    img = _blank(shape)
    r = max(int(round(radius)), 1)
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, 1, thickness=2 * r, lineType=cv2.LINE_8)
    for p in pts:
        cv2.circle(img, p, r, 1, thickness=-1)
    return img.astype(bool)


def mask_contours(mask: np.ndarray) -> list[np.ndarray]:
    """Outer and hole contours of ``mask`` as ``(N, 2)`` arrays of (x, y) points."""
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c.reshape(-1, 2) for c in contours]


def draw_outline(
    image: np.ndarray,
    mask: np.ndarray,
    color: Sequence[int] = (255, 40, 40),
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of ``image`` (uint8 RGB) with the selection outline drawn on it."""
    out = np.ascontiguousarray(image.copy())
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=2)
    contours = [c.reshape(-1, 1, 2).astype(np.int32) for c in mask_contours(mask)]
    cv2.drawContours(out, contours, -1, tuple(int(c) for c in color), thickness, cv2.LINE_AA)
    return out
