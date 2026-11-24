"""Conversions between NumPy arrays and Qt images / paths."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainterPath, QPixmap, QPolygonF

import lib


def to_qimage(image: np.ndarray) -> QImage:
    """Copy an RGB / RGBA / grey uint8-compatible array into a QImage."""
    img = np.ascontiguousarray(lib.to_uint8(image))
    h, w = img.shape[:2]
    if img.ndim == 2 or img.shape[2] == 1:
        qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    elif img.shape[2] == 3:
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    else:
        qimg = QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    return qimg.copy()  # detach from the NumPy buffer


def to_pixmap(image: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(to_qimage(image))


def overlay_image(mask: np.ndarray, color: tuple[int, int, int], alpha: int) -> QImage:
    """Transparent image with ``color`` where ``mask`` is set."""
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    rgba[mask] = (*color, alpha)
    return to_qimage(rgba)


def mask_path(mask: np.ndarray) -> QPainterPath:
    """Outline of a mask (outer contours and holes) in pixel coordinates."""
    path = QPainterPath()
    if mask is None or not mask.any():
        return path
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        pts = c.reshape(-1, 2).astype(float) + 0.5  # through pixel centres
        poly = QPolygonF([QPointF(x, y) for x, y in pts])
        if len(pts) > 1:
            poly.append(QPointF(*pts[0]))
        path.addPolygon(poly)
    return path


def patch_image(source: np.ndarray, mask: np.ndarray) -> tuple[QImage, tuple[int, int]]:
    """The selected part of ``source`` as an RGBA image cropped to the mask's bounding box.

    Returns the image and the ``(y0, x0)`` of the box in source coordinates.
    """
    ys, xs = lib.bounding_box(mask)
    crop = lib.image.as_float(source[ys, xs])
    if crop.shape[2] == 1:
        crop = np.repeat(crop, 3, axis=2)
    alpha = np.where(mask[ys, xs], 255.0, 0.0)[..., None]
    return to_qimage(np.concatenate([crop[..., :3], alpha], axis=2)), (ys.start, xs.start)


def rescale(source: np.ndarray, mask: np.ndarray, scale: float):
    """Resample the source image and its selection by ``scale``."""
    if abs(scale - 1.0) < 1e-6:
        return source, mask
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    src = cv2.resize(source, None, fx=scale, fy=scale, interpolation=interp)
    m = cv2.resize(mask.astype(np.float32), (src.shape[1], src.shape[0]),
                   interpolation=cv2.INTER_LINEAR) > 0.5
    return src, m
