"""Baselines against which Poisson editing is compared.

* direct cut-and-paste (the "cloning" columns of the paper's figures);
* feathering (alpha blending with a blurred mask, mentioned in the paper's
  introduction);
* multiresolution blending with Laplacian pyramids [Burt and Adelson 1983],
  discussed in the paper's related work;
* OpenCV's implementations of the paper (``cv2.seamlessClone``,
  ``cv2.textureFlattening``, ``cv2.illuminationChange``, ``cv2.colorChange``).

All functions take RGB images on the 0-255 scale and return ``uint8`` RGB.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .editing import Offset, align_source
from .image import as_float, to_uint8


def _full_frame(source: np.ndarray, target_shape: Sequence[int], offset: Offset) -> np.ndarray:
    """The source translated by ``offset`` over the whole destination frame
    (edge-replicated outside the source image)."""
    h, w = target_shape[:2]
    dy, dx = int(offset[0]), int(offset[1])
    sy = np.clip(np.arange(h) - dy, 0, source.shape[0] - 1)
    sx = np.clip(np.arange(w) - dx, 0, source.shape[1] - 1)
    return source[sy[:, None], sx[None, :]]


def _placed_mask(mask: np.ndarray, target_shape: Sequence[int], offset: Offset) -> np.ndarray:
    roi, _, omega = align_source(mask.astype(np.uint8), mask, target_shape, offset, margin=0)
    full = np.zeros(target_shape[:2], dtype=bool)
    full[roi] = omega
    return full


def naive_paste(
    source: np.ndarray, target: np.ndarray, mask: np.ndarray, offset: Offset = (0, 0)
) -> np.ndarray:
    """Direct cut-and-paste of the selected source pixels."""
    roi, g, omega = align_source(np.asarray(source), mask, target.shape, offset)
    out = np.array(to_uint8(target), copy=True)
    view = out[roi]
    view[omega] = to_uint8(g)[omega]
    return out


def feathered_paste(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset = (0, 0),
    radius: float = 6.0,
) -> np.ndarray:
    """Alpha blending with the mask blurred by a Gaussian of standard deviation ``radius``."""
    full = _placed_mask(np.asarray(mask, bool), target.shape, offset)
    alpha = cv2.GaussianBlur(full.astype(np.float64), (0, 0), radius)[..., None]
    src = as_float(_full_frame(np.asarray(source), target.shape, offset))
    out = alpha * src + (1.0 - alpha) * as_float(target)
    return to_uint8(out if np.ndim(target) == 3 else out[..., 0])


def _gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = [img]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _expand(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.pyrUp(img, dstsize=(shape[1], shape[0]))


def pyramid_blend(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset = (0, 0),
    levels: int = 5,
) -> np.ndarray:
    """Multiresolution spline of Burt and Adelson (1983).

    The Laplacian pyramids of source and destination are mixed level by level
    with the Gaussian pyramid of the mask, then collapsed.
    """
    target = np.asarray(target)
    h, w = target.shape[:2]
    levels = int(max(1, min(levels, np.floor(np.log2(min(h, w))) - 2)))
    m = _placed_mask(np.asarray(mask, bool), target.shape, offset).astype(np.float32)
    a = as_float(_full_frame(np.asarray(source), target.shape, offset)).astype(np.float32)
    b = as_float(target).astype(np.float32)
    ga, gb, gm = (_gaussian_pyramid(x, levels) for x in (a, b, m))
    blended = None
    for k in range(levels, -1, -1):
        if k == levels:
            la, lb = ga[k], gb[k]
        else:
            size = ga[k].shape[:2]
            la = ga[k] - _expand(ga[k + 1], size).reshape(ga[k].shape)
            lb = gb[k] - _expand(gb[k + 1], size).reshape(gb[k].shape)
        wk = gm[k].reshape(gm[k].shape[:2] + (1,) * (la.ndim - 2))
        level = wk * la + (1.0 - wk) * lb
        if blended is None:
            blended = level
        else:
            blended = _expand(blended, level.shape[:2]).reshape(level.shape) + level
    out = blended if target.ndim == 3 else blended[..., 0]
    return to_uint8(out)


# --------------------------------------------------------------------------- OpenCV

_CV_CLONE_FLAGS = {
    "normal": cv2.NORMAL_CLONE,
    "mixed": cv2.MIXED_CLONE,
    "monochrome": cv2.MONOCHROME_TRANSFER,
}


def _bgr(img: np.ndarray) -> np.ndarray:
    img = to_uint8(img)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    return np.ascontiguousarray(img[..., ::-1])


def _rgb(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[..., ::-1])


def opencv_seamless_clone(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    offset: Offset = (0, 0),
    mode: str = "normal",
) -> np.ndarray:
    """``cv2.seamlessClone`` with our ``offset`` convention.

    OpenCV places the centre of the bounding box of the mask (ignoring the
    mask's outermost pixel ring) at the point ``p`` of the destination, so
    ``p`` is derived from the offset.  The pasted box must fit inside the
    destination, otherwise OpenCV refuses to run.
    """
    m = np.asarray(mask, dtype=bool).copy()
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        raise ValueError("the selection is empty")
    y0, x0 = int(ys.min()), int(xs.min())
    bh, bw = int(ys.max()) - y0 + 1, int(xs.max()) - x0 + 1
    dy, dx = int(offset[0]), int(offset[1])
    ty, tx = y0 + dy, x0 + dx
    h, w = target.shape[:2]
    if ty < 0 or tx < 0 or ty + bh > h or tx + bw > w:
        raise ValueError("OpenCV needs the pasted bounding box to lie inside the destination")
    center = (tx + bw // 2, ty + bh // 2)
    out = cv2.seamlessClone(
        _bgr(source), _bgr(target), m.astype(np.uint8) * 255, center, _CV_CLONE_FLAGS[mode]
    )
    out = _rgb(out)
    return out if np.ndim(target) == 3 else out[..., 0]


def opencv_texture_flattening(
    image: np.ndarray,
    mask: np.ndarray,
    low_threshold: float = 30,
    high_threshold: float = 45,
    kernel_size: int = 3,
) -> np.ndarray:
    m = np.asarray(mask, dtype=np.uint8) * 255
    return _rgb(cv2.textureFlattening(_bgr(image), m, low_threshold=low_threshold,
                                      high_threshold=high_threshold, kernel_size=kernel_size))


def opencv_illumination_change(
    image: np.ndarray, mask: np.ndarray, alpha: float = 0.2, beta: float = 0.4
) -> np.ndarray:
    m = np.asarray(mask, dtype=np.uint8) * 255
    return _rgb(cv2.illuminationChange(_bgr(image), m, alpha=alpha, beta=beta))


def opencv_color_change(
    image: np.ndarray, mask: np.ndarray, factors: Sequence[float] = (1.5, 0.5, 0.5)
) -> np.ndarray:
    r, g, b = (float(f) for f in factors)
    m = np.asarray(mask, dtype=np.uint8) * 255
    return _rgb(cv2.colorChange(_bgr(image), m, red_mul=r, green_mul=g, blue_mul=b))
