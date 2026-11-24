"""Image I/O and colour helpers.

Conventions used throughout :mod:`lib`:

* Images are NumPy arrays in **RGB** channel order with shape ``(H, W, C)`` or
  ``(H, W)`` for grayscale.
* Intensities live on the **0-255 scale**.  ``uint8`` inputs are converted to
  ``float64`` for processing.  Editing functions return images with the same
  dtype as their input (``uint8`` results are rounded and clipped).
* Masks are boolean ``(H, W)`` arrays; ``True`` marks pixels of the selection.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

#: ITU-R BT.601 luma weights (identical to OpenCV's ``COLOR_RGB2GRAY``).
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file as an ``uint8`` RGB array of shape ``(H, W, 3)``.

    Grayscale files are expanded to three channels and alpha is discarded.
    """
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(path: str | Path, threshold: int = 127) -> np.ndarray:
    """Load a mask image (white = selected) as a boolean ``(H, W)`` array.

    For RGBA files with a non-trivial alpha channel the alpha channel is used.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"could not read mask: {path}")
    if img.ndim == 3:
        if img.shape[2] == 4 and img[..., 3].min() < 255:
            img = img[..., 3]
        else:
            img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:  # 16-bit masks
        img = (img.astype(np.float64) / np.iinfo(img.dtype).max * 255).astype(np.uint8)
    return img > threshold


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Save an RGB (or grayscale) image; float images are rounded and clipped."""
    img = to_uint8(image)
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise OSError(f"could not encode image as {ext}")
    buf.tofile(str(path))


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    """Save a boolean mask as a black/white PNG."""
    save_image(path, np.where(np.asarray(mask, bool), 255, 0).astype(np.uint8))


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Round and clip an image on the 0-255 scale to ``uint8``."""
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return image
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def as_float(image: np.ndarray) -> np.ndarray:
    """Return ``image`` as a ``float64`` array with an explicit channel axis."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3:
        raise ValueError(f"expected an (H, W) or (H, W, C) image, got shape {image.shape}")
    return image


def cast_like(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Convert float ``values`` (with channel axis) to ``reference``'s dtype and rank."""
    if reference.ndim == 2 and values.ndim == 3:
        values = values[..., 0]
    if reference.dtype == np.uint8:
        return to_uint8(values)
    return values.astype(reference.dtype, copy=False)


def luminance(image: np.ndarray) -> np.ndarray:
    """BT.601 luminance of an RGB image as a float ``(H, W)`` array."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[..., 0]
    return image[..., :3] @ LUMA_WEIGHTS


def gray3(image: np.ndarray) -> np.ndarray:
    """Luminance replicated over the channels of ``image`` (float64, 3D)."""
    image = as_float(image)
    lum = luminance(image)
    return np.repeat(lum[..., None], image.shape[2], axis=2)


def tile_image(image: np.ndarray, rows: int = 2, cols: int = 2) -> np.ndarray:
    """Repeat ``image`` on a ``rows x cols`` grid (used to inspect tileability)."""
    reps = (rows, cols) + (1,) * (np.ndim(image) - 2)
    return np.tile(image, reps)
