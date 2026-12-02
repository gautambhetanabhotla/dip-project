"""Demo clips for video cloning, synthesised from the still sample images.

    python -m experiments.video_scenes

writes ``samples/video/*.avi``, the key-frame selections in
``samples/video/masks/`` and ``samples/video/presets.json`` (read by the GUI's
video window).  The clips imitate real footage: a virtual camera pans and
zooms over the photographs, the light changes slowly and sensor noise is added.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import lib
from lib.masks import ellipse_mask, rectangle_mask
from lib.video import write_video

from .scenes import SAMPLES, make_derived

VIDEO = SAMPLES / "video"
FRAMES = 72
FPS = 24.0


def _affine(scale: float, angle_deg: float, src_center, dst_center) -> np.ndarray:
    m = cv2.getRotationMatrix2D((float(src_center[0]), float(src_center[1])), angle_deg, scale)
    m[:, 2] += np.asarray(dst_center, float) - np.asarray(src_center, float)
    return m


def _noisy(frame: np.ndarray, rng, sigma: float = 2.0, gain=1.0) -> np.ndarray:
    out = frame.astype(np.float64) * gain + rng.normal(0, sigma, frame.shape)
    return lib.to_uint8(out)


def galaxy_drift(rng) -> list[np.ndarray]:
    """A galaxy drifting and turning slowly through a field of stars (source clip)."""
    hubble = lib.load_image(SAMPLES / "hubble_deep_field.jpg")
    frames = []
    for t in range(FRAMES):
        u = t / (FRAMES - 1)
        center = (110 + 100 * u, 120 + 15 * np.sin(2 * np.pi * u))
        m = _affine(1.6, 6 * u, (120, 400), center)
        frame = cv2.warpAffine(hubble, m, (320, 240), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)
        frames.append(_noisy(frame, rng, 1.5))
    return frames


def rocket_dusk(rng) -> list[np.ndarray]:
    """The launch pad filmed with a slow zoom while the light fades (target clip)."""
    rocket = lib.load_image(SAMPLES / "rocket.jpg")
    frames = []
    for t in range(FRAMES):
        u = t / (FRAMES - 1)
        m = _affine(0.75 * (1 + 0.06 * u), 0.0, (330 + 10 * u, 200), (240, 160))
        frame = cv2.warpAffine(rocket, m, (480, 320), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)
        frames.append(_noisy(frame, rng, 2.0, gain=1.0 - 0.12 * u))
    return frames


def brick_pan(rng) -> list[np.ndarray]:
    """A brick wall filmed with a panning camera and a moving light (target clip)."""
    brick = lib.load_image(SAMPLES / "derived" / "brick_orange.png")
    frames = []
    xs = np.arange(400)
    for t in range(FRAMES):
        u = t / (FRAMES - 1)
        x0, y0 = 20 + 80 * u, 40 + 30 * u
        crop = cv2.warpAffine(brick, np.array([[1.0, 0, -x0], [0, 1.0, -y0]]), (400, 300),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        light = 0.85 + 0.25 * np.exp(-(((xs - (100 + 200 * u)) / 150.0) ** 2))
        frames.append(_noisy(crop, rng, 2.0, gain=light[None, :, None]))
    return frames


def write_video_presets() -> dict:
    make_derived()
    (VIDEO / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    write_video(VIDEO / "galaxy_drift.avi", galaxy_drift(rng), FPS)
    write_video(VIDEO / "rocket_dusk.avi", rocket_dusk(rng), FPS)
    write_video(VIDEO / "brick_pan.avi", brick_pan(rng), FPS)
    lib.save_mask(VIDEO / "masks" / "galaxy.png", ellipse_mask((240, 320), (110, 120), (58, 52)))
    text_shape = lib.load_image(SAMPLES / "derived" / "handwriting_blue.png").shape
    lib.save_mask(VIDEO / "masks" / "handwriting.png", rectangle_mask(text_shape, (2, 20), (300, 95)))
    presets = {
        "galaxy_launch": {
            "title": "A drifting galaxy over the launch pad",
            "source": "video/galaxy_drift.avi", "target": "video/rocket_dusk.avi",
            "source_mask": "video/masks/galaxy.png", "key_frame": 0, "offset": [-60, 40],
            "tracker": "klt", "smooth": 2, "placement": "follow",
            "blend": "poisson", "mode": "seamless", "temporal": "average",
            "description": "A galaxy tracked with KLT features is cloned into a zooming, darkening "
                           "shot of the launch pad. It passes over the rocket and a tower, so the "
                           "correction changes from frame to frame.",
        },
        "writing_wall": {
            "title": "Handwriting on a panning brick wall",
            "source": "derived/handwriting_blue.png", "target": "video/brick_pan.avi",
            "source_mask": "video/masks/handwriting.png", "key_frame": 0, "offset": [80, 48],
            "tracker": "static", "smooth": 0, "placement": "target",
            "blend": "poisson", "mode": "mixed", "temporal": "regularized",
            "description": "A still image is mixed-cloned onto a wall filmed by a panning camera; "
                           "the destination is tracked so the writing sticks to the wall.",
        },
    }
    (VIDEO / "presets.json").write_text(json.dumps(presets, indent=2) + "\n")
    return presets


def load_video_presets() -> dict:
    path = VIDEO / "presets.json"
    if not path.exists():
        return write_video_presets()
    return json.loads(path.read_text())


if __name__ == "__main__":
    for key, p in write_video_presets().items():
        print(f"{key:16s} {p['title']}")
    for f in sorted(Path(VIDEO).glob("*.avi")):
        print(f"{f.name:20s} {f.stat().st_size / 1e6:5.1f} MB")
