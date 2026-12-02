"""Video clips: reading, writing and treating still images as clips.

Frames are ``uint8`` RGB arrays, like images everywhere else in :mod:`lib`.
Whole clips are held in memory, so long or large videos should be shortened
or downscaled when they are read (``max_frames``, ``max_width``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .image import load_image, to_uint8

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".gif"}


class Cancelled(Exception):
    """Raised when a long video computation is cancelled by the caller."""


def check_cancel(cancel) -> None:
    """Raise :class:`Cancelled` if ``cancel`` (a ``threading.Event`` or None) is set."""
    if cancel is not None and cancel.is_set():
        raise Cancelled()


@dataclass
class Clip:
    """A sequence of frames.  A clip with one frame stands for a still image."""

    frames: list[np.ndarray]
    fps: float = 24.0
    path: str | None = None

    @property
    def n(self) -> int:
        """Number of frames."""
        return len(self.frames)

    @property
    def is_still(self) -> bool:
        """True for a single image (it is reused for every frame)."""
        return len(self.frames) == 1

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of one frame."""
        return self.frames[0].shape

    def frame(self, t: int) -> np.ndarray:
        """Frame ``t`` (a still image returns its only frame for every ``t``)."""
        return self.frames[0] if self.is_still else self.frames[min(max(t, 0), self.n - 1)]

    def nbytes(self) -> int:
        """Memory used by the frames."""
        return sum(f.nbytes for f in self.frames)


def is_video_path(path: str | Path) -> bool:
    """True if the file extension is a known video container."""
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def _resize(frame: np.ndarray, max_width: int | None) -> np.ndarray:
    if max_width and frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        size = (max_width, max(1, int(round(frame.shape[0] * scale))))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return frame


def read_video(path: str | Path, *, max_frames: int | None = None, max_width: int | None = None,
               start: int = 0, step: int = 1) -> Clip:
    """Read frames ``start, start + step, ...`` of a video file as RGB arrays."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames: list[np.ndarray] = []
    index = 0
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if index >= start and (index - start) % step == 0:
                frames.append(_resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), max_width))
            index += 1
    finally:
        cap.release()
    if not frames:
        raise OSError(f"no frames could be read from {path}")
    return Clip(frames, fps / step, str(path))


def load_clip(path: str | Path, *, max_frames: int | None = None,
              max_width: int | None = None) -> Clip:
    """A video file as a clip, or an image file as a one-frame clip."""
    if is_video_path(path):
        return read_video(path, max_frames=max_frames, max_width=max_width)
    return Clip([_resize(load_image(path), max_width)], 24.0, str(path))


def write_video(path: str | Path, frames: Sequence[np.ndarray], fps: float = 24.0,
                quality: int = 95) -> None:
    """Write RGB frames to ``.mp4`` (MPEG-4 part 2) or ``.avi`` (Motion JPEG).

    ``quality`` (0-100) applies to Motion JPEG.  Odd frame sizes are cropped
    by one pixel, which some encoders require.
    """
    if not frames:
        raise ValueError("no frames to write")
    path = Path(path)
    h, w = frames[0].shape[:2]
    h, w = h - h % 2, w - w % 2
    mjpeg = path.suffix.lower() == ".avi"
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if mjpeg else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise OSError(f"could not open a video writer for {path}")
    if mjpeg:
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, float(quality))
    try:
        for frame in frames:
            img = to_uint8(frame)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            writer.write(np.ascontiguousarray(cv2.cvtColor(img[:h, :w], cv2.COLOR_RGB2BGR)))
    finally:
        writer.release()
