"""Following a loosely selected subject through a video.

Poisson and mean-value cloning only need a *loose* selection around the
subject, so it is enough to move the key-frame selection with the subject.
The motion between consecutive frames is estimated with one of:

* ``static``   - no motion;
* ``template`` - normalised cross-correlation of the subject's core
  (translation);
* ``klt``      - Shi-Tomasi corners tracked by pyramidal Lucas-Kanade with a
  forward-backward check, and a RANSAC similarity fit (translation, rotation,
  scale);
* ``flow``     - dense Farneback optical flow; the selection is warped by the
  flow (so it may deform) and a robust similarity is fitted for the motion.

Motions are accumulated forwards and backwards from the key frame; for the
rigid trackers they can be smoothed over time to remove jitter, which
otherwise shows up as flicker of the cloning correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np

from .video import check_cancel

TRACKERS = {
    "static": "No tracking",
    "template": "Template matching (translation)",
    "klt": "KLT features (similarity)",
    "flow": "Dense optical flow (deforming)",
}

PLACEMENTS = {
    "follow": "Follow the subject's motion",
    "fixed": "Keep the subject in place",
    "target": "Stick to the destination",
}

Progress = Callable[[int, int], None]


def _h(m: np.ndarray) -> np.ndarray:
    """2x3 affine -> 3x3 homogeneous matrix."""
    return np.vstack([m, [0.0, 0.0, 1.0]])


def _translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


@dataclass
class Track:
    """Per-frame selections and motions of a tracked subject.

    ``motion[t]`` is a 3x3 affine matrix (acting on homogeneous ``(x, y, 1)``)
    that maps key-frame coordinates to frame ``t``.
    """

    masks: list[np.ndarray]
    motion: list[np.ndarray]
    key: int
    method: str

    @property
    def n(self) -> int:
        """Number of frames."""
        return len(self.masks)

    def between(self, s: int, t: int) -> np.ndarray:
        """Affine map from frame ``s`` coordinates to frame ``t`` coordinates."""
        return self.motion[t] @ np.linalg.inv(self.motion[s])

    def anchor(self) -> np.ndarray:
        """Centroid ``(x, y)`` of the key-frame selection."""
        ys, xs = np.nonzero(self.masks[self.key])
        return np.array([xs.mean(), ys.mean()])

    def displacement(self, t: int) -> np.ndarray:
        """Displacement ``(dx, dy)`` of the key-frame centroid at frame ``t``."""
        c = self.anchor()
        return (self.motion[t] @ np.r_[c, 1.0])[:2] - c


def static_track(mask: np.ndarray, n: int, key: int = 0) -> Track:
    """A subject that does not move."""
    mask = np.asarray(mask, bool)
    return Track([mask] * n, [np.eye(3)] * n, key, "static")


# --------------------------------------------------------------------------- pairwise motion


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame


def _core(mask: np.ndarray) -> np.ndarray:
    """The inner part of a loose selection (mostly the subject, little background)."""
    area = int(mask.sum())
    r = max(1, int(0.12 * np.sqrt(area)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(mask.astype(np.uint8), kernel) > 0
    return core if core.sum() >= 0.1 * area else mask


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _template_motion(prev: np.ndarray, nxt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Translation of the subject's core by normalised cross-correlation."""
    y0, y1, x0, x1 = _bbox(_core(mask))
    tpl = prev[y0:y1, x0:x1]
    th, tw = tpl.shape
    r = max(8, int(0.5 * max(th, tw)))
    h, w = nxt.shape
    wy0, wy1 = max(0, y0 - r), min(h, y1 + r)
    wx0, wx1 = max(0, x0 - r), min(w, x1 + r)
    window = nxt[wy0:wy1, wx0:wx1]
    if window.shape[0] < th or window.shape[1] < tw or th < 4 or tw < 4:
        return np.eye(3)
    res = cv2.matchTemplate(window, tpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, (lx, ly) = cv2.minMaxLoc(res)
    # sub-pixel refinement with a parabola through the peak and its neighbours
    def refine(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-9 else 0.5 * (a - c) / den
    sx = refine(res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]) if 0 < lx < res.shape[1] - 1 else 0
    sy = refine(res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]) if 0 < ly < res.shape[0] - 1 else 0
    return _translation(wx0 + lx + sx - x0, wy0 + ly + sy - y0)


def _similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    if len(src) < 4:
        return None
    m, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5, maxIters=2000,
                                             confidence=0.995)
    if m is None or inliers is None or inliers.sum() < 4:
        return None
    return _h(m)


def _klt_motion(prev: np.ndarray, nxt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    core = _core(mask)
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.005, minDistance=4,
                                  mask=core.astype(np.uint8) * 255, blockSize=5)
    if pts is None or len(pts) < 6:
        return _template_motion(prev, nxt, mask)
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, nxt, pts, None, **lk)
    p0, st0, _ = cv2.calcOpticalFlowPyrLK(nxt, prev, p1, None, **lk)
    good = (st1.ravel() == 1) & (st0.ravel() == 1) & (np.linalg.norm(p0 - pts, axis=2).ravel() < 1.0)
    m = _similarity(pts[good].reshape(-1, 2), p1[good].reshape(-1, 2))
    return m if m is not None else _template_motion(prev, nxt, mask)


def _fill(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=-1)
    return out > 0


def _flow_motion(prev: np.ndarray, nxt: np.ndarray, mask: np.ndarray):
    """Similarity motion and the flow-warped selection in the next frame."""
    y0, y1, x0, x1 = _bbox(mask)
    h, w = prev.shape
    pad = 24 + max(y1 - y0, x1 - x0) // 3
    cy0, cy1, cx0, cx1 = max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)
    a, b = prev[cy0:cy1, cx0:cx1], nxt[cy0:cy1, cx0:cx1]
    params = (None, 0.5, 4, 21, 3, 5, 1.1, 0)
    fwd = cv2.calcOpticalFlowFarneback(a, b, *params)
    bwd = cv2.calcOpticalFlowFarneback(b, a, *params)
    core = _core(mask)[cy0:cy1, cx0:cx1]
    ys, xs = np.nonzero(core)
    if len(ys) > 2000:
        pick = np.random.default_rng(0).choice(len(ys), 2000, replace=False)
        ys, xs = ys[pick], xs[pick]
    src = np.column_stack([xs, ys]).astype(np.float32)
    dst = src + fwd[ys, xs]
    m = _similarity(src, dst)
    m = _translation(*np.median(dst - src, axis=0)) if m is None else m
    m = _translation(cx0, cy0) @ m @ _translation(-cx0, -cy0)
    gy, gx = np.mgrid[0:b.shape[0], 0:b.shape[1]].astype(np.float32)
    warped = cv2.remap(mask[cy0:cy1, cx0:cx1].astype(np.float32), gx + bwd[..., 0],
                       gy + bwd[..., 1], cv2.INTER_LINEAR) > 0.5
    new = np.zeros_like(mask)
    new[cy0:cy1, cx0:cx1] = warped
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    new = _fill(cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0)
    return m, (new if new.sum() > 0.25 * mask.sum() else
               warp_mask(mask, m))


def warp_mask(mask: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply the 3x3 affine ``m`` to a selection (nearest neighbour)."""
    h, w = mask.shape
    return cv2.warpAffine(mask.astype(np.uint8), m[:2], (w, h), flags=cv2.INTER_NEAREST) > 0


# --------------------------------------------------------------------------- tracking


def _similarity_params(m: np.ndarray) -> np.ndarray:
    return np.array([m[0, 0], m[1, 0], m[0, 2], m[1, 2]])  # a, b, tx, ty


def _from_params(p: np.ndarray) -> np.ndarray:
    a, b, tx, ty = p
    return np.array([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]])


def track(frames: Sequence[np.ndarray], mask: np.ndarray, *, key: int = 0,
          method: str = "klt", smooth: int = 0, progress: Progress | None = None,
          cancel=None) -> Track:
    """Propagate the selection ``mask`` drawn on frame ``key`` to every frame.

    ``smooth`` is the radius (in frames) of a moving average applied to the
    similarity parameters of the rigid trackers.
    """
    mask = np.asarray(mask, bool)
    n = len(frames)
    if method == "static" or n == 1:
        return static_track(mask, n, key)
    if method not in TRACKERS:
        raise ValueError(f"unknown tracker {method!r}")
    pair = {"template": _template_motion, "klt": _klt_motion}.get(method)
    gray: dict[int, np.ndarray] = {}

    def g(t: int) -> np.ndarray:
        if t not in gray:
            gray[t] = _gray(frames[t])
        return gray[t]

    motion: list[np.ndarray | None] = [None] * n
    masks: list[np.ndarray | None] = [None] * n
    motion[key], masks[key] = np.eye(3), mask
    order = [(t, t - 1) for t in range(key + 1, n)] + [(t, t + 1) for t in range(key - 1, -1, -1)]
    for done, (t, s) in enumerate(order, 1):
        check_cancel(cancel)
        if method == "flow":
            m, masks[t] = _flow_motion(g(s), g(t), masks[s])
        else:
            m = pair(g(s), g(t), masks[s])
            masks[t] = warp_mask(mask, m @ motion[s])
        motion[t] = m @ motion[s]
        if not masks[t].any():  # lost the subject: keep the previous selection
            masks[t], motion[t] = masks[s], motion[s]
        if progress:
            progress(done, len(order))
    if smooth > 0 and method != "flow":
        params = np.array([_similarity_params(m) for m in motion])
        smoothed = np.empty_like(params)
        for t in range(n):
            # symmetric window that shrinks near the ends (no bias for uniform motion)
            r = min(smooth, t, n - 1 - t)
            smoothed[t] = params[t - r:t + r + 1].mean(axis=0)
        motion = [_from_params(p) for p in smoothed]
        masks = [warp_mask(mask, m) for m in motion]
    return Track(list(masks), list(motion), key, method)


def placement_offsets(source_track: Track, offset: Sequence[int], mode: str = "follow",
                      target_track: Track | None = None) -> list[tuple[int, int]]:
    """Integer offsets ``(dy, dx)`` that place the tracked subject in each target frame.

    ``offset`` is the placement chosen at the key frame.  ``follow`` keeps it,
    so the subject moves as in the source; ``fixed`` cancels the subject's
    displacement; ``target`` additionally follows the motion of the target
    region (``target_track``).
    """
    dy, dx = int(offset[0]), int(offset[1])
    out = []
    for t in range(source_track.n):
        if mode == "follow":
            out.append((dy, dx))
            continue
        ddx, ddy = source_track.displacement(t)
        oy, ox = dy - ddy, dx - ddx
        if mode == "target" and target_track is not None:
            tdx, tdy = target_track.displacement(min(t, target_track.n - 1))
            oy, ox = oy + tdy, ox + tdx
        out.append((int(round(oy)), int(round(ox))))
    return out
