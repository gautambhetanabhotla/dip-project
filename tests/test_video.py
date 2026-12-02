"""Video I/O, tracking and temporally coherent cloning."""

import threading

import cv2
import numpy as np
import pytest

from lib import tracking
from lib.masks import disk_mask
from lib.video import Cancelled, Clip, load_clip, write_video
from lib.video_editing import (
    BLENDS,
    VideoSettings,
    composite_frame,
    composite_video,
    supported_modes,
    supported_temporal,
)


def texture(shape, seed=0, blur=2.0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, shape), (0, 0), blur)
    img = (img - img.min()) / (img.max() - img.min()) * 200 + 25
    return img.astype(np.uint8)


def moving_clip(n=8, shift=(1, 2), shape=(64, 80)):
    """A textured disk moving by ``shift = (dy, dx)`` pixels per frame over a flat field."""
    base = texture(shape + (3,), seed=1)
    frames = []
    for t in range(n):
        f = np.full(shape + (3,), 90, np.uint8)
        m = disk_mask(shape, (30 + shift[1] * t, 28 + shift[0] * t), 12)
        moved = np.roll(np.roll(base, shift[0] * t, axis=0), shift[1] * t, axis=1)
        f[m] = moved[m]
        frames.append(f)
    return Clip(frames, 24.0), disk_mask(shape, (30, 28), 16)


def flickering_target(n=8, shape=(64, 80), noise=6.0, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    base = np.stack([60 + yy, 120 + 0.5 * xx, 160 - 0.4 * yy], -1)
    frames = [np.clip(base + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8)
              for _ in range(n)]
    return Clip(frames, 24.0)


def test_video_round_trip(tmp_path):
    clip, _ = moving_clip(5)
    write_video(tmp_path / "a.avi", clip.frames, 12.0, quality=100)
    back = load_clip(tmp_path / "a.avi")
    assert back.n == 5 and back.shape == clip.shape and back.fps == pytest.approx(12.0)
    assert np.abs(back.frames[2].astype(int) - clip.frames[2].astype(int)).mean() < 6
    still = load_clip(__import__("pathlib").Path("samples/astronaut.png"))
    assert still.is_still and still.frame(10) is still.frames[0]


@pytest.mark.parametrize("method", ["template", "klt", "flow"])
def test_trackers_recover_translation(method):
    clip, mask = moving_clip(8, shift=(1, 2))
    trk = tracking.track(clip.frames, mask, key=0, method=method)
    for t in range(clip.n):
        np.testing.assert_allclose(trk.displacement(t), (2 * t, t), atol=0.6)
    assert trk.masks[5].sum() > 0.7 * mask.sum()


def test_tracking_backwards_from_a_middle_key_frame():
    clip, mask = moving_clip(8, shift=(1, 2))
    mid = np.roll(np.roll(mask, 4, axis=0), 8, axis=1)  # the selection at frame 4
    trk = tracking.track(clip.frames, mid, key=4, method="klt")
    np.testing.assert_allclose(trk.displacement(0), (-8, -4), atol=0.6)
    np.testing.assert_allclose(trk.between(0, 4)[:2, 2], (8, 4), atol=0.6)


def test_static_track_and_placements():
    _, mask = moving_clip(1)
    trk = tracking.static_track(mask, 5)
    assert all(np.array_equal(m, mask) for m in trk.masks)
    clip, mask = moving_clip(6, shift=(1, 2))
    moving = tracking.track(clip.frames, mask, method="klt")
    follow = tracking.placement_offsets(moving, (3, 4), "follow")
    fixed = tracking.placement_offsets(moving, (3, 4), "fixed")
    assert follow == [(3, 4)] * 6
    assert fixed[0] == (3, 4) and fixed[5] == (3 - 5, 4 - 10)
    still = tracking.static_track(mask, 6)  # a still subject stuck to the moving destination
    target = tracking.placement_offsets(still, (3, 4), "target", moving)
    assert target[5] == (3 + 5, 4 + 10)


@pytest.mark.parametrize("blend", list(BLENDS))
def test_every_method_and_temporal_strategy_runs(blend):
    src, mask = moving_clip(5)
    dst = flickering_target(5)
    trk = tracking.track(src.frames, mask, method="template")
    offs = tracking.placement_offsets(trk, (4, 6), "follow")
    for mode in supported_modes(blend):
        for temporal in supported_temporal(blend):
            s = VideoSettings(blend=blend, mode=mode, temporal=temporal, sweeps=2, history=3)
            res = composite_video(src, dst, trk, offs, s)
            assert len(res.frames) == 5 and res.frames[0].shape == dst.shape
            assert res.stats["frames"] == 5 and np.isfinite(res.stats["seam"])


def test_membrane_methods_leave_the_outside_untouched():
    src, mask = moving_clip(4)
    dst = flickering_target(4)
    trk = tracking.static_track(mask, 4)
    offs = [(4, 6)] * 4
    for temporal in ("none", "average", "regularized", "spatiotemporal"):
        res = composite_video(src, dst, trk, offs, VideoSettings(temporal=temporal, metrics=False))
        placed = np.roll(np.roll(mask, 4, 0), 6, 1)
        assert np.array_equal(res.frames[2][~placed], dst.frames[2][~placed])


def test_temporal_strategies_reduce_flicker():
    """A still subject on a noisy destination: per-frame cloning flickers."""
    src = Clip([texture((64, 80, 3), seed=5)])
    dst = flickering_target(10, noise=8.0)
    mask = disk_mask((64, 80), (40, 32), 18)
    trk = tracking.static_track(mask, 10)
    offs = [(0, 0)] * 10
    flicker = {}
    for temporal, kw in (("none", {}), ("average", {}), ("regularized", {"lam": 1.0}),
                         ("spatiotemporal", {"lam": 1.0})):
        res = composite_video(src, dst, trk, offs, VideoSettings(temporal=temporal, **kw))
        flicker[temporal] = res.stats["flicker"]
    for temporal in ("average", "regularized", "spatiotemporal"):
        assert flicker[temporal] < 0.8 * flicker["none"], flicker


def test_static_scene_is_a_fixed_point():
    """With nothing changing over time every strategy gives the per-frame result."""
    src = Clip([texture((48, 60, 3), seed=2)])
    dst = Clip([flickering_target(1, (48, 60)).frames[0]] * 4)
    mask = disk_mask((48, 60), (30, 24), 12)
    trk = tracking.static_track(mask, 4)
    offs = [(0, 0)] * 4
    ref = composite_video(src, dst, trk, offs, VideoSettings(metrics=False)).frames
    for temporal in ("average", "regularized", "spatiotemporal"):
        out = composite_video(src, dst, trk, offs,
                              VideoSettings(temporal=temporal, metrics=False)).frames
        for a, b in zip(out, ref):
            assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_zero_temporal_weight_is_frame_by_frame():
    src, mask = moving_clip(4)
    dst = flickering_target(4)
    trk = tracking.track(src.frames, mask, method="template")
    offs = tracking.placement_offsets(trk, (2, 3), "follow")
    ref = composite_video(src, dst, trk, offs, VideoSettings(metrics=False)).frames
    for temporal in ("regularized", "spatiotemporal"):
        out = composite_video(src, dst, trk, offs,
                              VideoSettings(temporal=temporal, lam=0.0, metrics=False)).frames
        assert all(np.array_equal(a, b) for a, b in zip(out, ref))


def test_preview_frame_matches_processing():
    src, mask = moving_clip(4)
    dst = flickering_target(4)
    trk = tracking.track(src.frames, mask, method="template")
    offs = tracking.placement_offsets(trk, (2, 3), "follow")
    for blend in ("poisson", "mvc", "pyramid"):
        s = VideoSettings(blend=blend, metrics=False)
        video = composite_video(src, dst, trk, offs, s).frames
        frame, info = composite_frame(src, dst, trk, offs, 2, s)
        assert np.array_equal(frame, video[2]) and info["ms"] > 0


def test_invalid_combinations_are_rejected():
    for s in (VideoSettings(blend="mvc", temporal="spatiotemporal"),
              VideoSettings(blend="pyramid", temporal="average")):
        with pytest.raises(ValueError):
            s.validate()


def test_cancellation():
    src, mask = moving_clip(6)
    dst = flickering_target(6)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        composite_video(src, dst, tracking.static_track(mask, 6), [(0, 0)] * 6,
                        VideoSettings(), cancel=cancel)
    with pytest.raises(Cancelled):
        tracking.track(src.frames, mask, method="klt", cancel=cancel)


@pytest.mark.parametrize("temporal", ["none", "average", "blind"])
def test_mvc_mixed_video(temporal):
    """MVC mixed cloning runs in video; without temporal coherence it is the image result."""
    import lib

    assert "mixed" in supported_modes("mvc")
    src, mask = moving_clip(4)
    dst = flickering_target(4)
    trk = tracking.track(src.frames, mask, method="template")
    offs = tracking.placement_offsets(trk, (2, 3), "follow")
    s = VideoSettings(blend="mvc", mode="mixed", temporal=temporal, metrics=True)
    result = composite_video(src, dst, trk, offs, s)
    assert len(result.frames) == 4 and np.isfinite(result.stats["seam"])
    frame, _ = composite_frame(src, dst, trk, offs, 2, s)
    if temporal == "none":
        assert np.array_equal(frame, result.frames[2])
        still = lib.mixed_clone(src.frame(2), dst.frame(2), trk.masks[2], offs[2], solver="mvc")
        assert np.abs(frame.astype(int) - still.image.astype(int)).max() <= 1
