"""Smoke tests of the Qt editor (run headless with the offscreen platform)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from gui.main_window import MainWindow  # noqa: E402
from gui.operations import OPERATIONS, run_operation  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app):
    w = MainWindow()
    w.live_check.setChecked(False)
    yield w
    w.close()


def test_every_preset_computes(window):
    assert window._presets, "samples/presets.json should define examples"
    for key, preset in window._presets.items():
        window.load_preset(key)
        result = window.run_sync()
        assert result is not None, key
        assert result.n_unknowns > 0, key
        if preset["operation"] != "tile":
            assert result.image.shape == window.target.shape, key
            assert window.displayed_image() is result.image


def test_clone_drag_commit_undo(window):
    window.load_preset("galaxy_sky")
    before = window.target
    first = window.run_sync()
    window.target_canvas.patch.moveBy(20, 15)  # drag the patch
    assert window.offset() == (tuple(window._presets["galaxy_sky"]["offset"])[0] + 15,
                               tuple(window._presets["galaxy_sky"]["offset"])[1] + 20)
    second = window.run_sync()
    assert second.solve_info.cached  # same Ω: the factorisation is reused
    assert not np.array_equal(first.image, second.image)
    window.commit()
    assert window.undo_stack and window.undo_stack[-1] is before
    window.undo()
    assert window.target is before


def test_scale_changes_the_number_of_unknowns(window):
    window.load_preset("galaxy_sky")
    n1 = window.run_sync().n_unknowns
    window._param_widgets["scale"].setValue(0.5)
    n2 = window.run_sync().n_unknowns
    assert n2 < 0.4 * n1


def _patch_centre(window):
    patch = window.target_canvas.patch
    return patch.mapToScene(patch.boundingRect().center())


def test_resize_patch_keeps_its_centre(window):
    window.load_preset("galaxy_sky")
    n1 = window.run_sync().n_unknowns
    c1 = _patch_centre(window)
    window.scale_source_by(1.5)  # e.g. the + shortcut or Ctrl+wheel
    assert window.params()["scale"] == pytest.approx(1.5)
    c2 = _patch_centre(window)
    assert abs(c2.x() - c1.x()) <= 1.5 and abs(c2.y() - c1.y()) <= 1.5
    n2 = window.run_sync().n_unknowns
    assert 1.8 < n2 / n1 < 2.7  # area grows like scale²
    window.act_reset_scale.trigger()
    assert window.params()["scale"] == pytest.approx(1.0)
    window.set_source_scale(100.0)  # clamped to the parameter's range
    assert window.params()["scale"] == pytest.approx(4.0)
    window.act_shrink.trigger()
    assert window.params()["scale"] == pytest.approx(4.0 / 1.1, abs=0.01)


def test_drag_corner_handle_resizes_patch(window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    window.show()
    window.load_preset("galaxy_sky")
    canvas = window.target_canvas
    canvas.fit()
    patch = canvas.patch
    centre = _patch_centre(window)
    handle = patch.handles()[3]  # bottom-right
    start = canvas.mapFromScene(patch.mapToScene(handle.center()))
    c = canvas.mapFromScene(centre)
    # drag the corner halfway towards the centre: half the size
    end = QPoint((start.x() + c.x()) // 2, (start.y() + c.y()) // 2)
    vp = canvas.viewport()
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(vp, end)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    assert window.params()["scale"] == pytest.approx(0.5, abs=0.06)
    moved = _patch_centre(window)
    assert abs(moved.x() - centre.x()) <= 2 and abs(moved.y() - centre.y()) <= 2


def test_resize_is_ignored_without_a_patch(window):
    window.op_combo.setCurrentIndex(window.op_combo.findData("flatten"))
    window.scale_source_by(2.0)  # no source scale for selection-editing tools: no error
    assert "scale" not in window.params()


def test_run_operation_matches_library(rng=np.random.default_rng(0)):
    img = rng.uniform(0, 255, (40, 40, 3)).astype(np.uint8)
    mask = np.zeros((40, 40), bool)
    mask[10:30, 12:28] = True
    for key, op in OPERATIONS.items():
        params = {p.key: p.default for p in op.params}
        if op.needs_source:
            res = run_operation(key, target=img, source=img, source_mask=mask, params=params)
        else:
            res = run_operation(key, target=img, target_mask=mask, params=params)
        assert res.n_unknowns > 0


def test_mvc_is_offered_only_for_gradient_operations(window):
    window.load_preset("galaxy_sky")
    window.solver_combo.setCurrentIndex(window.solver_combo.findData("mvc"))
    result = window.run_sync()
    assert result.solve_info.method == "mvc"
    window.op_combo.setCurrentIndex(window.op_combo.findData("flatten"))
    assert window.solver_combo.currentData() == "direct"
    mvc_row = window.solver_combo.findData("mvc")
    assert not window.solver_combo.model().item(mvc_row).isEnabled()


def _clips():
    from lib.video import Clip

    rng = np.random.default_rng(0)
    base = (rng.uniform(40, 200, (60, 80, 3))).astype(np.uint8)
    source = Clip([np.roll(base, t, axis=1) for t in range(6)])
    target = Clip([np.full((70, 90, 3), 100 + 5 * t, np.uint8) for t in range(6)])
    return source, target


@pytest.fixture
def video_window(app):
    from gui.video_window import VideoWindow

    w = VideoWindow()
    w.live_check.setChecked(False)
    yield w
    w.close()


def test_video_window_processes_every_temporal_strategy(video_window):
    w = video_window
    source, target = _clips()
    w.set_source(source)
    w.set_target(target)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 25:50] = True
    w.source_canvas.set_mask(mask, notify=True)  # as if drawn with the rectangle tool
    assert w.selection is not None and w.offset_key == (0, 0)
    w.tracker_combo.setCurrentIndex(w.tracker_combo.findData("template"))
    for blend in ("poisson", "mvc", "pyramid"):
        w.blend_combo.setCurrentIndex(w.blend_combo.findData(blend))
        for i in range(w.temporal_combo.count()):
            w.temporal_combo.setCurrentIndex(i)
            result = w.run_sync()
            assert len(result.frames) == 6
    assert w.track.method == "template"


def test_video_window_mvc_mixed_controls(video_window):
    w = video_window
    source, target = _clips()
    w.set_source(source)
    w.set_target(target)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 25:50] = True
    w.source_canvas.set_mask(mask, notify=True)
    w.tracker_combo.setCurrentIndex(w.tracker_combo.findData("template"))
    w.blend_combo.setCurrentIndex(w.blend_combo.findData("mvc"))
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("seamless"))
    assert not w.blend_form.isRowVisible(w.detail_sigma_spin)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("mixed"))
    assert w.blend_form.isRowVisible(w.detail_sigma_spin)
    w.detail_sigma_spin.setValue(0.0)
    s = w.settings()
    assert s.mode == "mixed" and s.mixed_detail_sigma == 0.0
    raw = w.run_sync().frames
    w.detail_sigma_spin.setValue(8.0)
    two_band = w.run_sync().frames
    assert len(raw) == 6 and any(not np.array_equal(a, b) for a, b in zip(raw, two_band))
    assert not w.blend_form.isRowVisible(w.soft_check)
    w.blend_combo.setCurrentIndex(w.blend_combo.findData("poisson"))
    assert not w.blend_form.isRowVisible(w.detail_sigma_spin)
    from lib.video import Clip

    rng = np.random.default_rng(1)  # a textured destination, so both gradients matter
    w.set_target(Clip([rng.uniform(60, 200, (70, 90, 3)).astype(np.uint8) for _ in range(6)]))
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("mixed"))
    assert w.blend_form.isRowVisible(w.soft_check)
    assert not w.blend_form.isRowVisible(w.soft_sharpness_spin)
    hard = w.run_sync().frames
    w.soft_check.setChecked(True)
    assert w.blend_form.isRowVisible(w.soft_sharpness_spin) and w.settings().mixed_soft
    soft = w.run_sync().frames
    assert any(not np.array_equal(a, b) for a, b in zip(hard, soft))


def test_video_window_drag_moves_every_frame(video_window):
    w = video_window
    source, target = _clips()
    w.set_source(source)
    w.set_target(target)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 25:50] = True
    w.source_canvas.set_mask(mask, notify=True)
    w.target_canvas.patch.moveBy(7, 3)
    assert w.offset_key == (3, 7)
    assert all(o == (3, 7) for o in w.offsets())


def test_video_editor_outlives_photo_editor(app):
    from gui.main_window import _INDEPENDENT_WINDOWS

    photo = MainWindow()
    photo.show()
    photo.open_video_editor()
    video = photo._video_window
    assert video is not None and video.parent() is None
    photo.close()
    assert video.isVisible(), "closing the photo editor must not close the video editor"
    assert video in _INDEPENDENT_WINDOWS
    video.close()
    QtWidgets.QApplication.sendPostedEvents(None, 0)  # process deferred delete
    assert video not in _INDEPENDENT_WINDOWS
    assert photo._video_window is None
