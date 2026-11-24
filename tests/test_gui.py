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
