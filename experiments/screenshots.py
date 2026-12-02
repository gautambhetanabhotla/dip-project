"""Screenshots of the editor for the report (rendered off-screen).

    QT_QPA_PLATFORM=offscreen python -m experiments.screenshots
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.dialogs import CompareDialog  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.operations import comparisons  # noqa: E402

import lib  # noqa: E402

from .scenes import ROOT  # noqa: E402

OUT = ROOT / "report" / "figures" / "gui"


def settle(app: QApplication) -> None:
    for _ in range(5):
        app.processEvents()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    w = MainWindow()
    w.live_check.setChecked(False)
    w.resize(1600, 900)
    w.show()
    settle(app)

    shots = [("galaxy_sky", "clone.png"), ("wall_writing", "mixed.png"),
             ("flatten_face", "flatten.png")]
    for key, name in shots:
        w.load_preset(key)
        w.run_sync()
        w.fit_views()
        settle(app)
        w.grab().save(str(OUT / name))
        print("saved", OUT / name)

    w.load_preset("galaxy_sky")
    w.run_sync()
    src, mask = w.scaled_source()
    items = comparisons("seamless", target=w.target, target_mask=None, source=src,
                        source_mask=mask, offset=w.offset(), params=w.params())
    items = [item for item in items if item[0] != "Laplacian pyramid"]  # not in the report
    roi, _, omega = lib.align_source(src, mask, w.target.shape, w.offset())
    full = lib.image.as_float(w.target)[..., 0] < -1
    full[roi] = omega
    dialog = CompareDialog(items, lib.bounding_box(full, margin=40), w)
    dialog.resize(1300, 720)
    dialog.show()
    settle(app)
    dialog.grab().save(str(OUT / "compare.png"))
    print("saved", OUT / "compare.png")
    dialog.close()

    w.load_preset("tile_fur")
    w.run_sync()
    w.tile_dialog.resize(1000, 560)
    settle(app)
    w.tile_dialog.grab().save(str(OUT / "tiling.png"))
    print("saved", OUT / "tiling.png")
    QTimer.singleShot(0, w.close)
    settle(app)

    from gui.video_window import VideoWindow

    v = VideoWindow()
    v.live_check.setChecked(False)
    v.resize(1600, 900)
    v.show()
    v.load_preset("galaxy_launch")
    if v._task is not None:  # the preset starts tracking in the background
        v._task.join()
    settle(app)
    v.run_sync()
    v.slider.setValue(40)
    v.fit_views()
    settle(app)
    v.grab().save(str(OUT / "video.png"))
    print("saved", OUT / "video.png")
    v.close()
    settle(app)


if __name__ == "__main__":
    main()
