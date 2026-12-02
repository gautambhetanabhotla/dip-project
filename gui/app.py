"""Entry point: ``python -m gui [destination] [source]``."""

from __future__ import annotations

import sys
import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

import lib

from .main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("QT_PLUGIN_PATH", "/usr/lib/qt6/plugins")
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Poisson Image Editor")
    app.setStyle("Fusion")
    paths = [a for a in argv[1:] if not a.startswith("-")]
    if "--video" in argv[1:]:
        from lib.video import load_clip

        from .video_window import VideoWindow

        window = VideoWindow()
        if paths:
            window.set_target(load_clip(Path(paths[0]), max_frames=150, max_width=640))
        if len(paths) > 1:
            window.set_source(load_clip(Path(paths[1]), max_frames=150, max_width=640))
    else:
        window = MainWindow()
        if paths:
            window.set_target(lib.load_image(Path(paths[0])), reset_history=True)
        if len(paths) > 1:
            window.set_source(lib.load_image(Path(paths[1])))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
