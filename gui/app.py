"""Entry point: ``python -m gui [destination] [source]``."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

import lib

from .main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Poisson Image Editor")
    app.setStyle("Fusion")
    window = MainWindow()
    paths = [a for a in argv[1:] if not a.startswith("-")]
    if paths:
        window.set_target(lib.load_image(Path(paths[0])), reset_history=True)
    if len(paths) > 1:
        window.set_source(lib.load_image(Path(paths[1])))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
