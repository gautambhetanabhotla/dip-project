"""Comparison and tiling-preview dialogs."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import lib

from .qt_utils import to_pixmap


def _image_label(image: np.ndarray, max_side: int) -> QLabel:
    label = QLabel()
    pix = to_pixmap(image)
    if max(pix.width(), pix.height()) != max_side:  # fit the cell (enlarging small crops)
        pix = pix.scaled(max_side, max_side, Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    label.setPixmap(pix)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class CompareDialog(QDialog):
    """Grid of alternative results for the current inputs, cropped around Ω."""

    def __init__(self, items: list[tuple[str, Callable[[], np.ndarray]]],
                 focus: tuple[slice, slice] | None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare methods")
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        cols = 4 if len(items) > 4 else len(items)
        for i, (name, fn) in enumerate(items):
            start = time.perf_counter()
            try:
                image = fn()
                error = None
            except Exception as exc:  # noqa: BLE001 - shown in the cell
                image, error = None, str(exc)
            ms = (time.perf_counter() - start) * 1e3
            cell = QVBoxLayout()
            if image is not None:
                shown = image[focus] if focus is not None else image
                cell.addWidget(_image_label(shown, 300))
                caption = f"<b>{name}</b><br><span style='color:gray'>{ms:.0f} ms</span>"
            else:
                cell.addWidget(QLabel("—"))
                caption = f"<b>{name}</b><br><span style='color:#c33'>{error}</span>"
            text = QLabel(caption)
            text.setAlignment(Qt.AlignmentFlag.AlignCenter)
            text.setWordWrap(True)
            cell.addWidget(text)
            holder = QWidget()
            holder.setLayout(cell)
            grid.addWidget(holder, i // cols, i % cols)
        scroll = QScrollArea()
        scroll.setWidget(grid_host)
        scroll.setWidgetResizable(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Times include the whole operation. Crops are centred on the "
                                "selection."))
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        self.resize(1300, 760)


class TileDialog(QDialog):
    """Naive vs seamless tiling of the selected rectangle."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Seamless tiling")
        self._tile: np.ndarray | None = None
        self._left = QLabel()
        self._right = QLabel()
        row = QHBoxLayout()
        for title, label in (("Repeating the region as it is", self._left),
                             ("Repeating the Poisson tile", self._right)):
            col = QVBoxLayout()
            head = QLabel(f"<b>{title}</b>")
            head.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(head)
            col.addWidget(label, 1)
            row.addLayout(col)
        save = QPushButton("Save tile…")
        save.clicked.connect(self._save)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(save)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addLayout(row, 1)
        layout.addLayout(buttons)
        self.resize(1100, 600)

    def show_tiles(self, region: np.ndarray, tile: np.ndarray, repeat: int) -> None:
        self._tile = tile
        self._left.setPixmap(_image_label(lib.tile_image(region, repeat, repeat), 520).pixmap())
        self._right.setPixmap(_image_label(lib.tile_image(tile, repeat, repeat), 520).pixmap())
        self.show()
        self.raise_()

    def _save(self) -> None:
        if self._tile is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save tile", "tile.png",
                                              "Images (*.png *.jpg *.bmp *.tif)")
        if path:
            try:
                lib.save_image(path, self._tile)
            except OSError as exc:
                QMessageBox.warning(self, "Save tile", str(exc))
