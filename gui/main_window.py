"""Main window of the Poisson photo editor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

import lib
from lib.mvc import MVC_SOLVERS
from lib.solvers import SOLVER_LABELS, FactorCache

from .canvas import ImageCanvas
from .dialogs import CompareDialog, TileDialog
from .operations import OPERATIONS, SCALE, Param, comparisons, run_operation, selection_rect
from .qt_utils import mask_path, patch_image, rescale
from .worker import ComputeWorker

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
SOURCE_ACCENT = QColor(80, 190, 255)
TARGET_ACCENT = QColor(255, 110, 90)

# Top-level windows opened from the photo editor that must outlive it (e.g. the
# video editor). Holding them here keeps them from being garbage collected when
# the photo editor closes; each removes itself when destroyed.
_INDEPENDENT_WINDOWS: set[QMainWindow] = set()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Poisson Image Editor")
        self.source: np.ndarray | None = None
        self.target: np.ndarray | None = None
        self.result: lib.EditResult | None = None
        self.undo_stack: list[np.ndarray] = []
        self.redo_stack: list[np.ndarray] = []
        self.cache = FactorCache()
        self._scaled: tuple[Any, np.ndarray, np.ndarray] | None = None
        self._patch_origin = (0, 0)
        self._offset: tuple[int, int] | None = None
        self._scale_at_drag = 1.0
        self._job_id = 0
        self._param_widgets: dict[str, QWidget] = {}
        self._presets: dict[str, dict] = {}

        self.worker = ComputeWorker(self)
        self.worker.finished_job.connect(self._on_result)
        self.worker.failed_job.connect(self._on_error)
        self.worker.start()
        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(25)
        self._throttle.timeout.connect(self._submit)

        self._build_canvases()
        self._build_panel()
        self._build_actions()
        self.tile_dialog = TileDialog(self)
        self._on_operation_changed()
        self.statusBar().showMessage("Open a destination image (and a source for cloning), "
                                     "or pick one of the Examples.")
        self.resize(1500, 900)

    # ================================================================== layout
    def _build_canvases(self) -> None:
        self.source_canvas = ImageCanvas(SOURCE_ACCENT)
        self.target_canvas = ImageCanvas(TARGET_ACCENT)
        self.source_canvas.mask_changed.connect(self._on_source_mask_changed)
        self.target_canvas.mask_changed.connect(self._on_target_mask_changed)
        self.target_canvas.patch.moved.connect(self._on_patch_moved)
        self.target_canvas.patch.released.connect(self._on_patch_released)
        self.target_canvas.patch.resize_started.connect(self._on_patch_resize_started)
        self.target_canvas.patch.resize_dragged.connect(
            lambda ratio: self.set_source_scale(self._scale_at_drag * ratio))
        self.target_canvas.patch.wheel_resized.connect(self.scale_source_by)
        for canvas, name in ((self.source_canvas, "source"), (self.target_canvas, "destination")):
            canvas.cursor_moved.connect(
                lambda x, y, name=name: self._show_cursor(name, x, y))

        def panel(title: str, canvas: ImageCanvas) -> tuple[QWidget, QLabel]:
            box = QWidget()
            layout = QVBoxLayout(box)
            layout.setContentsMargins(4, 4, 4, 4)
            label = QLabel(title)
            label.setStyleSheet("font-weight: 600; padding: 2px;")
            layout.addWidget(label)
            layout.addWidget(canvas, 1)
            return box, label

        src_box, self.source_title = panel("Source - select the region to clone", self.source_canvas)
        dst_box, self.target_title = panel("Destination", self.target_canvas)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(src_box)
        self.splitter.addWidget(dst_box)
        self.splitter.setSizes([500, 800])
        self.setCentralWidget(self.splitter)

    def _build_panel(self) -> None:
        host = QWidget()
        layout = QVBoxLayout(host)

        op_box = QGroupBox("Operation")
        op_layout = QVBoxLayout(op_box)
        self.op_combo = QComboBox()
        group = None
        for op in OPERATIONS.values():
            if op.group != group:
                if group is not None:
                    self.op_combo.insertSeparator(self.op_combo.count())
                group = op.group
            self.op_combo.addItem(op.label, op.key)
        self.op_combo.currentIndexChanged.connect(self._on_operation_changed)
        self.op_help = QLabel()
        self.op_help.setWordWrap(True)
        self.op_help.setStyleSheet("color: palette(placeholder-text);")
        op_layout.addWidget(self.op_combo)
        op_layout.addWidget(self.op_help)
        layout.addWidget(op_box)

        self.param_box = QGroupBox("Parameters")
        self.param_form = QFormLayout(self.param_box)
        layout.addWidget(self.param_box)

        solver_box = QGroupBox("Solver")
        form = QFormLayout(solver_box)
        self.solver_combo = QComboBox()
        for key, label in SOLVER_LABELS.items():
            self.solver_combo.addItem(label, key)
        self.solver_combo.setCurrentIndex(self.solver_combo.findData("direct"))
        self.tol_combo = QComboBox()
        for tol in (1e-4, 1e-6, 1e-8, 1e-10):
            self.tol_combo.addItem(f"{tol:.0e}", tol)
        self.tol_combo.setCurrentIndex(1)
        self.maxiter_spin = QSpinBox()
        self.maxiter_spin.setRange(10, 100_000)
        self.maxiter_spin.setValue(5000)
        self.suppress_check = QCheckBox("Ignore outlier boundary points")
        self.suppress_check.setToolTip(
            "Selective boundary suppression (Farbman et al. 2009, section 5.3): boundary "
            "points whose mismatch is an outlier do not take part in the MVC membrane, "
            "which removes smudging where the selection cuts through an object.")
        self.suppress_check.toggled.connect(self._on_settings_changed)
        form.addRow("Method", self.solver_combo)
        form.addRow("Tolerance", self.tol_combo)
        form.addRow("Max. iterations", self.maxiter_spin)
        form.addRow("MVC", self.suppress_check)
        for w in (self.solver_combo, self.tol_combo):
            w.currentIndexChanged.connect(self._on_settings_changed)
        layout.addWidget(solver_box)

        view_box = QGroupBox("Preview")
        form = QFormLayout(view_box)
        self.live_check = QCheckBox("Recompute while editing")
        self.live_check.setChecked(True)
        self.show_combo = QComboBox()
        self.show_combo.addItem("Poisson result", "result")
        self.show_combo.addItem("Original destination", "original")
        self.show_combo.addItem("Cut and paste", "naive")
        self.show_combo.currentIndexChanged.connect(self._refresh_display)
        self.outline_check = QCheckBox("Show selection outlines")
        self.outline_check.setChecked(True)
        self.outline_check.toggled.connect(self._on_outline_toggled)
        form.addRow(self.live_check)
        form.addRow("Show", self.show_combo)
        form.addRow(self.outline_check)
        layout.addWidget(view_box)

        buttons = QHBoxLayout()
        self.apply_button = QPushButton("Apply")
        self.apply_button.setToolTip("Compute the result (Enter)")
        self.apply_button.clicked.connect(lambda: self.request_compute(force=True))
        self.commit_button = QPushButton("Commit")
        self.commit_button.setToolTip("Make the result the new destination (Ctrl+Enter)")
        self.commit_button.clicked.connect(self.commit)
        self.compare_button = QPushButton("Compare…")
        self.compare_button.setToolTip("Show baselines and other modes side by side")
        self.compare_button.clicked.connect(self.compare)
        for b in (self.apply_button, self.commit_button, self.compare_button):
            buttons.addWidget(b)
        layout.addLayout(buttons)

        stats_box = QGroupBox("Pipeline timing")
        form = QFormLayout(stats_box)
        self.stat_labels: dict[str, QLabel] = {}
        for key in (*lib.STAGES, "total", "unknowns", "solver", "iterations", "residual"):
            label = QLabel("-")
            label.setAlignment(Qt.AlignmentFlag.AlignRight)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.stat_labels[key] = label
            form.addRow(key.capitalize(), label)
        layout.addWidget(stats_box)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(host)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)
        dock = QDockWidget("Controls", self)
        dock.setObjectName("controls")
        dock.setWidget(scroll)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_actions(self) -> None:
        def action(text, slot, shortcut=None, tip=None) -> QAction:
            act = QAction(text, self)
            act.triggered.connect(slot)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            if tip:
                act.setStatusTip(tip)
            return act

        self.act_open_target = action("Open &destination…", self.open_target, "Ctrl+O")
        self.act_open_source = action("Open &source…", self.open_source, "Ctrl+Shift+O")
        self.act_same = action("Use destination as source", self.use_target_as_source,
                               tip="Clone within one image (concealment)")
        self.act_save = action("&Save result…", self.save_result, "Ctrl+S")
        self.act_load_mask = action("Load selection mask…", self.load_mask)
        self.act_save_mask = action("Save selection mask…", self.save_mask)
        self.act_undo = action("&Undo", self.undo, QKeySequence.StandardKey.Undo)
        self.act_redo = action("&Redo", self.redo, "Ctrl+Shift+Z")
        self.act_apply = action("Apply", lambda: self.request_compute(force=True), "Return")
        self.act_commit = action("Commit result", self.commit, "Ctrl+Return")
        self.act_clear = action("Clear selection", self.clear_selection, "Escape")
        self.act_fit = action("Fit to window", self.fit_views, "F")
        self.act_enlarge = action("Enlarge source patch", lambda: self.scale_source_by(1.1),
                                  tip="Make the cloned object 10% bigger")
        self.act_enlarge.setShortcuts([QKeySequence("+"), QKeySequence("=")])
        self.act_shrink = action("Shrink source patch", lambda: self.scale_source_by(1 / 1.1),
                                 "-", tip="Make the cloned object 10% smaller")
        self.act_reset_scale = action("Original source size", lambda: self.set_source_scale(1.0),
                                      "0")
        self.act_video = action("&Video editor…", self.open_video_editor, "Ctrl+Shift+V",
                                tip="Clone a tracked subject from one video into another")
        for act in (self.act_apply, self.act_commit, self.act_clear, self.act_fit,
                    self.act_enlarge, self.act_shrink, self.act_reset_scale):
            self.addAction(act)

        file_menu = self.menuBar().addMenu("&File")
        for act in (self.act_open_target, self.act_open_source, self.act_same, None,
                    self.act_load_mask, self.act_save_mask, None, self.act_save):
            file_menu.addSeparator() if act is None else file_menu.addAction(act)
        file_menu.addSeparator()
        file_menu.addAction(self.act_video)
        file_menu.addSeparator()
        file_menu.addAction(action("&Quit", self.close, QKeySequence.StandardKey.Quit))
        edit_menu = self.menuBar().addMenu("&Edit")
        for act in (self.act_undo, self.act_redo, None, self.act_apply, self.act_commit,
                    self.act_clear, None, self.act_enlarge, self.act_shrink,
                    self.act_reset_scale):
            edit_menu.addSeparator() if act is None else edit_menu.addAction(act)
        examples = self.menuBar().addMenu("E&xamples")
        self._fill_examples(examples)
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.act_fit)
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(action("How to use", self.show_help, "F1"))

        tools = QToolBar("Tools")
        tools.setObjectName("tools")
        self.addToolBar(tools)
        for act in (self.act_open_target, self.act_open_source, self.act_same, self.act_save):
            tools.addAction(act)
        tools.addSeparator()
        tools.addAction(self.act_undo)
        tools.addAction(self.act_redo)
        tools.addSeparator()
        self.tool_group = QActionGroup(self)
        for key, label, shortcut in (("lasso", "Lasso", "L"), ("rect", "Rectangle", "R"),
                                     ("ellipse", "Ellipse", "E"), ("brush", "Brush", "B"),
                                     ("eraser", "Eraser", "X"), ("pan", "Pan", "H")):
            act = QAction(label, self, checkable=True)
            act.setShortcut(QKeySequence(shortcut))
            act.setToolTip(f"{label} ({shortcut}). Shift adds to the selection, "
                           "Alt/Ctrl subtracts.")
            act.setData(key)
            act.triggered.connect(lambda _=False, key=key: self.set_tool(key))
            self.tool_group.addAction(act)
            tools.addAction(act)
            if key == "lasso":
                act.setChecked(True)
        tools.addWidget(QLabel("  Brush "))
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 200)
        self.brush_spin.setValue(12)
        self.brush_spin.valueChanged.connect(self._on_brush_changed)
        tools.addWidget(self.brush_spin)
        tools.addSeparator()
        tools.addAction(self.act_clear)
        tools.addAction(self.act_fit)
        tools.addSeparator()
        tools.addAction(self.act_video)
        self._update_actions()

    def _fill_examples(self, menu) -> None:
        path = SAMPLES / "presets.json"
        try:
            self._presets = json.loads(path.read_text())
        except (OSError, ValueError):
            menu.addAction("(samples/presets.json not found)").setEnabled(False)
            return
        groups: dict[str, Any] = {}
        for key, preset in self._presets.items():
            group = OPERATIONS[preset["operation"]].group
            if group not in groups:
                groups[group] = menu.addMenu(group)
            act = groups[group].addAction(preset["title"])
            act.setStatusTip(preset.get("description", ""))
            act.triggered.connect(lambda _=False, key=key: self.load_preset(key))

    # ================================================================== state helpers
    @property
    def operation(self) -> str:
        return self.op_combo.currentData()

    def params(self) -> dict[str, Any]:
        values = {}
        for key, widget in self._param_widgets.items():
            if isinstance(widget, QCheckBox):
                values[key] = widget.isChecked()
            else:
                values[key] = widget.value()
        return values

    def solver_settings(self) -> tuple[str, dict[str, Any]]:
        """The selected solver and its options."""
        solver = self.solver_combo.currentData()
        options = {"tol": self.tol_combo.currentData(), "maxiter": self.maxiter_spin.value(),
                   "cache": self.cache}
        if solver in MVC_SOLVERS and self.suppress_check.isChecked():
            options["suppress"] = "auto"
        return solver, options

    def _update_solver_widgets(self) -> None:
        """MVC needs v = grad g; iterative settings only matter for iterative solvers."""
        allowed = OPERATIONS[self.operation].gradient_guidance
        model = self.solver_combo.model()
        for i in range(self.solver_combo.count()):
            if self.solver_combo.itemData(i) in MVC_SOLVERS:
                model.item(i).setEnabled(allowed)
        if not allowed and self.solver_combo.currentData() in MVC_SOLVERS:
            self.solver_combo.setCurrentIndex(self.solver_combo.findData("direct"))
        solver = self.solver_combo.currentData()
        self.suppress_check.setEnabled(solver in MVC_SOLVERS)
        iterative = solver in ("cg", "sor", "jacobi", "multigrid", "mgcg")
        self.tol_combo.setEnabled(iterative)
        self.maxiter_spin.setEnabled(iterative)

    def set_tool(self, key: str) -> None:
        for canvas in (self.source_canvas, self.target_canvas):
            canvas.tool = key
        for act in self.tool_group.actions():
            act.setChecked(act.data() == key)

    def _on_brush_changed(self, value: int) -> None:
        for canvas in (self.source_canvas, self.target_canvas):
            canvas.brush_radius = value

    def _show_cursor(self, name: str, x: int, y: int) -> None:
        image = self.source if name == "source" else self.target
        if image is not None and 0 <= y < image.shape[0] and 0 <= x < image.shape[1]:
            rgb = tuple(int(v) for v in np.atleast_1d(image[y, x]))
            self.statusBar().showMessage(f"{name}: x={x} y={y}  RGB={rgb}", 3000)

    def _update_actions(self) -> None:
        has_target = self.target is not None
        self.act_save.setEnabled(has_target)
        self.act_same.setEnabled(has_target)
        self.act_undo.setEnabled(bool(self.undo_stack))
        self.act_redo.setEnabled(bool(self.redo_stack))
        can_commit = self.result is not None and self.operation != "tile"
        self.commit_button.setEnabled(can_commit)
        self.act_commit.setEnabled(can_commit)

    # ================================================================== operation & params
    def _on_operation_changed(self, *_args) -> None:
        op = OPERATIONS[self.operation]
        self.op_help.setText(f"{op.help}<br><i>Paper: {op.reference}</i>")
        while self.param_form.rowCount():
            self.param_form.removeRow(0)
        self._param_widgets = {}
        params = (SCALE, *op.params) if op.needs_source else op.params
        for p in params:
            widget = self._param_widget(p)
            self._param_widgets[p.key] = widget
            self.param_form.addRow(p.label, widget)
        self.param_box.setVisible(bool(params))
        self._update_solver_widgets()
        cloning = op.needs_source
        self.target_canvas.selection_enabled = not cloning
        self.target_canvas.set_mask(self.target_canvas.mask)  # keep, but only shown when editing
        self.target_canvas.set_overlay_visible(not cloning and self.outline_check.isChecked())
        self.source_canvas.setEnabled(cloning)
        self.source_title.setText("Source - select the region to clone" if cloning
                                  else "Source (not used by this operation)")
        self.target_title.setText("Destination - drag the patch to place it" if cloning
                                  else "Destination - select the region to edit")
        self.show_combo.model().item(2).setEnabled(cloning)
        if not cloning and self.show_combo.currentData() == "naive":
            self.show_combo.setCurrentIndex(0)
        self._scaled = None
        self._update_patch()
        self.result = None
        self._refresh_display()
        self.request_compute()

    def _param_widget(self, p: Param) -> QWidget:
        if p.kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(p.default))
            w.toggled.connect(self._on_param_changed)
        elif p.kind == "int":
            w = QSpinBox()
            w.setRange(int(p.minimum), int(p.maximum))
            w.setSingleStep(int(p.step))
            w.setValue(int(p.default))
            w.valueChanged.connect(self._on_param_changed)
        else:
            w = QDoubleSpinBox()
            w.setRange(p.minimum, p.maximum)
            w.setSingleStep(p.step)
            w.setDecimals(p.decimals)
            w.setValue(float(p.default))
            w.valueChanged.connect(self._on_param_changed)
        w.setToolTip(p.tooltip)
        return w

    def _on_param_changed(self, *_args) -> None:
        if "scale" in self._param_widgets and self.sender() is self._param_widgets["scale"]:
            self._on_scale_changed()
            return
        self.request_compute()

    def _on_settings_changed(self, *_args) -> None:
        self._update_solver_widgets()
        self.request_compute()

    def _on_outline_toggled(self, checked: bool) -> None:
        self.source_canvas.set_overlay_visible(checked)
        cloning = OPERATIONS[self.operation].needs_source
        self.target_canvas.set_overlay_visible(checked and not cloning)
        self.target_canvas.patch.setVisible(checked and self._patch_ready() and cloning)

    # ================================================================== images
    def open_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open destination", str(SAMPLES), IMAGE_FILTER)
        if path:
            self.set_target(lib.load_image(path), reset_history=True)

    def open_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open source", str(SAMPLES), IMAGE_FILTER)
        if path:
            self.set_source(lib.load_image(path))

    def use_target_as_source(self) -> None:
        if self.target is not None:
            self.set_source(self.target.copy())
            self.statusBar().showMessage("The destination is now also the source: select a "
                                         "clean region and drag it over what to hide.", 6000)

    def set_target(self, image: np.ndarray, *, reset_history: bool = False) -> None:
        self.target = image
        self.result = None
        if reset_history:
            self.undo_stack.clear()
            self.redo_stack.clear()
        self.target_canvas.set_image(image)
        self._update_patch()
        self._refresh_display()
        self._update_actions()
        self.request_compute()

    def set_source(self, image: np.ndarray) -> None:
        self.source = image
        self._scaled = None
        self.source_canvas.set_image(image, reset_view=True)
        self._offset = None
        self._update_patch()

    def load_mask(self) -> None:
        canvas = (self.source_canvas if OPERATIONS[self.operation].needs_source
                  else self.target_canvas)
        if canvas.image is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load selection mask", str(SAMPLES),
                                              IMAGE_FILTER)
        if not path:
            return
        mask = lib.load_mask(path)
        if mask.shape != canvas.image.shape[:2]:
            QMessageBox.warning(self, "Load mask", "The mask must have the size of the image.")
            return
        canvas.set_mask(mask, notify=True)

    def save_mask(self) -> None:
        canvas = (self.source_canvas if OPERATIONS[self.operation].needs_source
                  else self.target_canvas)
        if canvas.mask is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save selection mask", "mask.png",
                                              "PNG (*.png)")
        if path:
            lib.save_mask(path, canvas.mask)

    def save_result(self) -> None:
        image = self.displayed_image()
        if image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save result", "result.png",
                                              "Images (*.png *.jpg *.bmp *.tif)")
        if path:
            try:
                lib.save_image(path, image)
                self.statusBar().showMessage(f"Saved {path}", 4000)
            except OSError as exc:
                QMessageBox.warning(self, "Save result", str(exc))

    def fit_views(self) -> None:
        self.source_canvas.fit()
        self.target_canvas.fit()

    def clear_selection(self) -> None:
        if OPERATIONS[self.operation].needs_source:
            self.source_canvas.clear_mask()
        else:
            self.target_canvas.clear_mask()

    # ================================================================== source patch
    def _patch_ready(self) -> bool:
        return (self.source is not None and self.target is not None
                and self.source_canvas.mask is not None)

    def scaled_source(self) -> tuple[np.ndarray, np.ndarray]:
        scale = self.params().get("scale", 1.0)
        key = (id(self.source), id(self.source_canvas.mask), round(scale, 4))
        if self._scaled is None or self._scaled[0] != key:
            src, mask = rescale(self.source, self.source_canvas.mask, scale)
            self._scaled = (key, src, mask)
        return self._scaled[1], self._scaled[2]

    def _update_patch(self) -> None:
        patch = self.target_canvas.patch
        cloning = OPERATIONS[self.operation].needs_source
        if not (cloning and self._patch_ready()):
            patch.setVisible(False)
            return
        src, mask = self.scaled_source()
        if not mask.any():
            patch.setVisible(False)
            return
        image, origin = patch_image(src, mask)
        ys, xs = lib.bounding_box(mask)
        patch.set_content(image, mask_path(mask[ys, xs]))
        self._patch_origin = origin
        if self._offset is None:
            h, w = self.target.shape[:2]
            ph, pw = image.height(), image.width()
            inside = origin[0] + ph <= h and origin[1] + pw <= w
            self._offset = (0, 0) if inside else ((h - ph) // 2 - origin[0],
                                                  (w - pw) // 2 - origin[1])
        patch.blockSignals(True)
        patch.setPos(QPointF(origin[1] + self._offset[1], origin[0] + self._offset[0]))
        patch.blockSignals(False)
        patch.setVisible(self.outline_check.isChecked())
        patch.set_show_pixels(self.result is None)

    def offset(self) -> tuple[int, int]:
        pos = self.target_canvas.patch.pos()
        return (int(round(pos.y())) - self._patch_origin[0],
                int(round(pos.x())) - self._patch_origin[1])

    def _on_source_mask_changed(self) -> None:
        self._scaled = None
        self.result = None
        self._update_patch()
        self._refresh_display()
        self.request_compute()

    def set_source_scale(self, scale: float) -> None:
        """Resize the cloned object (clamped to the range of the scale parameter)."""
        widget = self._param_widgets.get("scale")
        if widget is not None and self._patch_ready():
            widget.setValue(scale)  # -> _on_param_changed -> _on_scale_changed

    def scale_source_by(self, factor: float) -> None:
        self.set_source_scale(self.params().get("scale", 1.0) * factor)

    def _on_patch_resize_started(self) -> None:
        self._scale_at_drag = self.params().get("scale", 1.0)

    def _on_scale_changed(self) -> None:
        patch = self.target_canvas.patch
        old_center = patch.pos() + patch.boundingRect().center()
        self._scaled = None
        if self._patch_ready():
            src, mask = self.scaled_source()
            if mask.any():
                image, origin = patch_image(src, mask)
                top_left = old_center - QPointF(image.width() / 2, image.height() / 2)
                self._offset = (int(round(top_left.y())) - origin[0],
                                int(round(top_left.x())) - origin[1])
        self._update_patch()
        self.request_compute()

    def _on_patch_moved(self) -> None:
        self._offset = self.offset()
        if not self.live_check.isChecked():
            self.result = None
            self.target_canvas.patch.set_show_pixels(True)
            self._refresh_display()
        self.request_compute()

    def _on_patch_released(self) -> None:
        self.request_compute()

    def _on_target_mask_changed(self) -> None:
        self.result = None
        self._refresh_display()
        self.request_compute()

    # ================================================================== computing
    def request_compute(self, *, force: bool = False) -> None:
        if force or self.live_check.isChecked():
            self._force = force
            self._throttle.start()

    def _make_job(self):
        """A closure computing the current operation (or ``None`` if inputs are missing)."""
        if self.target is None:
            return None
        key = self.operation
        op = OPERATIONS[key]
        solver, options = self.solver_settings()
        params = self.params()
        if op.needs_source:
            if not self._patch_ready():
                return None
            src, mask = self.scaled_source()
            kwargs = dict(source=src, source_mask=mask, offset=self.offset())
        else:
            if key != "tile" and self.target_canvas.mask is None:
                return None
            kwargs = dict(target_mask=self.target_canvas.mask)
        target = self.target
        return lambda: (key, run_operation(key, target=target, params=params, solver=solver,
                                           solver_options=options, **kwargs))

    def _submit(self) -> None:
        job = self._make_job()
        if job is None:
            if getattr(self, "_force", False):
                self.statusBar().showMessage("Nothing to compute yet: open images and make a "
                                             "selection.", 4000)
            return
        self._job_id += 1
        self.worker.submit(self._job_id, job)
        self.statusBar().showMessage("Computing…")

    def run_sync(self) -> lib.EditResult | None:
        """Compute in the calling thread (used by tests and screenshot scripts)."""
        self._throttle.stop()  # supersedes any queued background request
        job = self._make_job()
        if job is None:
            return None
        self._job_id += 1
        self._on_result(self._job_id, job())
        return self.result

    def _on_result(self, job_id: int, payload) -> None:
        if job_id != self._job_id:
            return  # a newer request is on its way
        key, result = payload
        if key != self.operation:
            return
        self.result = result
        self._update_stats(result)
        if key == "tile":
            y, x, h, w = result.extra["rect"]
            self.tile_dialog.show_tiles(self.target[y:y + h, x:x + w], result.image,
                                        int(self.params().get("repeat", 3)))
            self.result = result
        self.target_canvas.patch.set_show_pixels(False)
        self._refresh_display()
        self._update_actions()
        info = result.solve_info
        cached = " (cached factorisation)" if info.cached else ""
        self.statusBar().showMessage(
            f"{OPERATIONS[key].label}: |Ω| = {result.n_unknowns:,} unknowns, "
            f"{result.total_time * 1e3:.1f} ms{cached}", 6000)

    def _on_error(self, job_id: int, message: str) -> None:
        if job_id != self._job_id:
            return
        self.statusBar().showMessage(message.strip().splitlines()[-1], 8000)

    def _update_stats(self, result: lib.EditResult) -> None:
        for stage in lib.STAGES:
            self.stat_labels[stage].setText(f"{result.timings.get(stage, 0) * 1e3:.1f} ms")
        self.stat_labels["total"].setText(f"<b>{result.total_time * 1e3:.1f} ms</b>")
        self.stat_labels["unknowns"].setText(f"{result.n_unknowns:,} × {result.values.shape[2]}")
        info = result.solve_info
        name = SOLVER_LABELS.get(info.method, info.method)
        self.stat_labels["solver"].setText(name + (" (cached)" if info.cached else ""))
        self.stat_labels["iterations"].setText(str(info.iterations) if info.iterations else "-")
        residual = "-" if np.isnan(info.residual) else f"{info.residual:.1e}"
        self.stat_labels["residual"].setText(residual)

    # ================================================================== display
    def displayed_image(self) -> np.ndarray | None:
        if self.target is None:
            return None
        mode = self.show_combo.currentData()
        if mode == "naive" and self._patch_ready() and OPERATIONS[self.operation].needs_source:
            src, mask = self.scaled_source()
            try:
                return lib.naive_paste(src, self.target, mask, self.offset())
            except ValueError:
                return self.target
        if mode == "result" and self.result is not None and self.operation != "tile":
            return self.result.image
        return self.target

    def _refresh_display(self, *_args) -> None:
        image = self.displayed_image()
        if image is not None:
            self.target_canvas.set_image(image)
        self._update_actions()

    def commit(self) -> None:
        if self.result is None or self.operation == "tile":
            return
        self.undo_stack.append(self.target)
        del self.undo_stack[:-20]
        self.redo_stack.clear()
        new = self.result.image
        self.result = None
        mask = self.target_canvas.mask
        self.set_target(new)
        if not OPERATIONS[self.operation].needs_source:
            self.target_canvas.set_mask(mask)
        self.target_canvas.patch.set_show_pixels(True)
        self.statusBar().showMessage("Committed. Undo with Ctrl+Z.", 4000)

    def undo(self) -> None:
        if self.undo_stack:
            self.redo_stack.append(self.target)
            mask = self.target_canvas.mask
            self.set_target(self.undo_stack.pop())
            self.target_canvas.set_mask(mask)

    def redo(self) -> None:
        if self.redo_stack:
            self.undo_stack.append(self.target)
            mask = self.target_canvas.mask
            self.set_target(self.redo_stack.pop())
            self.target_canvas.set_mask(mask)

    def compare(self) -> None:
        job = self._make_job()
        if job is None:
            self.statusBar().showMessage("Make a selection first.", 4000)
            return
        key = self.operation
        op = OPERATIONS[key]
        if key == "tile":
            self.request_compute(force=True)
            return
        params = self.params()
        if op.needs_source:
            src, mask = self.scaled_source()
            items = comparisons(key, target=self.target, target_mask=None, source=src,
                                source_mask=mask, offset=self.offset(), params=params)
            roi, _, omega = lib.align_source(src, mask, self.target.shape, self.offset())
            full = np.zeros(self.target.shape[:2], bool)
            full[roi] = omega
        else:
            items = comparisons(key, target=self.target, target_mask=self.target_canvas.mask,
                                source=None, source_mask=None, offset=(0, 0), params=params)
            full = self.target_canvas.mask
        focus = lib.bounding_box(full, margin=40)
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            dialog = CompareDialog(items, focus, self)
        finally:
            QGuiApplication.restoreOverrideCursor()
        dialog.exec()

    # ================================================================== presets & help
    def load_preset(self, key: str) -> None:
        preset = self._presets[key]
        index = self.op_combo.findData(preset["operation"])
        self.op_combo.blockSignals(True)
        self.op_combo.setCurrentIndex(index)
        self.op_combo.blockSignals(False)
        self.live_check.blockSignals(True)
        live = self.live_check.isChecked()
        self.live_check.setChecked(False)
        self.target = None
        self.target_canvas.set_image(None)
        self.set_target(lib.load_image(SAMPLES / preset["target"]), reset_history=True)
        if preset.get("source"):
            self.set_source(lib.load_image(SAMPLES / preset["source"]))
            self.source_canvas.set_mask(lib.load_mask(SAMPLES / preset["source_mask"]))
            self._offset = tuple(preset.get("offset", (0, 0)))
        else:  # a clean slate for selection-editing examples
            self.source = None
            self._scaled = None
            self.source_canvas.set_image(None)
        if preset.get("target_mask"):
            self.target_canvas.set_mask(lib.load_mask(SAMPLES / preset["target_mask"]))
        self._on_operation_changed()
        for name, value in preset.get("params", {}).items():
            widget = self._param_widgets.get(name)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif widget is not None:
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
        self._offset = tuple(preset.get("offset", (0, 0))) if preset.get("source") else None
        self._update_patch()
        self.live_check.setChecked(live)
        self.live_check.blockSignals(False)
        self.fit_views()
        self.statusBar().showMessage(preset.get("description", ""), 10000)
        self.request_compute(force=True)

    def show_help(self) -> None:
        QMessageBox.information(self, "How to use", (
            "<b>Cloning</b> (seamless, mixed, monochrome, averaged)<br>"
            "1. Open a destination (Ctrl+O) and a source (Ctrl+Shift+O), or use the destination "
            "as its own source to hide objects.<br>"
            "2. Select a loose region of the source with the lasso, rectangle, ellipse or brush "
            "(Shift adds, Alt/Ctrl subtracts).<br>"
            "3. Drag the dashed patch on the destination. With live preview on, the Poisson "
            "result follows the patch. Resize it by dragging a corner handle, with Ctrl+wheel "
            "over the patch, or with + / - (0 restores the original size).<br>"
            "4. Commit (Ctrl+Enter) to keep the result and continue editing.<br><br>"
            "<b>Selection editing</b> (texture flattening, illumination, colour, "
            "decolourisation, tiling)<br>Select the region directly on the destination.<br><br>"
            "<b>View</b>: mouse wheel zooms, middle button or the Pan tool (H) pans, F fits.<br>"
            "The <i>Pipeline timing</i> panel shows the time spent in every stage."))

    def open_video_editor(self) -> None:
        """Open (or raise) the video cloning window.

        The video editor is an independent top-level window: it is owned by a
        module-level registry rather than by this window, so closing the photo
        editor leaves it open (the application quits once both are closed).
        """
        from .video_window import VideoWindow

        win = getattr(self, "_video_window", None)
        if win is None:
            win = VideoWindow()
            win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            _INDEPENDENT_WINDOWS.add(win)
            win.destroyed.connect(lambda *_: self._forget_video_window(win))
            self._video_window = win
        win.show()
        win.raise_()
        win.activateWindow()

    def _forget_video_window(self, win) -> None:
        """Drop references to a video window that has been closed and deleted."""
        _INDEPENDENT_WINDOWS.discard(win)
        if getattr(self, "_video_window", None) is win:
            self._video_window = None

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.worker.stop()
        super().closeEvent(event)
