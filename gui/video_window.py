"""Window for cloning a tracked subject from one video into another."""

from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, QPointF, Qt, QTimer, Signal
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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import lib
from lib import tracking
from lib.solvers import SOLVER_LABELS, FactorCache
from lib.video import Cancelled, Clip, load_clip, write_video
from lib.video_editing import (
    BLENDS,
    MODES,
    TEMPORAL,
    VideoSettings,
    composite_frame,
    composite_video,
    supported_modes,
    supported_temporal,
)

from .canvas import ImageCanvas
from .qt_utils import mask_path, patch_image
from .worker import ComputeWorker

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
MEDIA_FILTER = ("Images and videos (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp "
                "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.gif)")
POISSON_SOLVERS = ("direct", "mgcg", "multigrid", "cg", "sor", "auto")


class _TaskSignals(QObject):
    progress = Signal(int, int, str)
    finished = Signal(str, object)
    failed = Signal(str, str)


class VideoWindow(QMainWindow):
    """Track a subject in a source clip and clone it into a destination clip."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Poisson Image Editor - Video")
        self.source: Clip | None = None
        self.target: Clip | None = None
        self.selection: np.ndarray | None = None  # key-frame selection (source coordinates)
        self.key = 0
        self.t = 0
        self.offset_key: tuple[int, int] | None = None
        self.track: tracking.Track | None = None
        self.target_track: tracking.Track | None = None
        self._target_sig = None
        self.result = None
        self._result_stale = False
        self.preview: tuple[int, np.ndarray] | None = None
        self.cache = FactorCache(maxsize=8)
        self._job_id = 0
        self._cancel = threading.Event()
        self._task: threading.Thread | None = None
        self._presets: dict[str, dict] = {}

        self.signals = _TaskSignals()
        self.signals.progress.connect(self._on_progress)
        self.signals.finished.connect(self._on_task_finished)
        self.signals.failed.connect(self._on_task_failed)
        self.preview_worker = ComputeWorker(self)
        self.preview_worker.finished_job.connect(self._on_preview)
        self.preview_worker.failed_job.connect(self._on_preview_error)
        self.preview_worker.start()
        self._throttle = QTimer(self, singleShot=True, interval=30)
        self._throttle.timeout.connect(self._submit_preview)
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._next_frame)

        self._build_canvases()
        self._build_panel()
        self._build_actions()
        self._sync_method_widgets()
        self._refresh()
        self.statusBar().showMessage("Open a source and a destination (videos or images), or "
                                     "pick one of the Examples.")
        self.resize(1500, 900)

    # ================================================================== layout
    def _build_canvases(self) -> None:
        self.source_canvas = ImageCanvas(QColor(80, 190, 255))
        self.target_canvas = ImageCanvas(QColor(255, 110, 90))
        self.target_canvas.selection_enabled = False
        self.source_canvas.mask_changed.connect(self._on_selection_changed)
        self.target_canvas.patch.moved.connect(self._on_patch_moved)
        self.target_canvas.patch.released.connect(self._on_patch_released)

        def panel(title: str, canvas: ImageCanvas) -> tuple[QWidget, QLabel]:
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(4, 4, 4, 4)
            label = QLabel(title)
            label.setStyleSheet("font-weight: 600; padding: 2px;")
            lay.addWidget(label)
            lay.addWidget(canvas, 1)
            return box, label

        src, self.source_title = panel("Source", self.source_canvas)
        dst, self.target_title = panel("Destination", self.target_canvas)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(src)
        splitter.addWidget(dst)
        splitter.setSizes([600, 800])

        self.play_button = QToolButton()
        self.play_button.setText("Play")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self._toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._on_slider)
        self.frame_label = QLabel("frame 0 / 0")
        self.view_combo = QComboBox()
        self.view_combo.addItem("Result", "result")
        self.view_combo.addItem("Destination", "target")
        self.view_combo.addItem("Cut and paste", "naive")
        self.view_combo.currentIndexChanged.connect(self._refresh)
        bar = QHBoxLayout()
        bar.addWidget(self.play_button)
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.frame_label)
        bar.addWidget(QLabel("  Show"))
        bar.addWidget(self.view_combo)

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addWidget(splitter, 1)
        lay.addLayout(bar)
        self.setCentralWidget(central)

    def _spin(self, kind: str, value, lo, hi, step=1.0, decimals=2) -> QWidget:
        if kind == "int":
            w = QSpinBox()
            w.setRange(int(lo), int(hi))
            w.setValue(int(value))
        else:
            w = QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(decimals)
            w.setValue(value)
        w.valueChanged.connect(self._on_settings_changed)
        return w

    def _build_panel(self) -> None:
        host = QWidget()
        layout = QVBoxLayout(host)

        box = QGroupBox("Inputs")
        form = QFormLayout(box)
        self.source_info = QLabel("-")
        self.target_info = QLabel("-")
        self.max_frames = QSpinBox()
        self.max_frames.setRange(1, 5000)
        self.max_frames.setValue(150)
        self.max_width = QSpinBox()
        self.max_width.setRange(64, 4096)
        self.max_width.setValue(640)
        form.addRow("Source", self.source_info)
        form.addRow("Destination", self.target_info)
        form.addRow("Max. frames", self.max_frames)
        form.addRow("Max. width (px)", self.max_width)
        layout.addWidget(box)

        box = QGroupBox("1. Track the subject")
        form = QFormLayout(box)
        self.tracker_combo = QComboBox()
        for key, label in tracking.TRACKERS.items():
            self.tracker_combo.addItem(label, key)
        self.tracker_combo.setCurrentIndex(self.tracker_combo.findData("klt"))
        self.tracker_combo.currentIndexChanged.connect(self._invalidate_track)
        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(0, 15)
        self.smooth_spin.setValue(2)
        self.smooth_spin.setToolTip("Radius (frames) of the temporal smoothing of the motion")
        self.smooth_spin.valueChanged.connect(self._invalidate_track)
        self.track_button = QPushButton("Track subject")
        self.track_button.clicked.connect(self.run_tracking)
        self.track_status = QLabel("Draw a loose selection around the subject on the source.")
        self.track_status.setWordWrap(True)
        form.addRow("Tracker", self.tracker_combo)
        form.addRow("Smoothing", self.smooth_spin)
        form.addRow(self.track_button)
        form.addRow(self.track_status)
        layout.addWidget(box)

        box = QGroupBox("2. Place it")
        form = QFormLayout(box)
        self.placement_combo = QComboBox()
        for key, label in tracking.PLACEMENTS.items():
            self.placement_combo.addItem(label, key)
        self.placement_combo.currentIndexChanged.connect(self._on_settings_changed)
        form.addRow("Motion", self.placement_combo)
        form.addRow(QLabel("Drag the dashed patch on the destination."))
        layout.addWidget(box)

        box = QGroupBox("3. Blend each frame")
        form = QFormLayout(box)
        self.blend_combo = QComboBox()
        for key, label in BLENDS.items():
            self.blend_combo.addItem(label, key)
        self.blend_combo.currentIndexChanged.connect(self._on_blend_changed)
        self.mode_combo = QComboBox()
        self.mode_combo.currentIndexChanged.connect(self._on_settings_changed)
        self.solver_combo = QComboBox()
        for key in POISSON_SOLVERS:
            self.solver_combo.addItem(SOLVER_LABELS[key], key)
        self.solver_combo.currentIndexChanged.connect(self._on_settings_changed)
        self.suppress_check = QCheckBox("Ignore outlier boundary points")
        self.suppress_check.toggled.connect(self._on_settings_changed)
        # MVC mixed cloning clones a blend of source and destination (lib.guidance)
        self.sharpness_spin = self._spin("float", 2.0, 0.5, 8.0, 0.5, 1)
        self.sharpness_spin.setToolTip("How hard the per-pixel choice between source and "
                                       "destination is")
        self.choice_sigma_spin = self._spin("float", 2.0, 0.0, 10.0, 0.5, 1)
        self.choice_sigma_spin.setToolTip("Gaussian width (pixels) smoothing the per-pixel choice")
        self.detail_sigma_spin = self._spin("float", 8.0, 0.0, 32.0, 1.0, 1)
        self.detail_sigma_spin.setToolTip("Scale (pixels) separating base colour from detail; "
                                          "0 blends the raw images")
        # Poisson mixed cloning: weight the two gradients instead of keeping the stronger
        self.soft_check = QCheckBox("Weight gradients by magnitude")
        self.soft_check.setToolTip("Soft mixed cloning: w grad g + (1 - w) grad f* instead of "
                                   "keeping the stronger gradient")
        self.soft_check.toggled.connect(self._on_settings_changed)
        self.soft_sharpness_spin = self._spin("float", 1.0, 0.0, 8.0, 0.5, 1)
        self.soft_sharpness_spin.setToolTip("1 weights by magnitude, higher values approach the "
                                            "hard choice, 0 averages")
        form.addRow("Method", self.blend_combo)
        form.addRow("Mode", self.mode_combo)
        form.addRow("Solver", self.solver_combo)
        form.addRow("MVC", self.suppress_check)
        form.addRow("Choice sharpness", self.sharpness_spin)
        form.addRow("Choice smoothing", self.choice_sigma_spin)
        form.addRow("Detail scale (px)", self.detail_sigma_spin)
        form.addRow("Soft choice", self.soft_check)
        form.addRow("Soft sharpness", self.soft_sharpness_spin)
        self.blend_form = form
        layout.addWidget(box)

        box = QGroupBox("4. Temporal coherence")
        form = QFormLayout(box)
        self.temporal_combo = QComboBox()
        self.temporal_combo.currentIndexChanged.connect(self._on_settings_changed)
        self.history_spin = self._spin("int", 8, 1, 30)
        self.decay_spin = self._spin("float", 0.75, 0.0, 3.0, 0.05)
        self.falloff_spin = self._spin("float", 8.0, 0.0, 50.0, 1.0, 1)
        self.lam_spin = self._spin("float", 0.5, 0.0, 20.0, 0.1)
        self.sweeps_spin = self._spin("int", 3, 1, 20)
        self.blind_spin = self._spin("float", 0.2, 0.0, 10.0, 0.05)
        self.margin_spin = self._spin("int", 12, 2, 100)
        self.temporal_help = QLabel()
        self.temporal_help.setWordWrap(True)
        self.temporal_help.setStyleSheet("color: palette(placeholder-text);")
        # word-wrapped labels in form layouts are given too little height: reserve 3 lines
        self.temporal_help.setMinimumHeight(self.temporal_help.fontMetrics().lineSpacing() * 3 + 4)
        form.addRow("Strategy", self.temporal_combo)
        form.addRow(self.temporal_help)
        form.addRow("History (frames)", self.history_spin)
        form.addRow("Age decay", self.decay_spin)
        form.addRow("Boundary falloff", self.falloff_spin)
        form.addRow("Temporal weight λ", self.lam_spin)
        form.addRow("Sweeps", self.sweeps_spin)
        form.addRow("Weight w", self.blind_spin)
        form.addRow("Margin (px)", self.margin_spin)
        self.temporal_form = form
        layout.addWidget(box)

        box = QGroupBox("5. Render")
        form = QFormLayout(box)
        self.live_check = QCheckBox("Preview the current frame while editing")
        self.live_check.setChecked(True)
        self.live_check.toggled.connect(self._on_settings_changed)
        self.metrics_check = QCheckBox("Compute quality metrics")
        self.metrics_check.setChecked(True)
        buttons = QHBoxLayout()
        self.process_button = QPushButton("Process video")
        self.process_button.clicked.connect(self.process)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel.set)
        buttons.addWidget(self.process_button)
        buttons.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setFormat("idle")
        form.addRow(self.live_check)
        form.addRow(self.metrics_check)
        form.addRow(buttons)
        form.addRow(self.progress)
        layout.addWidget(box)

        box = QGroupBox("Statistics")
        form = QFormLayout(box)
        self.stat_labels: dict[str, QLabel] = {}
        for key, label in (("frames", "Frames"), ("unknowns", "Unknowns per frame"),
                           ("ms_per_frame", "Time per frame"), ("total_s", "Total time"),
                           ("flicker", "Correction flicker"), ("warp_error", "Warping error"),
                           ("seam", "Seam error"), ("preview", "Last preview")):
            w = QLabel("-")
            w.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.stat_labels[key] = w
            form.addRow(label, w)
        self.stat_labels["flicker"].setToolTip(
            "RMS change of the correction f - g between consecutive frames, followed along "
            "the subject's motion (grey levels)")
        self.stat_labels["warp_error"].setToolTip(
            "Temporal warping error (Lai et al. 2018) around the subject: RMS difference "
            "between a frame and the previous output warped by optical flow")
        self.stat_labels["seam"].setToolTip(
            "RMS gradient mismatch across the boundary of the selection")
        layout.addWidget(box)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(host)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(340)
        dock = QDockWidget("Controls", self)
        dock.setObjectName("video-controls")
        dock.setWidget(scroll)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_actions(self) -> None:
        def action(text, slot, shortcut=None) -> QAction:
            act = QAction(text, self)
            act.triggered.connect(slot)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            return act

        self.act_open_source = action("Open &source…", self.open_source, "Ctrl+Shift+O")
        self.act_open_target = action("Open &destination…", self.open_target, "Ctrl+O")
        self.act_save = action("&Save video…", self.save_video, "Ctrl+S")
        self.act_save_frame = action("Save current frame…", self.save_frame)
        menu = self.menuBar().addMenu("&File")
        for act in (self.act_open_target, self.act_open_source, None, self.act_save,
                    self.act_save_frame, None):
            menu.addSeparator() if act is None else menu.addAction(act)
        menu.addAction(action("&Close", self.close, QKeySequence.StandardKey.Close))
        self._fill_examples(self.menuBar().addMenu("E&xamples"))
        for key, slot in (("Space", lambda: self.play_button.toggle()),
                          ("Right", lambda: self._step(1)), ("Left", lambda: self._step(-1))):
            self.addAction(action(key, slot, key))

        tools = QToolBar("Tools")
        tools.setObjectName("video-tools")
        self.addToolBar(tools)
        for act in (self.act_open_target, self.act_open_source, self.act_save):
            tools.addAction(act)
        tools.addSeparator()
        self.tool_group = QActionGroup(self)
        for key, label, shortcut in (("lasso", "Lasso", "L"), ("rect", "Rectangle", "R"),
                                     ("ellipse", "Ellipse", "E"), ("brush", "Brush", "B"),
                                     ("eraser", "Eraser", "X"), ("pan", "Pan", "H")):
            act = QAction(label, self, checkable=True)
            act.setShortcut(QKeySequence(shortcut))
            act.triggered.connect(lambda _=False, key=key: self._set_tool(key))
            self.tool_group.addAction(act)
            tools.addAction(act)
            act.setChecked(key == "lasso")
        fit = action("Fit to window", self.fit_views, "F")
        tools.addSeparator()
        tools.addAction(fit)

    def _fill_examples(self, menu) -> None:
        path = SAMPLES / "video" / "presets.json"
        try:
            self._presets = json.loads(path.read_text())
        except (OSError, ValueError):
            menu.addAction("(run `make samples` to create the examples)").setEnabled(False)
            return
        for key, preset in self._presets.items():
            act = menu.addAction(preset["title"])
            act.setStatusTip(preset.get("description", ""))
            act.triggered.connect(lambda _=False, key=key: self.load_preset(key))

    # ================================================================== helpers
    @property
    def n_frames(self) -> int:
        """Frames in the output: the shortest of the video inputs (1 for two images)."""
        lengths = [c.n for c in (self.source, self.target) if c is not None and not c.is_still]
        return min(lengths) if lengths else (1 if self.target is not None else 0)

    def settings(self) -> VideoSettings:
        """The current choices as :class:`lib.video_editing.VideoSettings`."""
        return VideoSettings(
            blend=self.blend_combo.currentData(), mode=self.mode_combo.currentData() or "seamless",
            solver=self.solver_combo.currentData(), temporal=self.temporal_combo.currentData(),
            history=self.history_spin.value(), decay=self.decay_spin.value(),
            falloff=self.falloff_spin.value(), lam=self.lam_spin.value(),
            sweeps=self.sweeps_spin.value(), blind_weight=self.blind_spin.value(),
            blind_margin=self.margin_spin.value(), suppress=self.suppress_check.isChecked(),
            mixed_sharpness=self.sharpness_spin.value(),
            mixed_sigma=self.choice_sigma_spin.value(),
            mixed_detail_sigma=self.detail_sigma_spin.value(),
            mixed_soft=self.soft_check.isChecked(),
            mixed_soft_sharpness=self.soft_sharpness_spin.value(),
            metrics=self.metrics_check.isChecked())

    def _set_tool(self, key: str) -> None:
        self.source_canvas.tool = key

    def fit_views(self) -> None:
        self.source_canvas.fit()
        self.target_canvas.fit()

    def _current_track(self) -> tracking.Track | None:
        """The tracked selection, or the key-frame selection held still if not tracked yet."""
        if self.selection is None or self.n_frames == 0:
            return None
        if self.track is not None and self.track.n == self.n_frames:
            return self.track
        return tracking.static_track(self.selection, self.n_frames, self.key)

    def offsets(self, trk: tracking.Track | None = None) -> list[tuple[int, int]] | None:
        trk = trk or self._current_track()
        if trk is None or self.offset_key is None:
            return None
        mode = self.placement_combo.currentData()
        target_track = self.target_track if mode == "target" else None
        return tracking.placement_offsets(trk, self.offset_key, mode, target_track)

    def _set_progress(self, done: int, total: int, text: str) -> None:
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.progress.setFormat(text)

    # ================================================================== loading
    def _load(self, path: str) -> Clip:
        return load_clip(path, max_frames=self.max_frames.value(),
                         max_width=self.max_width.value())

    def open_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open source", str(SAMPLES), MEDIA_FILTER)
        if path:
            self.set_source(self._load(path))

    def open_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open destination", str(SAMPLES), MEDIA_FILTER)
        if path:
            self.set_target(self._load(path))

    def _describe(self, clip: Clip) -> str:
        h, w = clip.shape[:2]
        kind = "image" if clip.is_still else f"{clip.n} frames @ {clip.fps:.0f} fps"
        return f"{w}x{h}, {kind}"

    def set_source(self, clip: Clip) -> None:
        self.source = clip
        self.source_info.setText(self._describe(clip))
        self.selection = None
        self.source_canvas.set_image(None)
        self._invalidate_track()
        self._after_inputs()

    def set_target(self, clip: Clip) -> None:
        self.target = clip
        self.target_info.setText(self._describe(clip))
        self.target_canvas.set_image(None)
        self.target_track = None
        self._after_inputs()

    def _after_inputs(self) -> None:
        n = self.n_frames
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(n - 1, 0))
        self.slider.blockSignals(False)
        self.t = min(self.t, max(n - 1, 0))
        self.result = None
        self._refresh(fit=True)
        self.request_preview()

    def load_preset(self, key: str) -> None:
        p = self._presets[key]
        self.set_source(self._load(str(SAMPLES / p["source"])))
        self.set_target(self._load(str(SAMPLES / p["target"])))
        for combo, value in ((self.tracker_combo, p.get("tracker", "klt")),
                             (self.placement_combo, p.get("placement", "follow")),
                             (self.blend_combo, p.get("blend", "poisson"))):
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(value))
            combo.blockSignals(False)
        self.smooth_spin.blockSignals(True)
        self.smooth_spin.setValue(int(p.get("smooth", 0)))
        self.smooth_spin.blockSignals(False)
        self._sync_method_widgets()
        for combo, value in ((self.mode_combo, p.get("mode", "seamless")),
                             (self.temporal_combo, p.get("temporal", "none"))):
            combo.setCurrentIndex(max(combo.findData(value), 0))
        self.key = int(p.get("key_frame", 0))
        self.t = self.key
        self.slider.setValue(self.key)
        self.selection = lib.load_mask(SAMPLES / p["source_mask"])
        self.offset_key = tuple(p.get("offset", (0, 0)))
        self._invalidate_track()
        self._refresh(fit=True)
        self.statusBar().showMessage(p.get("description", ""), 12000)
        if p.get("tracker", "static") != "static" and not self.source.is_still:
            self.run_tracking()
        elif self.placement_combo.currentData() == "target":
            self.run_tracking()
        self.request_preview()

    # ================================================================== selection & placement
    def _on_selection_changed(self) -> None:
        mask = self.source_canvas.mask
        self.selection = None if mask is None else mask.copy()
        self.key = self.t
        if self.selection is not None and self.offset_key is None and self.target is not None:
            self._initial_offset()
        self._invalidate_track()
        self._refresh()
        self.request_preview()

    def _initial_offset(self) -> None:
        ys, xs = lib.bounding_box(self.selection)
        th, tw = self.target.shape[:2]
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if ys.stop <= th and xs.stop <= tw:
            self.offset_key = (0, 0)
        else:
            self.offset_key = ((th - h) // 2 - ys.start, (tw - w) // 2 - xs.start)

    def _invalidate_track(self, *_args) -> None:
        self.track = None
        self.target_track = None
        self.result = None
        state = "not tracked yet (held still)" if self.selection is not None else \
            "Draw a loose selection around the subject on the source."
        if self.selection is not None:
            state = f"Key frame {self.key}: {state}."
        self.track_status.setText(state)

    def _patch_origin(self, t: int, trk: tracking.Track) -> tuple[int, int]:
        ys, xs = lib.bounding_box(trk.masks[min(t, trk.n - 1)])
        return ys.start, xs.start

    def _on_patch_moved(self) -> None:
        trk = self._current_track()
        offs = self.offsets(trk)
        if trk is None or offs is None:
            return
        pos = self.target_canvas.patch.pos()
        y0, x0 = self._patch_origin(self.t, trk)
        new = (int(round(pos.y())) - y0, int(round(pos.x())) - x0)
        dy, dx = new[0] - offs[self.t][0], new[1] - offs[self.t][1]
        if dy or dx:
            self.offset_key = (self.offset_key[0] + dy, self.offset_key[1] + dx)
            self.result = None
            self.request_preview()

    def _on_patch_released(self) -> None:
        if self.placement_combo.currentData() == "target":
            self.target_track = None  # the tracked destination region moved with the patch
            self.run_tracking()

    # ================================================================== settings
    def _on_blend_changed(self, *_args) -> None:
        self._sync_method_widgets()
        self._on_settings_changed()

    def _sync_method_widgets(self) -> None:
        blend = self.blend_combo.currentData()
        for combo, keys, labels in ((self.mode_combo, supported_modes(blend), MODES),
                                    (self.temporal_combo, supported_temporal(blend), TEMPORAL)):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for k in keys:
                combo.addItem(labels[k], k)
            combo.setCurrentIndex(max(combo.findData(current), 0))
            combo.blockSignals(False)
        self._sync_temporal_widgets()

    def _sync_temporal_widgets(self) -> None:
        blend = self.blend_combo.currentData()
        temporal = self.temporal_combo.currentData()
        self.blend_form.setRowVisible(self.solver_combo, blend == "poisson")
        self.blend_form.setRowVisible(self.suppress_check, blend == "mvc")
        mvc_mixed = blend == "mvc" and self.mode_combo.currentData() == "mixed"
        for w in (self.sharpness_spin, self.choice_sigma_spin, self.detail_sigma_spin):
            self.blend_form.setRowVisible(w, mvc_mixed)
        poisson_mixed = blend == "poisson" and self.mode_combo.currentData() == "mixed"
        self.blend_form.setRowVisible(self.soft_check, poisson_mixed)
        self.blend_form.setRowVisible(self.soft_sharpness_spin,
                                      poisson_mixed and self.soft_check.isChecked())
        rows = {
            "average": (self.history_spin, self.decay_spin, self.falloff_spin),
            "regularized": (self.lam_spin,),
            "spatiotemporal": (self.lam_spin, self.sweeps_spin),
            "blind": (self.blind_spin, self.margin_spin),
        }
        shown = set(rows.get(temporal, ()))
        for w in (self.history_spin, self.decay_spin, self.falloff_spin, self.lam_spin,
                  self.sweeps_spin, self.blind_spin, self.margin_spin):
            self.temporal_form.setRowVisible(w, w in shown)
        self.temporal_help.setText({
            "none": "Every frame is cloned independently.",
            "average": "Farbman et al. 2009, section 5.1: average the membranes of the last "
                       "frames, fading older ones out near the boundary.",
            "regularized": "Penalise changes of the correction f - g along the subject's "
                           "motion (a screened Poisson solve per frame).",
            "spatiotemporal": "Solve the whole clip as one space-time Poisson problem "
                              "(Wang et al.), by block Gauss-Seidel sweeps over time.",
            "blind": "Bonneel et al. 2015: post-process the per-frame result so that it "
                     "follows the optical flow of the cut-and-paste video.",
        }.get(temporal, ""))

    def _on_settings_changed(self, *_args) -> None:
        self._sync_temporal_widgets()
        if self.result is not None:
            self._result_stale = True
        self.request_preview()
        self._refresh()

    # ================================================================== display
    def _on_slider(self, value: int) -> None:
        self.t = value
        self._refresh()
        if not self._play_timer.isActive():
            self.request_preview()

    def _step(self, delta: int) -> None:
        if self.n_frames:
            self.slider.setValue((self.t + delta) % self.n_frames)

    def _toggle_play(self, on: bool) -> None:
        self.play_button.setText("Pause" if on else "Play")
        if on and self.n_frames > 1:
            fps = (self.target if self.target and not self.target.is_still else self.source).fps
            self._play_timer.start(int(1000 / max(fps, 1)))
        else:
            self._play_timer.stop()
            self.play_button.setChecked(False)

    def _next_frame(self) -> None:
        self._step(1)

    def _refresh(self, *_args, fit: bool = False) -> None:
        n = self.n_frames
        self.frame_label.setText(f"frame {self.t + 1 if n else 0} / {n}")
        trk = self._current_track()
        if self.source is not None:
            self.source_canvas.set_image(self.source.frame(self.t), reset_view=fit)
            if trk is not None:
                self.source_canvas.set_mask(trk.masks[min(self.t, trk.n - 1)])
        if self.target is not None:
            self.target_canvas.set_image(self._display_frame(trk), reset_view=fit)
        self._update_patch(trk)
        stale = " (out of date: process again)" if self.result is not None and \
            self._result_stale else ""
        self.target_title.setText("Destination - drag the dashed patch" + stale)
        self.act_save.setEnabled(self.result is not None)

    def _display_frame(self, trk) -> np.ndarray:
        view = self.view_combo.currentData()
        frame = self.target.frame(self.t)
        offs = self.offsets(trk)
        if view == "target" or trk is None or offs is None:
            return frame
        if view == "naive":
            try:
                return lib.naive_paste(self.source.frame(self.t), frame,
                                       trk.masks[min(self.t, trk.n - 1)], offs[self.t])
            except ValueError:
                return frame
        has_result = self.result is not None and self.t < len(self.result.frames)
        if has_result and not self._result_stale:
            return self.result.frames[self.t]
        if self.preview is not None and self.preview[0] == self.t:
            return self.preview[1]  # settings changed since processing: show them
        return self.result.frames[self.t] if has_result else frame

    def _update_patch(self, trk) -> None:
        patch = self.target_canvas.patch
        offs = self.offsets(trk)
        if trk is None or offs is None or self.source is None:
            patch.setVisible(False)
            return
        mask = trk.masks[min(self.t, trk.n - 1)]
        if not mask.any():
            patch.setVisible(False)
            return
        image, (y0, x0) = patch_image(self.source.frame(self.t), mask)
        ys, xs = lib.bounding_box(mask)
        patch.set_content(image, mask_path(mask[ys, xs]))
        patch.blockSignals(True)
        patch.setPos(QPointF(x0 + offs[self.t][1], y0 + offs[self.t][0]))
        patch.blockSignals(False)
        showing_result = self.view_combo.currentData() == "result" and (
            self.result is not None or (self.preview is not None and self.preview[0] == self.t))
        patch.set_show_pixels(not showing_result)
        patch.setVisible(True)

    # ================================================================== preview of one frame
    def request_preview(self) -> None:
        if self.live_check.isChecked():
            self._throttle.start()

    def _submit_preview(self) -> None:
        trk = self._current_track()
        offs = self.offsets(trk)
        if trk is None or offs is None or self.target is None:
            return
        settings = self.settings()
        settings.metrics = False
        source, target, t, cache = self.source, self.target, self.t, self.cache
        self._job_id += 1
        self.preview_worker.submit(self._job_id, lambda: (t, composite_frame(
            source, target, trk, offs, t, settings, cache)))

    def _on_preview(self, job_id: int, payload) -> None:
        if job_id != self._job_id:
            return
        t, (frame, info) = payload
        self.preview = (t, frame)
        cached = " (cached)" if info.get("cached") else ""
        self.stat_labels["preview"].setText(f"{info['ms']:.1f} ms{cached}")
        if t == self.t:
            self._refresh()

    def _on_preview_error(self, job_id: int, message: str) -> None:
        if job_id == self._job_id:
            self.statusBar().showMessage(message.strip().splitlines()[-1], 8000)

    # ================================================================== long tasks
    def _start_task(self, name: str, fn: Callable[[Callable, threading.Event], Any]) -> bool:
        if self._task is not None and self._task.is_alive():
            self.statusBar().showMessage("Busy: wait for the current task or cancel it.", 4000)
            return False
        self._cancel.clear()
        self.cancel_button.setEnabled(True)
        self.process_button.setEnabled(False)
        self.track_button.setEnabled(False)

        def report(done, total, text=""):
            self.signals.progress.emit(int(done), int(total), str(text))

        def run():
            try:
                result = fn(report, self._cancel)
            except Cancelled:
                self.signals.failed.emit(name, "Cancelled.")
            except Exception as exc:  # noqa: BLE001 - shown to the user
                msg = str(exc) if isinstance(exc, ValueError) else traceback.format_exc()
                self.signals.failed.emit(name, msg)
            else:
                self.signals.finished.emit(name, result)

        self._task = threading.Thread(target=run, daemon=True)
        self._task.start()
        return True

    def _on_progress(self, done: int, total: int, text: str) -> None:
        self._set_progress(done, total, f"{text}  %p%")

    def _task_done(self) -> None:
        self.cancel_button.setEnabled(False)
        self.process_button.setEnabled(True)
        self.track_button.setEnabled(True)

    def _on_task_failed(self, name: str, message: str) -> None:
        self._task_done()
        self._set_progress(0, 1, f"{name}: failed")
        self.statusBar().showMessage(message.strip().splitlines()[-1], 10000)
        if message != "Cancelled.":
            QMessageBox.warning(self, name.capitalize(), message[-2000:])

    def _tracking_job(self):
        source, target = self.source, self.target
        selection, key, n = self.selection, self.key, self.n_frames
        method = self.tracker_combo.currentData()
        smooth = self.smooth_spin.value()
        want_target = self.placement_combo.currentData() == "target"
        offset_key = self.offset_key
        known = self.track

        def job(report, cancel):
            trk = known
            if trk is None:
                if source.is_still:
                    trk = tracking.static_track(selection, n, key)
                else:
                    trk = tracking.track(source.frames[:n], selection, key=key, method=method,
                                         smooth=smooth, cancel=cancel,
                                         progress=lambda d, t: report(d, t, "tracking the subject"))
            ttrk = None
            if want_target and not target.is_still and offset_key is not None:
                region = _placed_box(selection, offset_key, target.shape)
                ttrk = tracking.track(target.frames[:n], region, key=key,
                                      method="klt" if method in ("static", "flow") else method,
                                      smooth=smooth, cancel=cancel,
                                      progress=lambda d, t: report(d, t, "tracking the destination"))
            return trk, ttrk
        return job

    def run_tracking(self) -> None:
        if self.selection is None or self.source is None or self.target is None:
            self.statusBar().showMessage("Open both inputs and select the subject first.", 4000)
            return
        self._start_task("tracking", self._tracking_job())

    def process(self) -> None:
        if self.selection is None or self.offset_key is None or self.target is None:
            self.statusBar().showMessage("Select the subject and place it first.", 4000)
            return
        settings = self.settings()
        try:
            settings.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "Process video", str(exc))
            return
        track_job = self._tracking_job()
        source, target = self.source, self.target
        offset_key, placement = self.offset_key, self.placement_combo.currentData()

        def job(report, cancel):
            trk, ttrk = track_job(report, cancel)
            offs = tracking.placement_offsets(trk, offset_key, placement, ttrk)
            result = composite_video(source, target, trk, offs, settings,
                                     progress=report, cancel=cancel)
            return trk, ttrk, result

        if self._start_task("processing", job):
            self.play_button.setChecked(False)

    def _on_task_finished(self, name: str, payload) -> None:
        self._task_done()
        if name == "tracking":
            self.track, ttrk = payload
            if ttrk is not None:
                self.target_track = ttrk
            self.track_status.setText(f"Tracked with {self.track.method} "
                                      f"({self.track.n} frames, key frame {self.key}).")
            self._set_progress(1, 1, "tracking done")
        else:
            self.track, ttrk, self.result = payload
            if ttrk is not None:
                self.target_track = ttrk
            self._result_stale = False
            self._show_stats(self.result.stats)
            self.view_combo.setCurrentIndex(0)
            self._set_progress(1, 1, f"done in {self.result.stats['total_s']:.1f} s")
        self._refresh()
        self.request_preview()

    def _show_stats(self, stats: dict) -> None:
        def fmt(key, unit="", digits=2):
            v = stats.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "-"
            return f"{v:.{digits}f}{unit}"
        self.stat_labels["frames"].setText(str(stats.get("frames", "-")))
        self.stat_labels["unknowns"].setText(f"{stats.get('unknowns', 0):,.0f}")
        self.stat_labels["ms_per_frame"].setText(fmt("ms_per_frame", " ms", 1))
        self.stat_labels["total_s"].setText(fmt("total_s", " s", 2))
        self.stat_labels["flicker"].setText(fmt("flicker"))
        self.stat_labels["warp_error"].setText(fmt("warp_error"))
        self.stat_labels["seam"].setText(fmt("seam"))
        if stats.get("fallbacks"):
            self.statusBar().showMessage(
                f"{stats['fallbacks']} frame(s) fell back to cut and paste.", 8000)

    # ================================================================== saving
    def save_video(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save video", "result.mp4",
                                              "Video (*.mp4 *.avi)")
        if not path:
            return
        fps = (self.target if not self.target.is_still else self.source).fps
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            write_video(path, self.result.frames, fps)
            self.statusBar().showMessage(f"Saved {path}", 5000)
        except OSError as exc:
            QMessageBox.warning(self, "Save video", str(exc))
        finally:
            QGuiApplication.restoreOverrideCursor()

    def save_frame(self) -> None:
        if self.target is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save frame", f"frame_{self.t:04d}.png",
                                              "Images (*.png *.jpg)")
        if path:
            lib.save_image(path, self._display_frame(self._current_track()))

    def run_sync(self) -> Any:
        """Process the video in the calling thread (tests and scripts)."""
        settings = self.settings()
        trk, ttrk = self._tracking_job()(lambda *a: None, threading.Event())
        self.track, self.target_track = trk, ttrk or self.target_track
        offs = tracking.placement_offsets(trk, self.offset_key,
                                          self.placement_combo.currentData(), ttrk)
        self.result = composite_video(self.source, self.target, trk, offs, settings)
        self._result_stale = False
        self._show_stats(self.result.stats)
        self._refresh()
        return self.result

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._cancel.set()
        self._play_timer.stop()
        self.preview_worker.stop()
        super().closeEvent(event)


def _placed_box(selection: np.ndarray, offset, target_shape) -> np.ndarray:
    """Bounding box of the placed selection in destination coordinates (region to track)."""
    ys, xs = lib.bounding_box(selection)
    dy, dx = offset
    h, w = target_shape[:2]
    box = np.zeros((h, w), bool)
    box[max(ys.start + dy, 0):min(ys.stop + dy, h), max(xs.start + dx, 0):min(xs.stop + dx, w)] = True
    if not box.any():
        raise ValueError("the subject is placed outside the destination")
    return box
