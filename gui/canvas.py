"""Zoomable image canvas with selection tools and a draggable source patch.

Scene coordinates are image pixel coordinates: pixel ``(x, y)`` covers the
unit square ``[x, x+1) x [y, y+1)``.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
)

from lib.masks import ellipse_mask, polygon_mask, rectangle_mask, stroke_mask

from .qt_utils import mask_path, overlay_image, to_pixmap

TOOLS = ("lasso", "rect", "ellipse", "brush", "eraser", "pan")
HANDLE_PX = 9  # on-screen size of the patch's resize handles


def cosmetic_pen(color: QColor, width: float = 1.5, dashed: bool = False) -> QPen:
    pen = QPen(color, width)
    pen.setCosmetic(True)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    return pen


class PatchItem(QGraphicsObject):
    """The selected source region, floating over the destination.

    It snaps to whole pixels; ``show_pixels`` toggles between the semi-
    transparent source pixels and a bare outline (when a result is shown).
    Dragging one of the corner handles resizes it about its centre: the item
    only reports the requested size (``resize_dragged``, as a ratio to the size
    when the drag started); the owner resamples the source and updates it.
    """

    moved = Signal()
    released = Signal()
    resize_started = Signal()
    resize_dragged = Signal(float)
    wheel_resized = Signal(float)  # multiplicative factor (Ctrl + wheel over the patch)

    def __init__(self) -> None:
        super().__init__()
        self._image = QImage()
        self._outline = QPainterPath()
        self._scale = 1.0
        self.show_pixels = True
        self._resizing: tuple[QPointF, float] | None = None  # (centre in scene, start distance)
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setZValue(10)

    def set_content(self, image: QImage, outline: QPainterPath) -> None:
        self.prepareGeometryChange()
        self._image = image
        self._outline = outline
        self.update()

    def set_show_pixels(self, show: bool) -> None:
        if show != self.show_pixels:
            self.show_pixels = show
            self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF(0, 0, self._image.width(), self._image.height()).adjusted(-2, -2, 2, 2)

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: ARG002
        if self.show_pixels and not self._image.isNull():
            painter.setOpacity(0.85)
            painter.drawImage(QPointF(0, 0), self._image)
            painter.setOpacity(1.0)
        painter.setPen(cosmetic_pen(QColor(20, 20, 20), 3.0))
        painter.drawPath(self._outline)
        painter.setPen(cosmetic_pen(QColor(255, 220, 60), 1.5, dashed=True))
        painter.drawPath(self._outline)
        painter.setPen(cosmetic_pen(QColor(20, 20, 20), 1.0))
        painter.setBrush(QColor(255, 220, 60))
        for handle in self.handles():
            painter.drawRect(handle)

    # ------------------------------------------------------------------ resize handles
    def handles(self) -> list[QRectF]:
        """Corner handles (top-left, top-right, bottom-left, bottom-right) in item
        coordinates, inside the patch so that they need no extra bounding area."""
        w, h = self._image.width(), self._image.height()
        if w == 0 or h == 0:
            return []
        views = self.scene().views() if self.scene() is not None else []
        zoom = views[0].transform().m11() if views else 1.0
        s = min(HANDLE_PX / zoom, w / 3, h / 3)
        return [QRectF(x, y, s, s) for y in (0, h - s) for x in (0, w - s)]

    def handle_at(self, pos: QPointF) -> int | None:
        for i, handle in enumerate(self.handles()):
            if handle.contains(pos):
                return i
        return None

    def _centre(self) -> QPointF:
        return self.mapToScene(QPointF(self._image.width() / 2, self._image.height() / 2))

    @staticmethod
    def _distance(a: QPointF, b: QPointF) -> float:
        return float(np.hypot(a.x() - b.x(), a.y() - b.y()))

    def hoverMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        i = self.handle_at(event.pos())
        if i is None:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif i in (0, 3):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if (event.button() == Qt.MouseButton.LeftButton
                and self.handle_at(event.pos()) is not None):
            centre = self._centre()
            self._resizing = (centre, max(self._distance(event.scenePos(), centre), 1.0))
            self.resize_started.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._resizing is not None:
            centre, d0 = self._resizing
            self.resize_dragged.emit(self._distance(event.scenePos(), centre) / d0)
            return
        super().mouseMoveEvent(event)

    def itemChange(self, change, value):  # noqa: N802 (Qt API)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            return QPointF(round(value.x()), round(value.y()))
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.moved.emit()
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._resizing is not None:
            self._resizing = None
        else:
            super().mouseReleaseEvent(event)
        self.released.emit()


class ImageCanvas(QGraphicsView):
    """Shows an image, an editable selection mask and (optionally) a patch."""

    mask_changed = Signal()
    cursor_moved = Signal(int, int)

    def __init__(self, accent: QColor, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor(48, 48, 52)))
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)
        # pan with the middle button / Pan tool instead of scrollbars
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.accent = accent

        self._image_item = QGraphicsPixmapItem()
        self._image_item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
        self._overlay_item = QGraphicsPixmapItem()
        self._overlay_item.setZValue(1)
        self._outline_item = QGraphicsPathItem()
        self._outline_item.setZValue(2)
        self._outline_item.setPen(cosmetic_pen(accent, 1.5))
        self._preview_item = QGraphicsPathItem()
        self._preview_item.setZValue(20)
        for item in (self._image_item, self._overlay_item, self._outline_item, self._preview_item):
            self.scene().addItem(item)
        self.patch = PatchItem()
        self.patch.setVisible(False)
        self.scene().addItem(self.patch)

        self.image: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.tool = "lasso"
        self.brush_radius = 12
        self.selection_enabled = True
        self._points: list[tuple[float, float]] = []
        self._anchor: QPointF | None = None
        self._mode = "replace"
        self._panning = False
        self._pan_last = None

    # ------------------------------------------------------------------ image & mask
    def set_image(self, image: np.ndarray | None, *, reset_view: bool = False) -> None:
        old_shape = None if self.image is None else self.image.shape[:2]
        self.image = image
        if image is None:
            self._image_item.setPixmap(QPixmap())
            self.set_mask(None)
            return
        self._image_item.setPixmap(to_pixmap(image))
        self.scene().setSceneRect(QRectF(-50, -50, image.shape[1] + 100, image.shape[0] + 100))
        if old_shape != image.shape[:2]:
            self.set_mask(None)
            reset_view = True
        if reset_view:
            self.fit()

    def set_mask(self, mask: np.ndarray | None, *, notify: bool = False) -> None:
        if mask is not None and not mask.any():
            mask = None
        self.mask = mask
        if mask is None:
            self._overlay_item.setPixmap(QPixmap())
            self._outline_item.setPath(QPainterPath())
        else:
            color = (self.accent.red(), self.accent.green(), self.accent.blue())
            self._overlay_item.setPixmap(QPixmap.fromImage(overlay_image(mask, color, 55)))
            self._outline_item.setPath(mask_path(mask))
        if notify:
            self.mask_changed.emit()

    def clear_mask(self) -> None:
        self.set_mask(None, notify=True)

    def set_overlay_visible(self, visible: bool) -> None:
        self._overlay_item.setVisible(visible)
        self._outline_item.setVisible(visible)

    # ------------------------------------------------------------------ view
    def fit(self) -> None:
        if self.image is not None:
            self.resetTransform()
            self.fitInView(self._image_item, Qt.AspectRatioMode.KeepAspectRatio)
            self._update_smoothing()

    def zoom(self, factor: float) -> None:
        current = self.transform().m11()
        factor = max(0.02 / current, min(factor, 64.0 / current))
        self.scale(factor, factor)
        self._update_smoothing()

    def _update_smoothing(self) -> None:
        # nearest-neighbour when zoomed in, so individual pixels are visible
        smooth = self.transform().m11() < 2.0
        mode = (Qt.TransformationMode.SmoothTransformation if smooth
                else Qt.TransformationMode.FastTransformation)
        self._image_item.setTransformationMode(mode)

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt API)
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier
                and self._over_patch(event)):
            self.patch.wheel_resized.emit(1.1 ** steps)  # resize the patch, not the view
            return
        self.zoom(1.2 ** steps)

    # ------------------------------------------------------------------ mouse
    def _scene_pos(self, event) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def _wants_pan(self, event) -> bool:
        return (event.button() == Qt.MouseButton.MiddleButton or self.tool == "pan"
                or (event.button() == Qt.MouseButton.LeftButton
                    and not self.selection_enabled and not self._over_patch(event)))

    def _over_patch(self, event) -> bool:
        if not self.patch.isVisible():
            return False
        item = self.itemAt(event.position().toPoint())
        return item is self.patch

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self.image is None:
            return
        if self._wants_pan(event):
            self._panning = True
            self._pan_last = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if (event.button() == Qt.MouseButton.LeftButton and self.selection_enabled
                and not self._over_patch(event)):
            mods = event.modifiers()
            if self.tool == "eraser" or mods & (Qt.KeyboardModifier.AltModifier
                                                | Qt.KeyboardModifier.ControlModifier):
                self._mode = "subtract"
            elif self.tool == "brush" or mods & Qt.KeyboardModifier.ShiftModifier:
                self._mode = "add"
            else:
                self._mode = "replace"
            p = self._scene_pos(event)
            self._anchor = p
            self._points = [(p.x(), p.y())]
            self._update_preview(p)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        p = self._scene_pos(event)
        self.cursor_moved.emit(int(np.floor(p.x())), int(np.floor(p.y())))
        if self._panning:
            delta = event.position() - self._pan_last
            self._pan_last = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            return
        if self._anchor is not None:
            if self.tool in ("lasso", "brush", "eraser"):
                self._points.append((p.x(), p.y()))
            self._update_preview(p)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._panning:
            self._panning = False
            self.viewport().unsetCursor()
            return
        if self._anchor is not None:
            self._finish_selection(self._scene_pos(event))
            return
        super().mouseReleaseEvent(event)

    def _update_preview(self, p: QPointF) -> None:
        path = QPainterPath()
        a = self._anchor
        if self.tool == "rect":
            path.addRect(QRectF(a, p).normalized())
        elif self.tool == "ellipse":
            path.addEllipse(QRectF(a, p).normalized())
        elif self._points:
            path.moveTo(*self._points[0])
            for x, y in self._points[1:]:
                path.lineTo(x, y)
        if self.tool in ("brush", "eraser"):
            pen = QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 110),
                       2 * self.brush_radius)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        else:
            pen = cosmetic_pen(QColor(255, 255, 255), 1.5, dashed=True)
        self._preview_item.setPen(pen)
        self._preview_item.setPath(path)

    def _finish_selection(self, p: QPointF) -> None:
        shape = self.image.shape
        a = self._anchor
        self._anchor = None
        self._preview_item.setPath(QPainterPath())
        if self.tool == "rect":
            x0, x1 = sorted((a.x(), p.x()))
            y0, y1 = sorted((a.y(), p.y()))
            new = rectangle_mask(shape, (np.floor(x0), np.floor(y0)),
                                 (np.ceil(x1) - np.floor(x0), np.ceil(y1) - np.floor(y0)))
        elif self.tool == "ellipse":
            c = ((a.x() + p.x()) / 2, (a.y() + p.y()) / 2)
            new = ellipse_mask(shape, c, (abs(p.x() - a.x()) / 2, abs(p.y() - a.y()) / 2))
        elif self.tool in ("brush", "eraser"):
            new = stroke_mask(shape, self._points, self.brush_radius)
        else:
            new = polygon_mask(shape, self._points)
        self._points = []
        current = self.mask if self.mask is not None else np.zeros(shape[:2], bool)
        if self._mode == "add":
            new = current | new
        elif self._mode == "subtract":
            new = current & ~new
        if new.all():  # Ω may not cover the entire image (∂Ω would be empty)
            new[0, :] = new[-1, :] = new[:, 0] = new[:, -1] = False
        self.set_mask(new, notify=True)
