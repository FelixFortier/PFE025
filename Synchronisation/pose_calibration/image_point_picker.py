"""
image_point_picker.py – shows one camera image at full resolution for clicking points.

    wheel          zoom around the mouse
    right/middle   drag to pan
    left click     clicked(u, v): pixel-centre coordinates at source resolution (pixel i spans
                   [i, i+1], so the middle of pixel 0 is 0.5)
    double-click   fit the whole image again (right/middle button)

Masked pixels (valid_mask False) are tinted red: a click there is refused by the step.
Markers are drawn as numbered crosses (label, u, v, colour).
"""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtWidgets import QSizePolicy, QWidget

MIN_ZOOM_FACTOR = 0.5          # relative to "fit"
MAX_PIXEL_SIZE = 40.0          # screen pixels per image pixel at most
MARKER_COLOUR = QColor(255, 215, 0)


def bgr_to_qimage(image_bgr: np.ndarray, valid_mask: np.ndarray | None = None) -> QImage:
    rgb = np.ascontiguousarray(image_bgr[..., ::-1])
    if valid_mask is not None and valid_mask.shape == rgb.shape[:2] and not valid_mask.all():
        rgb = rgb.copy()
        invalid = ~valid_mask
        rgb[invalid] = (rgb[invalid] * 0.5 + np.array([128, 0, 0])).astype(np.uint8)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()


class ImagePointPickerWidget(QWidget):
    clicked = pyqtSignal(float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._image: QImage | None = None
        self._markers: list[tuple[str, float, float, QColor]] = []
        self._scale = 1.0                       # screen pixels per image pixel
        self._offset = QPointF(0, 0)            # screen position of image coordinate (0, 0)
        self._drag_start: QPointF | None = None
        self._hover: tuple[float, float] | None = None
        self.message = ""                       # drawn at the bottom (e.g. why a click was refused)

    # ── content ──
    def set_image(self, image_bgr: np.ndarray | None, valid_mask: np.ndarray | None = None) -> None:
        self._image = None if image_bgr is None else bgr_to_qimage(image_bgr, valid_mask)
        self._markers = []
        self.fit()

    def set_markers(self, markers: list[tuple]) -> None:
        """[(label, u, v)] or [(label, u, v, QColor)] in pixel-centre coordinates."""
        self._markers = [(m[0], float(m[1]), float(m[2]), m[3] if len(m) > 3 else MARKER_COLOUR) for m in markers]
        self.update()

    def set_message(self, text: str) -> None:
        self.message = text
        self.update()

    def image_size(self) -> tuple[int, int] | None:
        return None if self._image is None else (self._image.width(), self._image.height())

    # ── view ──
    def fit(self) -> None:
        if self._image is None or self.width() == 0:
            self.update()
            return
        self._scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        self._offset = QPointF((self.width() - self._image.width() * self._scale) / 2,
                               (self.height() - self._image.height() * self._scale) / 2)
        self.update()

    def to_image(self, position: QPointF) -> tuple[float, float]:
        return ((position.x() - self._offset.x()) / self._scale, (position.y() - self._offset.y()) / self._scale)

    def to_screen(self, u: float, v: float) -> QPointF:
        return QPointF(self._offset.x() + u * self._scale, self._offset.y() + v * self._scale)

    def zoom_at(self, position: QPointF, factor: float) -> None:
        if self._image is None:
            return
        fit_scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        new_scale = float(np.clip(self._scale * factor, fit_scale * MIN_ZOOM_FACTOR, MAX_PIXEL_SIZE))
        u, v = self.to_image(position)
        self._scale = new_scale
        self._offset = QPointF(position.x() - u * new_scale, position.y() - v * new_scale)
        self.update()

    # ── Qt events ──
    def resizeEvent(self, event):
        self.fit()
        super().resizeEvent(event)

    def wheelEvent(self, event):
        self.zoom_at(QPointF(event.pos()), 1.25 if event.angleDelta().y() > 0 else 0.8)

    def mousePressEvent(self, event):
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._drag_start = QPointF(event.pos())
        elif event.button() == Qt.LeftButton and self._image is not None:
            u, v = self.to_image(QPointF(event.pos()))
            if 0 <= u < self._image.width() and 0 <= v < self._image.height():
                self.clicked.emit(u, v)

    def mouseMoveEvent(self, event):
        position = QPointF(event.pos())
        if self._drag_start is not None:
            self._offset += position - self._drag_start
            self._drag_start = position
        self._hover = self.to_image(position) if self._image is not None else None
        self.update()

    def mouseReleaseEvent(self, event):
        self._drag_start = None

    def mouseDoubleClickEvent(self, event):
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self.fit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(20, 20, 20))
        if self._image is None:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignCenter, "no image")
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform, self._scale < 1.0)
        target = QRectF(self._offset.x(), self._offset.y(), self._image.width() * self._scale,
                        self._image.height() * self._scale)
        painter.drawImage(target, self._image)
        painter.setRenderHint(QPainter.Antialiasing, True)
        font = QFont()
        font.setBold(True)
        font.setPointSize(10)
        painter.setFont(font)
        for label, u, v, colour in self._markers:
            point = self.to_screen(u, v)
            painter.setPen(QPen(QColor(0, 0, 0), 4))
            painter.drawLine(point + QPointF(-9, 0), point + QPointF(9, 0))
            painter.drawLine(point + QPointF(0, -9), point + QPointF(0, 9))
            painter.setPen(QPen(colour, 2))
            painter.drawLine(point + QPointF(-9, 0), point + QPointF(9, 0))
            painter.drawLine(point + QPointF(0, -9), point + QPointF(0, 9))
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            painter.drawText(point + QPointF(8, -7), label)
            painter.setPen(QPen(colour, 1))
            painter.drawText(point + QPointF(7, -8), label)
        painter.setPen(QColor(230, 230, 230))
        status = []
        if self._hover is not None:
            status.append(f"u {self._hover[0]:.1f}  v {self._hover[1]:.1f}   (wheel: zoom, right-drag: pan, "
                          f"right double-click: fit)")
        if self.message:
            status.append(self.message)
        if status:
            painter.fillRect(QRectF(0, self.height() - 20 * len(status) - 4, self.width(), 20 * len(status) + 4),
                             QColor(0, 0, 0, 170))
            for index, text in enumerate(status):
                painter.drawText(QPointF(8, self.height() - 20 * (len(status) - index) + 12), text)
