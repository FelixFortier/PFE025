from dataclasses import dataclass

from PyQt5.QtCore import Qt, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QPainter, QPen
from PyQt5.QtWidgets import (
    QWidget,
    QDialog,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
)
from flash_calibrator import ROI

print("ROIDialog: imports done")

class ROISelectionWidget(QWidget):

    #roiChanged = pyqtSignal()

    def __init__(self, frame, pixmap, parent=None):
        super().__init__(parent)
        self._frame = frame
        self._pixmap = pixmap
        self._drawing = False
        self._start_point = QPoint()
        self._end_point = QPoint()
        self._roi_rect = None
        self.setMouseTracking(True)

    def clearROI(self):
        self._roi_rect = None
        self.update()

    # When LeftClick is pressed : 
    # - Start drawing
    # - Save start point
    # - Save end point
    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if not self._image_rect().contains(event.pos()):
            return
        self._drawing = True
        self._start_point = event.pos()
        self._end_point = event.pos()
        self.update()

    # If drawing, when mouse moves : 
    # - Update end point continuously
    def mouseMoveEvent(self, event):
        if not self._drawing:
            return
        self._end_point = event.pos()
        self.update()

    #If drawing, when LeftClick is released : 
    # - Stop drawing
    # - Create Rect from start & end points
    def mouseReleaseEvent(self, event):
        if not self._drawing:
            return
        self._drawing = False
        self._end_point = event.pos()
        self._roi_rect = QRect(
            self._start_point,
            self._end_point,
        ).normalized()
        #self.roiChanged.emit()
        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)
        try:
            image_rect = self._image_rect()
            painter.drawPixmap(image_rect, self._pixmap)
            pen = QPen(Qt.red)
            pen.setWidth(2)
            painter.setPen(pen)
            #Continuously draw rectangle using the start and end points
            if self._drawing:
                rect = QRect(
                    self._start_point,
                    self._end_point
                ).normalized()
                painter.drawRect(rect)
            elif self._roi_rect is not None:
                painter.drawRect(self._roi_rect)
        finally:
            painter.end()
    # The image is likely scaled down from the original.
    # The coordinates of the drawn rectangle need to be scaled to the original size for future analysis
    def convertToCoords(self):

        if self._roi_rect is None:
            return None
        image_rect = self._image_rect()
        frame_h, frame_w = self._frame.shape[:2]
        scale_x = frame_w / image_rect.width()
        scale_y = frame_h / image_rect.height()

        x1 = int((self._roi_rect.left() - image_rect.left()) * scale_x)
        y1 = int((self._roi_rect.top() - image_rect.top())* scale_y)
        x2 = int((self._roi_rect.right() - image_rect.left()) * scale_x)
        y2 = int((self._roi_rect.bottom() - image_rect.top())* scale_y)

        x1 = max(0, min(x1, frame_w - 1))
        x2 = max(0, min(x2, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        y2 = max(0, min(y2, frame_h - 1))

        return ROI(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1
        )

    # The image might not fill the whole widget. 
    # Returns the coordinates of the rectangle with actual pixels in it.
    # Everything outside that rectangle is just empty margins.
    def _image_rect(self):

        pw = self._pixmap.width()
        ph = self._pixmap.height()

        if pw <= 0 or ph <= 0:
            return QRect()

        scale = min(self.width() / pw, self.height() / ph)

        draw_w = int(pw * scale)
        draw_h = int(ph * scale)

        x = (self.width() - draw_w) // 2
        y = (self.height() - draw_h) // 2

        return QRect(x,y,draw_w, draw_h)

print("ROIDialog: ROISelectionWidget done")

class ROIDialog(QDialog):

    def __init__(self, frame, pixmap, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Select ROI")
        self.resize(1600, 1000)
        self._saved_roi = None
        self._roi_widget = ROISelectionWidget(
            frame,
            pixmap,
            self
        )

        btn_reset = QPushButton("Reset")
        btn_cancel = QPushButton("Cancel")
        btn_save = QPushButton("Save ROI")

        btn_reset.clicked.connect(self._on_reset)
        btn_cancel.clicked.connect(self._on_cancel)
        btn_save.clicked.connect(self._on_save)

        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(btn_reset)
        buttons.addWidget(btn_cancel)
        buttons.addWidget(btn_save)

        layout = QVBoxLayout(self)
        layout.addWidget(self._roi_widget, 1)
        layout.addLayout(buttons)

    def roi(self):
        return self._saved_roi

    def _on_reset(self):
        self._roi_widget.clearROI()

    def _on_cancel(self):
        self.reject()

    def _on_save(self):
        roi = self._roi_widget.convertToCoords()
        if roi is None:
            return
        self._saved_roi = roi
        self.accept()

print("ROIDialog: ROIDialog done")