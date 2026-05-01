from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QImage, QPixmap, QPainter
from PyQt6.QtWidgets import QWidget, QSizePolicy


class VideoWidget(QWidget):
    """Displays raw video frames, letterboxed to fit the widget."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)
        self.setStyleSheet("background: #111;")

    def update_frame(self, frame_bgr: np.ndarray) -> None:
        h, w, ch = frame_bgr.shape
        rgb = frame_bgr[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._pixmap:
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

    def sizeHint(self) -> QSize:
        return QSize(640, 480)

    def content_rect(self) -> tuple[int, int, int, int]:
        """Returns (x, y, w, h) of the letterboxed content area within this widget."""
        if self._pixmap is None:
            return (0, 0, self.width(), self.height())
        pm_w = self._pixmap.width()
        pm_h = self._pixmap.height()
        ww = self.width()
        wh = self.height()
        scale = min(ww / pm_w, wh / pm_h)
        cw = int(pm_w * scale)
        ch = int(pm_h * scale)
        cx = (ww - cw) // 2
        cy = (wh - ch) // 2
        return (cx, cy, cw, ch)

    def frame_size(self) -> tuple[int, int] | None:
        """Returns (width, height) of the source frame, or None."""
        if self._pixmap is None:
            return None
        return self._pixmap.width(), self._pixmap.height()
