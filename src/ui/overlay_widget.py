from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QColor, QPen, QFont, QFontMetrics
from PyQt6.QtWidgets import QWidget

from src.models.detection import Detection

_PALETTE = [
    QColor(255, 56, 56),
    QColor(255, 157, 151),
    QColor(255, 112, 31),
    QColor(255, 178, 29),
    QColor(207, 210, 49),
    QColor(72, 249, 10),
    QColor(146, 234, 43),
    QColor(13, 226, 130),
    QColor(11, 227, 210),
    QColor(44, 172, 245),
    QColor(30, 107, 255),
    QColor(139, 67, 236),
]

# Status colours for xarit classification categories
_STATUS_COLORS: dict[str, QColor] = {
    "healthy":        QColor(72, 200, 80),
    "diseased":       QColor(220, 50, 50),
    "dehydrated":     QColor(255, 165, 0),
    "insect damage":  QColor(180, 50, 220),
}


def _class_color(class_id: int, label: str = "") -> QColor:
    lower = label.lower()
    for key, color in _STATUS_COLORS.items():
        if key in lower:
            return color
    return _PALETTE[class_id % len(_PALETTE)]


def _is_classification(det: Detection) -> bool:
    """Zero-size box signals a classification result (no spatial box)."""
    return det.x1 == 0 and det.y1 == 0 and det.x2 == 0 and det.y2 == 0


class OverlayWidget(QWidget):
    """
    Transparent widget stacked on top of VideoWidget.

    - Object detections: draws bounding boxes with labels.
    - Classification results (zero-box): draws stacked label pills at top-left.
    """

    def __init__(self, video_widget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._video = video_widget
        self._detections: list[Detection] = []
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")

    def update_detections(self, detections: list[Detection]) -> None:
        self._detections = detections
        self.update()

    def paintEvent(self, event) -> None:
        if not self._detections:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        classification = [d for d in self._detections if _is_classification(d)]
        spatial = [d for d in self._detections if not _is_classification(d)]

        if classification:
            self._draw_classification(painter, classification)
        if spatial:
            self._draw_boxes(painter, spatial)

    def _draw_classification(self, painter: QPainter, dets: list[Detection]) -> None:
        font = QFont("Arial", 11, QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetrics(font)

        sub_font = QFont("Arial", 9)
        sub_fm = QFontMetrics(sub_font)

        margin = 10
        pill_h = fm.height() + 8
        y = margin

        for det in dets:
            color = _class_color(det.class_id, det.label)

            # Parse label: "Apple Scab [Diseased]"
            label_text = det.label
            bracket = label_text.find(" [")
            if bracket != -1:
                main_text = label_text[:bracket]
                tag_text = label_text[bracket + 2:].rstrip("]")
            else:
                main_text = label_text
                tag_text = ""

            conf_text = f"{det.confidence:.0%}"
            display = f"{main_text}  {conf_text}"
            text_w = fm.horizontalAdvance(display) + 20
            pill_w = text_w

            # Pill background
            bg = QColor(color)
            bg.setAlpha(200)
            painter.setBrush(bg)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(margin, y, pill_w, pill_h, 6, 6)

            # Main label text
            painter.setPen(Qt.GlobalColor.white)
            painter.setFont(font)
            painter.drawText(margin + 10, y + fm.ascent() + 4, display)

            y += pill_h + 4

            # Tag sub-label (Healthy / Diseased / etc.)
            if tag_text:
                tag_color = _STATUS_COLORS.get(tag_text.lower(), color)
                tag_bg = QColor(tag_color)
                tag_bg.setAlpha(160)
                tag_w = sub_fm.horizontalAdvance(tag_text) + 14
                tag_h = sub_fm.height() + 4
                painter.setBrush(tag_bg)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(margin + 4, y, tag_w, tag_h, 4, 4)
                painter.setPen(Qt.GlobalColor.white)
                painter.setFont(sub_font)
                painter.drawText(margin + 11, y + sub_fm.ascent() + 2, tag_text)
                y += tag_h + 6

        painter.end()

    def _draw_boxes(self, painter: QPainter, dets: list[Detection]) -> None:
        frame_size = self._video.frame_size()
        if frame_size is None:
            painter.end()
            return

        font = QFont("Arial", 9)
        painter.setFont(font)
        fm = QFontMetrics(font)

        cx, cy, cw, ch = self._video.content_rect()
        fw, fh = frame_size
        if fw == 0 or fh == 0:
            painter.end()
            return

        scale_x = cw / fw
        scale_y = ch / fh

        for det in dets:
            color = _class_color(det.class_id, det.label)
            painter.setPen(QPen(color, 2))

            x1 = cx + int(det.x1 * scale_x)
            y1 = cy + int(det.y1 * scale_y)
            x2 = cx + int(det.x2 * scale_x)
            y2 = cy + int(det.y2 * scale_y)
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)

            label = f"{det.label} {det.confidence:.0%}"
            text_w = fm.horizontalAdvance(label) + 6
            text_h = fm.height() + 2
            label_y = y1 - text_h if y1 - text_h >= 0 else y1

            bg = QColor(color)
            bg.setAlpha(180)
            painter.fillRect(x1, label_y, text_w, text_h, bg)
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(x1 + 3, label_y + fm.ascent() + 1, label)

        painter.end()
