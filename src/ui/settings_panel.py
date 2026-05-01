from __future__ import annotations

from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtWidgets import (
    QDockWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QDoubleSpinBox, QSlider, QSpinBox, QGroupBox,
)


class _LabelledSlider(QWidget):
    """Paired QDoubleSpinBox + QSlider kept in sync."""

    value_changed = pyqtSignal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        decimals: int = 2,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._scale = 10 ** decimals

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label))

        row = QHBoxLayout()
        self._spin = QDoubleSpinBox()
        self._spin.setRange(minimum, maximum)
        self._spin.setDecimals(decimals)
        self._spin.setSingleStep(0.01)
        self._spin.setFixedWidth(70)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(int(minimum * self._scale), int(maximum * self._scale))

        row.addWidget(self._spin)
        row.addWidget(self._slider)
        layout.addLayout(row)

        self._spin.valueChanged.connect(self._spin_changed)
        self._slider.valueChanged.connect(self._slider_changed)

    def _spin_changed(self, v: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(int(v * self._scale))
        self._slider.blockSignals(False)
        self.value_changed.emit(v)

    def _slider_changed(self, v: int) -> None:
        val = v / self._scale
        self._spin.blockSignals(True)
        self._spin.setValue(val)
        self._spin.blockSignals(False)
        self.value_changed.emit(val)

    def set_value(self, v: float) -> None:
        self._spin.setValue(v)

    @property
    def value(self) -> float:
        return self._spin.value()


class SettingsPanel(QDockWidget):
    """Side dock with all runtime-configurable inference settings."""

    conf_threshold_changed = pyqtSignal(float)
    iou_threshold_changed = pyqtSignal(float)
    every_n_frames_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Settings", parent)
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Inference group
        inf_group = QGroupBox("Inference")
        inf_layout = QVBoxLayout(inf_group)

        self._conf_slider = _LabelledSlider("Confidence Threshold", 0.0, 1.0)
        self._conf_slider.set_value(0.25)
        self._conf_slider.value_changed.connect(self.conf_threshold_changed)
        inf_layout.addWidget(self._conf_slider)

        self._iou_slider = _LabelledSlider("IoU Threshold (NMS)", 0.0, 1.0)
        self._iou_slider.set_value(0.45)
        self._iou_slider.value_changed.connect(self.iou_threshold_changed)
        inf_layout.addWidget(self._iou_slider)

        freq_row = QHBoxLayout()
        freq_row.addWidget(QLabel("Infer every N frames:"))
        self._freq_spin = QSpinBox()
        self._freq_spin.setRange(1, 60)
        self._freq_spin.setValue(2)
        self._freq_spin.valueChanged.connect(self.every_n_frames_changed)
        freq_row.addWidget(self._freq_spin)
        inf_layout.addLayout(freq_row)

        layout.addWidget(inf_group)
        layout.addStretch()

        self.setWidget(container)
        self.setMinimumWidth(220)

    def load_values(
        self,
        conf: float,
        iou: float,
        every_n: int,
    ) -> None:
        self._conf_slider.set_value(conf)
        self._iou_slider.set_value(iou)
        self._freq_spin.setValue(every_n)
