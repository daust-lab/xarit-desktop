from __future__ import annotations

from PyQt6.QtCore import QSettings

DEFAULTS: dict[str, object] = {
    "stream/url": "",
    "inference/conf_threshold": 0.25,
    "inference/iou_threshold": 0.45,
    "inference/every_n_frames": 2,
    "model/path": "",
    "model/labels_path": "",
    "model/architecture": "yolov8",
    "window/geometry": None,
    "window/state": None,
}


class AppSettings:
    _ORG = "Xarit"
    _APP = "xarit-desktop"

    def __init__(self) -> None:
        self._qs = QSettings(self._ORG, self._APP)

    def get(self, key: str) -> object:
        default = DEFAULTS.get(key)
        value = self._qs.value(key, default)
        if isinstance(default, float) and value is not None:
            return float(value)
        if isinstance(default, int) and value is not None:
            return int(value)
        return value

    def set(self, key: str, value: object) -> None:
        self._qs.setValue(key, value)

    def sync(self) -> None:
        self._qs.sync()
