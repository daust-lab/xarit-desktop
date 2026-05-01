from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .detection import Detection


class Detector(ABC):
    """Abstract base class for all object detectors."""

    def __init__(self, model_path: str, labels: list[str]) -> None:
        self.model_path = model_path
        self.labels = labels
        self._load(model_path)

    @abstractmethod
    def _load(self, path: str) -> None:
        """Load model weights from path."""

    @abstractmethod
    def infer(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        """Run inference and return detections in original frame coordinates."""

    def _label(self, class_id: int) -> str:
        if 0 <= class_id < len(self.labels):
            return self.labels[class_id]
        return str(class_id)
