from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Detection:
    """Single object detection result in original frame coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str = ""

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class InferenceStats:
    inference_fps: float = 0.0
    avg_latency_ms: float = 0.0
    dropped_frames: int = 0
    display_fps: float = 0.0
