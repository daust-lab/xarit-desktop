from __future__ import annotations

import queue
import time
from typing import TYPE_CHECKING

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from src.models.detection import Detection, InferenceStats

if TYPE_CHECKING:
    from src.models.detector import Detector


class InferenceWorker(QThread):
    """
    Runs ML inference in a dedicated thread.

    Consumes frames from a bounded queue (drop-oldest policy).
    Emits detections_ready after each successful inference run.
    """

    detections_ready = pyqtSignal(list)   # list[Detection]
    stats_updated = pyqtSignal(object)    # InferenceStats

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._detector: Detector | None = None
        self._conf_threshold = 0.25
        self._iou_threshold = 0.45
        self._running = False

        self._inference_count = 0
        self._total_latency = 0.0
        self._dropped = 0
        self._last_stats_time = time.monotonic()

    def set_detector(self, detector: Detector) -> None:
        self._detector = detector

    def set_conf_threshold(self, value: float) -> None:
        self._conf_threshold = value

    def set_iou_threshold(self, value: float) -> None:
        self._iou_threshold = value

    def submit_frame(self, frame: np.ndarray) -> None:
        """Put frame into queue. Drops oldest frame if full (live-feed semantics)."""
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped += 1
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self._dropped += 1

    def stop(self) -> None:
        self._running = False
        # Unblock the blocking get()
        try:
            self._queue.put_nowait(None)  # type: ignore[arg-type]
        except queue.Full:
            pass

    def run(self) -> None:
        self._running = True
        while self._running:
            try:
                frame = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if frame is None or self._detector is None:
                continue

            t0 = time.monotonic()
            try:
                detections: list[Detection] = self._detector.infer(
                    frame, self._conf_threshold, self._iou_threshold
                )
            except Exception as exc:
                print(f"[InferenceWorker] error: {exc}")
                continue

            latency = (time.monotonic() - t0) * 1000.0
            self._inference_count += 1
            self._total_latency += latency

            self.detections_ready.emit(detections)

            now = time.monotonic()
            elapsed = now - self._last_stats_time
            if elapsed >= 1.0:
                fps = self._inference_count / elapsed
                avg_lat = self._total_latency / self._inference_count if self._inference_count else 0.0
                stats = InferenceStats(
                    inference_fps=fps,
                    avg_latency_ms=avg_lat,
                    dropped_frames=self._dropped,
                )
                self.stats_updated.emit(stats)
                self._inference_count = 0
                self._total_latency = 0.0
                self._last_stats_time = now
