from __future__ import annotations

import time
from typing import Callable

import numpy as np
from PyQt6.QtCore import QObject


class FrameDispatcher(QObject):
    """
    Sits between the WHEP frame stream and the inference worker.

    Passes every N-th frame to the inference worker, tracking display FPS.
    """

    def __init__(
        self,
        submit_cb: Callable[[np.ndarray], None],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._submit = submit_cb
        self._every_n = 2
        self._frame_count = 0
        self._display_frame_count = 0
        self._last_fps_time = time.monotonic()
        self._display_fps = 0.0

    def set_every_n(self, n: int) -> None:
        self._every_n = max(1, n)

    @property
    def display_fps(self) -> float:
        return self._display_fps

    def on_frame(self, frame: np.ndarray) -> None:
        self._frame_count += 1
        self._display_frame_count += 1

        now = time.monotonic()
        elapsed = now - self._last_fps_time
        if elapsed >= 1.0:
            self._display_fps = self._display_frame_count / elapsed
            self._display_frame_count = 0
            self._last_fps_time = now

        if self._frame_count % self._every_n == 0:
            self._submit(frame.copy())
