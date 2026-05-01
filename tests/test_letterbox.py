from __future__ import annotations

import numpy as np
import pytest

from src.models.letterbox import letterbox, unletterbox_boxes


def make_frame(w: int, h: int) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestLetterbox:
    def test_output_shape(self):
        frame = make_frame(1280, 720)
        out, scale, pad = letterbox(frame, (640, 640))
        assert out.shape == (640, 640, 3)

    def test_square_input_unchanged_content(self):
        frame = make_frame(640, 640)
        out, scale, pad = letterbox(frame, (640, 640))
        assert scale == pytest.approx(1.0)
        assert pad == (0, 0)
        assert out.shape == (640, 640, 3)

    def test_wide_frame_letterboxed(self):
        frame = make_frame(1280, 360)   # 2:1 aspect ratio → scales to 640×180
        out, scale, pad = letterbox(frame, (640, 640))
        assert out.shape == (640, 640, 3)
        assert scale == pytest.approx(0.5)
        assert pad[0] == 0          # no left pad (full width used)
        assert pad[1] == 230        # top pad: (640-180)//2

    def test_tall_frame_letterboxed(self):
        frame = make_frame(320, 640)   # 1:2
        out, scale, pad = letterbox(frame, (640, 640))
        assert out.shape == (640, 640, 3)
        assert scale == pytest.approx(1.0)
        assert pad[0] == 160        # left pad
        assert pad[1] == 0


class TestUnletterbox:
    def test_roundtrip(self):
        frame = make_frame(1280, 720)
        _, scale, pad = letterbox(frame, (640, 640))
        # 1280×720 at scale=0.5 → 640×360, pad_top=140
        pad_x, pad_y = pad

        # Box covering exactly the content area in padded coords
        boxes = np.array([[float(pad_x), float(pad_y), 640.0 - pad_x, 640.0 - pad_y]])
        orig = unletterbox_boxes(boxes, scale, pad, clip_shape=(720, 1280))

        assert orig[0, 0] == pytest.approx(0.0, abs=1.0)
        assert orig[0, 1] == pytest.approx(0.0, abs=1.0)
        assert orig[0, 2] == pytest.approx(1280.0, abs=1.0)
        assert orig[0, 3] == pytest.approx(720.0, abs=1.0)

    def test_clipping(self):
        frame = make_frame(100, 100)
        _, scale, pad = letterbox(frame, (640, 640))
        boxes = np.array([[-10.0, -10.0, 700.0, 700.0]])
        orig = unletterbox_boxes(boxes, scale, pad, clip_shape=(100, 100))
        assert orig[0, 0] >= 0
        assert orig[0, 1] >= 0
        assert orig[0, 2] <= 100
        assert orig[0, 3] <= 100
