from __future__ import annotations

import numpy as np
import pytest

from src.models.yolov8_detector import cxcywh_to_xyxy, cv2_to_blob


class TestCxcywhToXyxy:
    def test_basic(self):
        boxes = np.array([[10.0, 20.0, 4.0, 6.0]])  # cx,cy,w,h
        result = cxcywh_to_xyxy(boxes)
        assert result[0, 0] == pytest.approx(8.0)    # x1 = cx - w/2
        assert result[0, 1] == pytest.approx(17.0)   # y1
        assert result[0, 2] == pytest.approx(12.0)   # x2
        assert result[0, 3] == pytest.approx(23.0)   # y2

    def test_batch(self):
        n = 5
        boxes = np.random.rand(n, 4).astype(np.float32) * 100
        result = cxcywh_to_xyxy(boxes)
        assert result.shape == (n, 4)
        # x2 > x1 always (since w > 0)
        assert np.all(result[:, 2] >= result[:, 0])
        assert np.all(result[:, 3] >= result[:, 1])


class TestCv2ToBlob:
    def test_shape(self):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        blob = cv2_to_blob(img)
        assert blob.shape == (1, 3, 640, 640)

    def test_dtype_and_range(self):
        img = np.full((10, 10, 3), 255, dtype=np.uint8)
        blob = cv2_to_blob(img)
        assert blob.dtype == np.float32
        assert blob.max() == pytest.approx(1.0)
        assert blob.min() == pytest.approx(1.0)

    def test_channel_order_bgr_to_rgb(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[:, :, 0] = 255   # blue channel
        blob = cv2_to_blob(img)
        # After BGR→RGB flip, channel 0 (R) should be 0, channel 2 (B=original R) should be 1
        assert blob[0, 2, 0, 0] == pytest.approx(1.0)  # B → index 2
        assert blob[0, 0, 0, 0] == pytest.approx(0.0)  # R → index 0
