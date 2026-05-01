from __future__ import annotations

import numpy as np
import pytest

from src.models.detection import Detection
from src.models.nms import iou, nms


def make_det(x1, y1, x2, y2, conf=0.9, class_id=0) -> Detection:
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, class_id=class_id)


class TestIoU:
    def test_identical_boxes(self):
        box = np.array([0, 0, 10, 10], dtype=float)
        assert iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        a = np.array([0, 0, 5, 5], dtype=float)
        b = np.array([10, 10, 15, 15], dtype=float)
        assert iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = np.array([0, 0, 4, 4], dtype=float)   # area 16
        b = np.array([2, 2, 6, 6], dtype=float)   # area 16, inter=4
        result = iou(a, b)
        assert result == pytest.approx(4 / (16 + 16 - 4))


class TestNMS:
    def test_empty(self):
        assert nms([], 0.5) == []

    def test_single(self):
        d = make_det(0, 0, 10, 10)
        assert nms([d], 0.5) == [d]

    def test_keeps_best_confidence(self):
        high = make_det(0, 0, 10, 10, conf=0.9)
        low = make_det(1, 1, 11, 11, conf=0.5)
        result = nms([low, high], 0.5)
        assert len(result) == 1
        assert result[0].confidence == pytest.approx(0.9)

    def test_different_classes_kept(self):
        d1 = make_det(0, 0, 10, 10, conf=0.9, class_id=0)
        d2 = make_det(0, 0, 10, 10, conf=0.8, class_id=1)
        result = nms([d1, d2], 0.5)
        assert len(result) == 2

    def test_low_overlap_both_kept(self):
        d1 = make_det(0, 0, 10, 10)
        d2 = make_det(50, 50, 60, 60)
        result = nms([d1, d2], 0.5)
        assert len(result) == 2
