from __future__ import annotations

import numpy as np

from .detection import Detection


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes [x1,y1,x2,y2]."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Non-Maximum Suppression — removes overlapping boxes per class."""
    if not detections:
        return []

    by_class: dict[int, list[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.class_id, []).append(det)

    kept: list[Detection] = []
    for class_dets in by_class.values():
        class_dets.sort(key=lambda d: d.confidence, reverse=True)
        remaining = list(class_dets)
        while remaining:
            best = remaining.pop(0)
            kept.append(best)
            best_box = np.array([best.x1, best.y1, best.x2, best.y2])
            remaining = [
                d for d in remaining
                if iou(best_box, np.array([d.x1, d.y1, d.x2, d.y2])) < iou_threshold
            ]
    return kept
