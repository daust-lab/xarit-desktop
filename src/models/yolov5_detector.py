from __future__ import annotations

import numpy as np

from .detection import Detection
from .detector import Detector
from .letterbox import letterbox, unletterbox_boxes
from .nms import nms
from .yolov8_detector import cv2_to_blob, cxcywh_to_xyxy


class YoloV5Detector(Detector):
    """
    YOLOv5 ONNX detector.

    Output tensor layout: [batch, num_anchors, 5+num_classes]
    where the 5 values are cx, cy, w, h, obj_conf.
    Final confidence = obj_conf * class_conf.
    """

    INPUT_SIZE = (640, 640)

    def _load(self, path: str) -> None:
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        try:
            providers.insert(0, "CUDAExecutionProvider")
        except Exception:
            pass
        self._session = ort.InferenceSession(path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    def infer(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        src_h, src_w = frame_bgr.shape[:2]
        padded, scale, pad = letterbox(frame_bgr, self.INPUT_SIZE)

        blob = cv2_to_blob(padded)
        raw = self._session.run(None, {self._input_name: blob})[0]  # (1, N, 5+C)
        raw = raw[0]  # (N, 5+C)

        obj_conf = raw[:, 4]
        class_scores = raw[:, 5:]  # (N, C)
        class_ids = class_scores.argmax(axis=1)
        class_conf = class_scores[np.arange(len(class_ids)), class_ids]
        confidences = obj_conf * class_conf

        mask = confidences >= conf_threshold
        raw_filtered = raw[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        if len(raw_filtered) == 0:
            return []

        boxes_xyxy = cxcywh_to_xyxy(raw_filtered[:, :4])
        boxes_orig = unletterbox_boxes(boxes_xyxy, scale, pad, clip_shape=(src_h, src_w))

        detections = [
            Detection(
                x1=float(b[0]), y1=float(b[1]),
                x2=float(b[2]), y2=float(b[3]),
                confidence=float(c),
                class_id=int(cid),
                label=self._label(int(cid)),
            )
            for b, c, cid in zip(boxes_orig, confidences, class_ids)
        ]
        return nms(detections, iou_threshold)
