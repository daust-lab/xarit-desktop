from __future__ import annotations

import numpy as np

from .detection import Detection
from .detector import Detector
from .letterbox import letterbox, unletterbox_boxes
from .nms import nms


class YoloV8Detector(Detector):
    """
    YOLOv8 ONNX detector.

    Output tensor layout: [batch, 4+num_classes, num_anchors]
    where the 4 values are cx, cy, w, h (centre-format, letterbox coords).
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
        raw = self._session.run(None, {self._input_name: blob})[0]  # (1, 4+C, N)
        raw = raw[0]  # (4+C, N)
        raw = raw.T   # (N, 4+C)

        num_classes = raw.shape[1] - 4
        boxes_cxcywh = raw[:, :4]
        class_scores = raw[:, 4:]  # (N, C)

        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        mask = confidences >= conf_threshold
        boxes_cxcywh = boxes_cxcywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        if len(boxes_cxcywh) == 0:
            return []

        boxes_xyxy = cxcywh_to_xyxy(boxes_cxcywh)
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


def cv2_to_blob(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 HWC to float32 NCHW RGB blob in [0,1]."""
    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.expand_dims(rgb.transpose(2, 0, 1), 0)


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """(N,4) cx,cy,w,h → x1,y1,x2,y2"""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out
