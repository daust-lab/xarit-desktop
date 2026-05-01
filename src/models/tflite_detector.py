from __future__ import annotations

import numpy as np

from .detection import Detection
from .detector import Detector
from .letterbox import letterbox, unletterbox_boxes
from .nms import nms


class TFLiteDetector(Detector):
    """
    TFLite detector supporting both YOLOv5 and YOLOv8 output formats.

    Detects format automatically:
    - Output shape (1, N, 5+C): YOLOv5 layout with objectness score.
    - Output shape (1, 4+C, N): YOLOv8 layout without objectness score.
    """

    INPUT_SIZE = (640, 640)

    def _load(self, path: str) -> None:
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            import tensorflow.lite as tflite  # type: ignore[no-redef]

        self._interpreter = tflite.Interpreter(model_path=path)
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

        out_shape = self._output_details[0]["shape"]
        # Determine layout: (1, N, 5+C) vs (1, 4+C, N)
        self._is_v5 = len(out_shape) == 3 and out_shape[2] >= 6

    def infer(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        src_h, src_w = frame_bgr.shape[:2]
        padded, scale, pad = letterbox(frame_bgr, self.INPUT_SIZE)

        rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.expand_dims(rgb, 0)

        inp = self._input_details[0]
        if inp["dtype"] == np.uint8:
            scale_q, zero_q = inp["quantization"]
            blob = (blob / scale_q + zero_q).astype(np.uint8)

        self._interpreter.set_tensor(inp["index"], blob)
        self._interpreter.invoke()

        raw = self._interpreter.get_tensor(self._output_details[0]["index"])
        out_det = self._output_details[0]
        if out_det["dtype"] == np.uint8:
            s, z = out_det["quantization"]
            raw = (raw.astype(np.float32) - z) * s

        if self._is_v5:
            return self._decode_v5(raw[0], scale, pad, src_h, src_w, conf_threshold, iou_threshold)
        else:
            return self._decode_v8(raw[0], scale, pad, src_h, src_w, conf_threshold, iou_threshold)

    def _decode_v5(
        self,
        raw: np.ndarray,
        scale: float,
        pad: tuple[int, int],
        src_h: int,
        src_w: int,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        # raw: (N, 5+C)
        obj_conf = raw[:, 4]
        class_scores = raw[:, 5:]
        class_ids = class_scores.argmax(axis=1)
        class_conf = class_scores[np.arange(len(class_ids)), class_ids]
        confidences = obj_conf * class_conf

        mask = confidences >= conf_threshold
        raw = raw[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        if len(raw) == 0:
            return []

        from .yolov8_detector import cxcywh_to_xyxy
        boxes_xyxy = cxcywh_to_xyxy(raw[:, :4])
        boxes_orig = unletterbox_boxes(boxes_xyxy, scale, pad, (src_h, src_w))
        dets = [
            Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                      float(c), int(cid), self._label(int(cid)))
            for b, c, cid in zip(boxes_orig, confidences, class_ids)
        ]
        return nms(dets, iou_threshold)

    def _decode_v8(
        self,
        raw: np.ndarray,
        scale: float,
        pad: tuple[int, int],
        src_h: int,
        src_w: int,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        # raw: (4+C, N) → transpose to (N, 4+C)
        raw = raw.T
        class_scores = raw[:, 4:]
        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        mask = confidences >= conf_threshold
        raw = raw[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        if len(raw) == 0:
            return []

        from .yolov8_detector import cxcywh_to_xyxy
        boxes_xyxy = cxcywh_to_xyxy(raw[:, :4])
        boxes_orig = unletterbox_boxes(boxes_xyxy, scale, pad, (src_h, src_w))
        dets = [
            Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                      float(c), int(cid), self._label(int(cid)))
            for b, c, cid in zip(boxes_orig, confidences, class_ids)
        ]
        return nms(dets, iou_threshold)
