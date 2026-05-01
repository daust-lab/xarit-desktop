from __future__ import annotations

import numpy as np

from .detection import Detection
from .detector import Detector


class ClassificationDetector(Detector):
    """
    Image classifier — output shape [1, N_classes].

    Applies softmax to raw logits, returns top-k predictions
    as Detection objects with zero-size boxes (x1=y1=x2=y2=0)
    so the overlay renders them as label banners rather than boxes.
    """

    def __init__(self, model_path: str, labels: list[str], top_k: int = 3) -> None:
        self._top_k = top_k
        self._input_h = 224
        self._input_w = 224
        super().__init__(model_path, labels)

    def _load(self, path: str) -> None:
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            import tensorflow.lite as tflite  # type: ignore[no-redef]

        self._interpreter = tflite.Interpreter(model_path=path)
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

        inp_shape = self._input_details[0]["shape"]  # [1, H, W, 3]
        self._input_h = int(inp_shape[1])
        self._input_w = int(inp_shape[2])

    def infer(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        import cv2

        rgb = frame_bgr[:, :, ::-1]
        resized = cv2.resize(rgb, (self._input_w, self._input_h),
                             interpolation=cv2.INTER_LINEAR)
        blob = np.expand_dims(resized.astype(np.float32) / 255.0, 0)

        inp = self._input_details[0]
        if inp["dtype"] == np.uint8:
            s, z = inp["quantization"]
            blob = (blob / s + z).astype(np.uint8)

        self._interpreter.set_tensor(inp["index"], blob)
        self._interpreter.invoke()

        raw = self._interpreter.get_tensor(self._output_details[0]["index"])[0]

        out = self._output_details[0]
        if out["dtype"] == np.uint8:
            s, z = out["quantization"]
            raw = (raw.astype(np.float32) - z) * s

        # Softmax
        exp = np.exp(raw - raw.max())
        scores = exp / exp.sum()

        top_idx = np.argsort(scores)[::-1][: self._top_k]
        detections: list[Detection] = []
        for idx in top_idx:
            conf = float(scores[idx])
            if conf < conf_threshold:
                break
            detections.append(
                Detection(
                    x1=0.0, y1=0.0, x2=0.0, y2=0.0,
                    confidence=conf,
                    class_id=int(idx),
                    label=self._label(int(idx)),
                )
            )
        return detections
