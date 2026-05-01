from __future__ import annotations

import json
import os


COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def load_labels(labels_path: str) -> list[str]:
    """Load class labels from a .txt or .json file."""
    if not labels_path or not os.path.isfile(labels_path):
        return COCO_LABELS

    if labels_path.endswith(".json"):
        with open(labels_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Support both list and dict (index → {original, xarit} | str)
        if isinstance(data, list):
            return [str(x) for x in data]
        # Dict format from xarit_labels.json: {"0": {"original": ..., "xarit": ...}}
        out: list[str] = []
        for i in range(len(data)):
            entry = data.get(str(i), {})
            if isinstance(entry, dict):
                original = entry.get("original", "")
                xarit = entry.get("xarit", "")
                label = f"{original} [{xarit}]" if xarit else original
            else:
                label = str(entry)
            out.append(label or str(i))
        return out

    with open(labels_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def detect_architecture(model_path: str) -> str:
    """Best-effort architecture detection from filename."""
    name = os.path.basename(model_path).lower()
    if "yolov5" in name or "v5" in name:
        return "yolov5"
    return "yolov8"


def _is_classification_tflite(model_path: str) -> bool:
    """Return True if the TFLite model has a classifier-style output [1, N_classes]."""
    try:
        try:
            import tflite_runtime.interpreter as tflite
        except ImportError:
            import tensorflow.lite as tflite  # type: ignore[no-redef]
        interp = tflite.Interpreter(model_path=model_path)
        interp.allocate_tensors()
        out_shape = interp.get_output_details()[0]["shape"]
        # Shape [1, N] with N in a plausible class-count range (2–10000)
        # and NOT a detection shape like [1, 4+C, anchors] or [1, anchors, 5+C]
        return len(out_shape) == 2 and 2 <= out_shape[1] <= 10000
    except Exception:
        return False


def _find_labels_file(model_path: str) -> str:
    """Search the model directory for labels.txt, classes.txt, or *_labels.json."""
    directory = os.path.dirname(model_path)
    candidates = ["labels.txt", "classes.txt", "xarit_labels.json"]
    for name in candidates:
        p = os.path.join(directory, name)
        if os.path.isfile(p):
            return p
    # Fallback: any *_labels.json in the directory
    for fname in os.listdir(directory):
        if fname.endswith("_labels.json"):
            return os.path.join(directory, fname)
    return ""


def create_detector(
    model_path: str,
    architecture: str,
    labels: list[str],
):
    """Factory: returns the right Detector subclass for the given model."""
    if model_path.endswith(".tflite"):
        if _is_classification_tflite(model_path):
            from .classification_detector import ClassificationDetector
            return ClassificationDetector(model_path, labels)
        from .tflite_detector import TFLiteDetector
        return TFLiteDetector(model_path, labels)

    if architecture == "yolov5":
        from .yolov5_detector import YoloV5Detector
        return YoloV5Detector(model_path, labels)

    from .yolov8_detector import YoloV8Detector
    return YoloV8Detector(model_path, labels)
