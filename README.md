# Xarit Desktop

High-performance, cross-platform desktop application for real-time object detection on video streams. Lightweight edge-compute client: ML inference runs locally on your machine.

## Features

- **WHEP streaming** — connects to any WebRTC WHEP endpoint
- **Real-time detection** — YOLOv8 and YOLOv5 ONNX models, TFLite (both layouts)
- **Live overlay** — bounding boxes and labels drawn directly on the video frame
- **Zero-lag AI** — bounded drop-oldest queue keeps inference on the freshest frames
- **Configurable** — confidence/IoU thresholds, inference frequency, all persist across sessions

## Requirements

- Python 3.11+
- A working WHEP server (MediaMTX, Janus, LiveKit, etc.)
- A YOLOv8 or YOLOv5 ONNX model (or TFLite)

## Install

```bash
# Create a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# Optional: TFLite backend
pip install -e ".[tflite]"

# Run
python main.py
```

## Getting a WHEP URL

Any WHEP-compatible server works. Quick example with **MediaMTX**:

```bash
# Download from https://github.com/bluenviron/mediamtx/releases
./mediamtx &

# Push a stream (e.g., from FFmpeg)
ffmpeg -re -i your_video.mp4 \
  -c:v libvpx-vp8 -b:v 1M \
  -f rtsp rtsp://localhost:8554/mystream

# WHEP URL to paste into Xarit Desktop:
http://localhost:8889/mystream/whep
```

## Loading a YOLOv8 ONNX Model

Export from Ultralytics:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=640
```

This produces `yolov8n.onnx`. In Xarit Desktop:

1. **File → Load Model…** (`Ctrl+O`)
2. Select `yolov8n.onnx`
3. Architecture is auto-detected as `yolov8`

## Labels Files

Drop a `labels.txt` or `classes.txt` in the same directory as your model — one class name per line. If no file is found, COCO-80 labels are used automatically.

```
person
bicycle
car
...
```

## Architecture Auto-Detection

| Filename contains | Detected as |
|-------------------|-------------|
| `yolov5`, `v5`    | YOLOv5      |
| anything else     | YOLOv8      |
| `*.tflite`        | TFLite (auto-detects v5/v8 from output shape) |

Override via the architecture field if auto-detection is wrong.

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

## Packaging (PyInstaller)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed main.py --name xarit-desktop
```

The binary is in `dist/`.

## Project Structure

```
xarit-desktop/
├── main.py                    # Entry point
├── pyproject.toml
├── src/
│   ├── ui/
│   │   ├── main_window.py     # QMainWindow, toolbar, menus
│   │   ├── video_widget.py    # Frame display (letterboxed)
│   │   ├── overlay_widget.py  # Transparent detection overlay
│   │   └── settings_panel.py  # QDockWidget with inference params
│   ├── streaming/
│   │   ├── whep_client.py     # aiortc WHEP connection
│   │   └── dispatcher.py      # Frame sampling → inference queue
│   ├── inference/
│   │   └── worker.py          # QThread inference worker
│   ├── models/
│   │   ├── detector.py        # Abstract Detector base class
│   │   ├── detection.py       # Detection dataclass
│   │   ├── yolov8_detector.py # YOLOv8 ONNX decoder
│   │   ├── yolov5_detector.py # YOLOv5 ONNX decoder
│   │   ├── tflite_detector.py # TFLite backend (v5 + v8)
│   │   ├── letterbox.py       # Letterbox + unletterbox utilities
│   │   ├── nms.py             # Non-Maximum Suppression
│   │   └── loader.py          # Factory + label loading
│   └── config/
│       └── settings.py        # QSettings wrapper
└── tests/
    ├── test_nms.py
    ├── test_letterbox.py
    └── test_decoders.py
```
