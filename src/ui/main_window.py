from __future__ import annotations

import asyncio
import os

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QPushButton,
    QStackedWidget, QStatusBar, QVBoxLayout, QWidget,
    QComboBox, QMessageBox,
)

from src.config.settings import AppSettings
from src.inference.worker import InferenceWorker
from src.models.detection import InferenceStats
from src.models.loader import create_detector, detect_architecture, load_labels, _find_labels_file
from src.streaming.dispatcher import FrameDispatcher
from src.streaming.whep_client import WhepClient
from src.ui.overlay_widget import OverlayWidget
from src.ui.settings_panel import SettingsPanel
from src.ui.video_widget import VideoWidget


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self._settings = AppSettings()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._whep: WhepClient | None = None
        self._connect_task: asyncio.Task | None = None
        self._dispatcher: FrameDispatcher | None = None
        self._worker = InferenceWorker(self)
        self._worker.detections_ready.connect(self._on_detections)
        self._worker.stats_updated.connect(self._on_stats)
        self._worker.start()

        self._display_fps = 0.0
        self._inf_stats = InferenceStats()

        self._build_ui()
        self._restore_geometry()

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        self.setWindowTitle("Xarit Desktop — Object Detection")
        self.resize(1280, 720)

        # Central widget: video + overlay stacked
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        # Toolbar row
        toolbar_row = QWidget()
        toolbar_row.setFixedHeight(44)
        toolbar_row.setStyleSheet("background: #1e1e2e; border-bottom: 1px solid #333;")
        tr_layout = QHBoxLayout(toolbar_row)
        tr_layout.setContentsMargins(8, 4, 8, 4)

        tr_layout.addWidget(QLabel("WHEP URL:"))
        self._url_edit = QLineEdit()
        self._url_edit.setPlaceholderText("http://your-server/whep/stream")
        self._url_edit.setText(str(self._settings.get("stream/url")))
        self._url_edit.setMinimumWidth(300)
        tr_layout.addWidget(self._url_edit)

        self._connect_btn = QPushButton("Connect")
        self._connect_btn.clicked.connect(self._on_connect_clicked)
        tr_layout.addWidget(self._connect_btn)

        tr_layout.addStretch()
        central_layout.addWidget(toolbar_row)

        # Video stack
        stack_container = QWidget()
        stack_container.setStyleSheet("background: #111;")
        stack_layout = QVBoxLayout(stack_container)
        stack_layout.setContentsMargins(0, 0, 0, 0)

        self._video = VideoWidget()
        self._overlay = OverlayWidget(self._video)

        # Use a stacked approach: overlay tracks video geometry
        self._video_container = QWidget()
        self._video_container.setLayout(QVBoxLayout())
        self._video_container.layout().setContentsMargins(0, 0, 0, 0)
        self._video_container.layout().addWidget(self._video)
        stack_layout.addWidget(self._video_container)
        central_layout.addWidget(stack_container)

        self.setCentralWidget(central)

        # Settings dock
        self._settings_panel = SettingsPanel(self)
        self._settings_panel.load_values(
            conf=float(self._settings.get("inference/conf_threshold")),
            iou=float(self._settings.get("inference/iou_threshold")),
            every_n=int(self._settings.get("inference/every_n_frames")),
        )
        self._settings_panel.conf_threshold_changed.connect(self._worker.set_conf_threshold)
        self._settings_panel.iou_threshold_changed.connect(self._worker.set_iou_threshold)
        self._settings_panel.every_n_frames_changed.connect(self._on_every_n_changed)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._settings_panel)

        # Menu
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")

        load_action = QAction("&Load Model…", self)
        load_action.setShortcut(QKeySequence("Ctrl+O"))
        load_action.triggered.connect(self._on_load_model)
        file_menu.addAction(load_action)

        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.triggered.connect(QApplication.instance().quit)
        file_menu.addAction(quit_action)

        view_menu = menu.addMenu("&View")
        toggle_settings = self._settings_panel.toggleViewAction()
        toggle_settings.setText("&Settings Panel")
        view_menu.addAction(toggle_settings)

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_label = QLabel("Ready")
        self._metrics_label = QLabel()
        self._status_bar.addWidget(self._status_label, 1)
        self._status_bar.addPermanentWidget(self._metrics_label)

        # Metrics timer
        self._metrics_timer = QTimer(self)
        self._metrics_timer.timeout.connect(self._refresh_metrics)
        self._metrics_timer.start(500)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._overlay.setGeometry(self._video.geometry())

    # ------------------------------------------------------------------ slots

    @pyqtSlot()
    def _on_connect_clicked(self) -> None:
        if self._whep is not None:
            self._disconnect()
            return
        url = self._url_edit.text().strip()
        if not url:
            QMessageBox.warning(self, "No URL", "Please enter a WHEP stream URL.")
            return
        self._settings.set("stream/url", url)
        self._connect(url)

    def _connect(self, url: str) -> None:
        assert self._loop is not None
        self._whep = WhepClient()
        self._dispatcher = FrameDispatcher(self._worker.submit_frame)
        self._dispatcher.set_every_n(int(self._settings.get("inference/every_n_frames")))

        self._whep.frame_ready.connect(self._on_frame)
        self._whep.state_changed.connect(self._on_stream_state)
        self._whep.error_occurred.connect(self._on_stream_error)
        self._whep.stream_info.connect(self._on_stream_info)

        self._connect_task = asyncio.ensure_future(self._whep.connect(url))
        self._connect_task.add_done_callback(self._on_connect_task_done)
        self._connect_btn.setText("Disconnect")

    def _disconnect(self) -> None:
        if self._whep:
            asyncio.ensure_future(self._whep.disconnect())
            self._whep = None
        self._connect_btn.setText("Connect")

    def _on_connect_task_done(self, task: asyncio.Task) -> None:
        """Reset state when the connect coroutine finishes for any reason."""
        self._whep = None
        self._connect_btn.setText("Connect")
        if not task.cancelled() and task.exception():
            # Unexpected exception that escaped the retry loop
            self._status_label.setText(f"Error: {task.exception()}")

    @pyqtSlot(object)
    def _on_frame(self, frame: np.ndarray) -> None:
        self._video.update_frame(frame)
        self._overlay.setGeometry(self._video.geometry())
        if self._dispatcher:
            self._dispatcher.on_frame(frame)

    @pyqtSlot(str)
    def _on_stream_state(self, state: str) -> None:
        self._status_label.setText(state)

    @pyqtSlot(str)
    def _on_stream_error(self, msg: str) -> None:
        self._status_label.setText(f"Error: {msg}")

    @pyqtSlot(int, int, str)
    def _on_stream_info(self, w: int, h: int, codec: str) -> None:
        self._status_label.setText(f"Connected — {w}×{h} {codec}")

    @pyqtSlot(list)
    def _on_detections(self, detections: list) -> None:
        self._overlay.update_detections(detections)

    @pyqtSlot(object)
    def _on_stats(self, stats: InferenceStats) -> None:
        self._inf_stats = stats

    @pyqtSlot(int)
    def _on_every_n_changed(self, n: int) -> None:
        self._settings.set("inference/every_n_frames", n)
        if self._dispatcher:
            self._dispatcher.set_every_n(n)

    @pyqtSlot()
    def _on_load_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Model",
            str(self._settings.get("model/path") or os.path.expanduser("~")),
            "Model files (*.onnx *.tflite);;All files (*)",
        )
        if not path:
            return

        arch = detect_architecture(path)
        labels = load_labels(_find_labels_file(path))

        try:
            detector = create_detector(path, arch, labels)
        except Exception as exc:
            QMessageBox.critical(self, "Model Load Error", str(exc))
            return

        self._worker.set_detector(detector)
        self._settings.set("model/path", path)
        self._settings.set("model/architecture", arch)
        self._status_label.setText(f"Model loaded: {os.path.basename(path)} [{arch}]")

    def _refresh_metrics(self) -> None:
        disp_fps = self._dispatcher.display_fps if self._dispatcher else 0.0
        s = self._inf_stats
        self._metrics_label.setText(
            f"Display: {disp_fps:.1f} fps | "
            f"Infer: {s.inference_fps:.1f} fps | "
            f"Latency: {s.avg_latency_ms:.1f} ms | "
            f"Dropped: {s.dropped_frames}"
        )

    # ------------------------------------------------------------------ lifecycle

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _restore_geometry(self) -> None:
        geom = self._settings.get("window/geometry")
        state = self._settings.get("window/state")
        if geom:
            self.restoreGeometry(geom)
        if state:
            self.restoreState(state)

    def closeEvent(self, event) -> None:
        self._settings.set("window/geometry", self.saveGeometry())
        self._settings.set("window/state", self.saveState())
        self._settings.set(
            "inference/conf_threshold",
            float(self._settings.get("inference/conf_threshold")),
        )
        self._settings.sync()
        self._worker.stop()
        self._worker.wait(3000)
        if self._whep:
            asyncio.ensure_future(self._whep.disconnect())
        super().closeEvent(event)
