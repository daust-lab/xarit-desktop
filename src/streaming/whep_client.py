from __future__ import annotations

import asyncio
import logging

import aiohttp
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamTrack
from PyQt6.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)

_RETRY_DELAYS = [2.0, 4.0, 8.0, 16.0]  # seconds between reconnect attempts


class WhepClient(QObject):
    """
    WHEP (WebRTC-HTTP Egress Protocol) client with auto-reconnect.

    Connects to a WHEP endpoint, negotiates WebRTC, and emits
    frame_ready(np.ndarray) for each decoded video frame.
    On transient failure (non-4xx), retries with exponential backoff.
    """

    frame_ready = pyqtSignal(object)        # np.ndarray (BGR)
    state_changed = pyqtSignal(str)         # human-readable status string
    error_occurred = pyqtSignal(str)        # fatal error message (no retry)
    stream_info = pyqtSignal(int, int, str) # width, height, codec

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pc: RTCPeerConnection | None = None
        self._running = False

    async def connect(self, url: str) -> None:
        """Connect (with auto-reconnect) until disconnect() is called."""
        self._running = True
        attempt = 0

        while self._running:
            try:
                await self._connect_once(url)
            except _FatalError as exc:
                # 4xx errors and explicit disconnects — don't retry
                logger.error("WHEP fatal error: %s", exc)
                self.error_occurred.emit(str(exc))
                self.state_changed.emit("Error")
                break
            except Exception as exc:
                if not self._running:
                    break
                delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
                attempt += 1
                logger.warning("WHEP connection lost (%s), retrying in %.0fs…", exc, delay)
                self.state_changed.emit(f"Retrying in {delay:.0f}s… ({exc})")
                await asyncio.sleep(delay)
            else:
                # Clean disconnect
                break

        await self._cleanup()

    async def _connect_once(self, url: str) -> None:
        self.state_changed.emit("Connecting…")
        self._pc = RTCPeerConnection()
        self._pc.addTransceiver("video", direction="recvonly")
        self._pc.on("connectionstatechange", self._on_connection_state)
        self._pc.on("track", self._on_track)

        offer = await self._pc.createOffer()
        await self._pc.setLocalDescription(offer)

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(
                    url,
                    data=self._pc.localDescription.sdp,
                    headers={"Content-Type": "application/sdp"},
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    body = await resp.text()
                    if resp.status == 404:
                        raise _FatalError(
                            f"404 Not Found — check the URL path.\n"
                            f"MediaMTX example: http://host:8889/<stream>/whep\n"
                            f"Server replied: {body.strip()[:120]}"
                        )
                    if resp.status >= 400:
                        raise _FatalError(f"HTTP {resp.status}: {body.strip()[:200]}")
                    answer_sdp = body
            except aiohttp.ClientConnectorError as exc:
                raise RuntimeError(f"Cannot reach server: {exc}") from exc
            except aiohttp.ServerTimeoutError:
                raise RuntimeError("Connection timed out") from None

        answer = RTCSessionDescription(sdp=answer_sdp, type="answer")
        await self._pc.setRemoteDescription(answer)
        self.state_changed.emit("Connected")

        # Keep alive until stopped or track ends
        while self._running:
            state = self._pc.connectionState if self._pc else "closed"
            if state in ("failed", "closed"):
                raise RuntimeError(f"WebRTC connection {state}")
            await asyncio.sleep(0.5)

    async def disconnect(self) -> None:
        self._running = False

    async def _cleanup(self) -> None:
        if self._pc is not None:
            await self._pc.close()
            self._pc = None
        self.state_changed.emit("Disconnected")

    def _on_connection_state(self) -> None:
        if self._pc:
            state = self._pc.connectionState
            self.state_changed.emit(f"WebRTC: {state}")

    def _on_track(self, track: MediaStreamTrack) -> None:
        if track.kind != "video":
            return
        self.state_changed.emit("Receiving video…")
        asyncio.ensure_future(self._receive_frames(track))

    async def _receive_frames(self, track: MediaStreamTrack) -> None:
        first = True
        while self._running:
            try:
                frame = await asyncio.wait_for(track.recv(), timeout=5.0)
            except asyncio.TimeoutError:
                continue
            except Exception:
                break

            img = frame.to_ndarray(format="bgr24")

            if first:
                h, w = img.shape[:2]
                codec = getattr(track, "_codec", "unknown")
                self.stream_info.emit(w, h, str(codec))
                first = False

            self.frame_ready.emit(img)


class _FatalError(Exception):
    """Raised for errors that should not trigger a reconnect (e.g. 4xx)."""
