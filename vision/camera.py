"""Live camera acquisition system for ESP32-CAM OV3660 (MJPEG/HTTP)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np
import requests


def is_valid_frame(frame: Any) -> bool:
    """Validate that a decoded frame is a non-empty 2D/3D image array."""
    if frame is None or not isinstance(frame, np.ndarray):
        return False
    if frame.size == 0 or frame.ndim not in (2, 3):
        return False
    h, w = frame.shape[:2]
    if h < 16 or w < 16:
        return False
    if frame.dtype != np.uint8:
        return False
    return True


@dataclass
class FramePacket:
    frame: np.ndarray
    frame_id: int
    timestamp: float
    width: int
    height: int
    latency_ms: Optional[float] = None
    source_url: str = ""
    simulation: bool = False


class FrameBuffer:
    """Bounded thread-safe latest-frame buffer to avoid unbounded memory growth."""

    def __init__(self, maxlen: int = 2) -> None:
        self._buffer: Deque[FramePacket] = deque(maxlen=max(1, maxlen))
        self._lock = threading.Lock()
        self._total_pushed: int = 0
        self._total_dropped: int = 0

    def push(self, packet: FramePacket) -> None:
        with self._lock:
            if len(self._buffer) == self._buffer.maxlen:
                self._total_dropped += 1
            self._buffer.append(packet)
            self._total_pushed += 1

    def get_latest(self) -> Optional[FramePacket]:
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer[-1]

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "buffered": len(self._buffer),
                "total_pushed": self._total_pushed,
                "total_dropped": self._total_dropped,
            }


class CameraHealthMonitor:
    """Tracks actual measured FPS, frame resolution, invalid frames, and latency."""

    def __init__(self, fps_window: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=max(5, fps_window))
        self._latencies: Deque[float] = deque(maxlen=max(5, fps_window))
        self._lock = threading.Lock()
        self.frames_received: int = 0
        self.invalid_frames: int = 0
        self.resolution: Tuple[int, int] = (0, 0)
        self.last_frame_ts: Optional[float] = None
        self.last_error: str = ""

    def record_frame(self, width: int, height: int, timestamp: float, latency_ms: Optional[float] = None) -> None:
        with self._lock:
            self._timestamps.append(timestamp)
            if latency_ms is not None:
                self._latencies.append(latency_ms)
            self.frames_received += 1
            self.resolution = (int(width), int(height))
            self.last_frame_ts = timestamp
            self.last_error = ""

    def record_invalid_frame(self, reason: str = "Invalid frame received.") -> None:
        with self._lock:
            self.invalid_frames += 1
            self.last_error = reason

    def record_error(self, error: str) -> None:
        with self._lock:
            self.last_error = error

    def measured_fps(self) -> float:
        with self._lock:
            if len(self._timestamps) < 2:
                return 0.0
            span = self._timestamps[-1] - self._timestamps[0]
            if span <= 0:
                return 0.0
            return round((len(self._timestamps) - 1) / span, 2)

    def avg_latency_ms(self) -> Optional[float]:
        with self._lock:
            if not self._latencies:
                return None
            return round(sum(self._latencies) / len(self._latencies), 2)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            fps = 0.0
            if len(self._timestamps) >= 2:
                span = self._timestamps[-1] - self._timestamps[0]
                if span > 0:
                    fps = round((len(self._timestamps) - 1) / span, 2)
            avg_lat = round(sum(self._latencies) / len(self._latencies), 2) if self._latencies else None
            return {
                "fps": fps,
                "resolution": {"width": self.resolution[0], "height": self.resolution[1]},
                "latency_ms": avg_lat,
                "frames_received": self.frames_received,
                "invalid_frames": self.invalid_frames,
                "last_frame_ts": self.last_frame_ts,
                "last_error": self.last_error,
            }


class CameraReconnectManager:
    """Controls backoff retries after temporary camera stream disconnections."""

    def __init__(self, base_interval_sec: float = 2.0, max_attempts: int = 0) -> None:
        self.base_interval_sec = max(0.2, float(base_interval_sec))
        self.max_attempts = int(max_attempts)  # 0 = unlimited
        self.attempts: int = 0
        self.next_retry_ts: float = 0.0

    def reset(self) -> None:
        self.attempts = 0
        self.next_retry_ts = 0.0

    def can_retry(self, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else float(now)
        if self.max_attempts > 0 and self.attempts >= self.max_attempts:
            return False
        return ts >= self.next_retry_ts

    def register_failure(self, now: Optional[float] = None) -> float:
        ts = time.time() if now is None else float(now)
        self.attempts += 1
        delay = min(self.base_interval_sec * (1.5 ** min(self.attempts - 1, 5)), 15.0)
        self.next_retry_ts = ts + delay
        return delay

    def snapshot(self) -> Dict[str, Any]:
        return {
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "base_interval_sec": self.base_interval_sec,
            "exhausted": self.max_attempts > 0 and self.attempts >= self.max_attempts,
        }


class CameraManager:
    """Manages ESP32-CAM MJPEG/HTTP acquisition in a controlled background thread."""

    def __init__(
        self,
        stream_url: str = "http://NOT_CONFIGURED/stream",
        snapshot_url: str = "http://NOT_CONFIGURED/capture",
        target_fps: float = 10.0,
        timeout_sec: float = 3.0,
        reconnect_interval_sec: float = 2.0,
        max_reconnect_attempts: int = 0,
        snapshot_dir: str | Path = "data/snapshots",
    ) -> None:
        self.stream_url = stream_url
        self.snapshot_url = snapshot_url
        self.target_fps = max(0.5, float(target_fps))
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.buffer = FrameBuffer(maxlen=2)
        self.health = CameraHealthMonitor()
        self.reconnect = CameraReconnectManager(
            base_interval_sec=reconnect_interval_sec,
            max_attempts=max_reconnect_attempts,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._connected: bool = False
        self._running: bool = False
        self._frame_id: int = 0
        self._status_message: str = "CAMERA NOT CONFIGURED" if not self.is_configured() else "DISCONNECTED"

    def is_configured(self) -> bool:
        url = (self.stream_url or "").strip()
        return bool(url) and "NOT_CONFIGURED" not in url.upper()

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def configure(
        self,
        stream_url: Optional[str] = None,
        snapshot_url: Optional[str] = None,
        target_fps: Optional[float] = None,
    ) -> None:
        with self._lock:
            if stream_url is not None:
                self.stream_url = stream_url.strip()
            if snapshot_url is not None:
                self.snapshot_url = snapshot_url.strip()
            if target_fps is not None:
                self.target_fps = max(0.5, min(60.0, float(target_fps)))
            if not self.is_configured():
                self._status_message = "CAMERA NOT CONFIGURED"

    def connect(self, stream_url: Optional[str] = None) -> Tuple[bool, str]:
        if stream_url is not None:
            self.configure(stream_url=stream_url)

        if not self.is_configured():
            msg = "Actual ESP32-CAM IP is not configured. Set a valid camera URL before connecting."
            with self._lock:
                self._connected = False
                self._status_message = "CAMERA NOT CONFIGURED"
            self.health.record_error(msg)
            return False, msg

        self.disconnect()
        self.reconnect.reset()
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="spectra-camera-thread",
            daemon=True,
        )
        self._thread.start()
        with self._lock:
            self._status_message = "CONNECTING"
        return True, f"Camera acquisition started for {self.stream_url}."

    def disconnect(self) -> None:
        self._stop_event.set()
        self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._connected = False
            self._status_message = "DISCONNECTED" if self.is_configured() else "CAMERA NOT CONFIGURED"

    def ingest_external_frame(self, frame: np.ndarray, latency_ms: Optional[float] = None, source: str = "external") -> bool:
        """Accept an already-decoded frame (used by unit tests or local frame injection)."""
        if not is_valid_frame(frame):
            self.health.record_invalid_frame("Rejected invalid external frame.")
            return False
        now = time.time()
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
        h, w = frame.shape[:2]
        self.buffer.push(
            FramePacket(
                frame=frame.copy(),
                frame_id=fid,
                timestamp=now,
                width=w,
                height=h,
                latency_ms=latency_ms,
                source_url=source,
                simulation=False,
            )
        )
        self.health.record_frame(w, h, now, latency_ms)
        return True

    def get_latest_packet(self) -> Optional[FramePacket]:
        return self.buffer.get_latest()

    def get_latest_jpeg(self, quality: int = 80) -> Optional[bytes]:
        packet = self.buffer.get_latest()
        if packet is None:
            return None
        ok, encoded = cv2.imencode(".jpg", packet.frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return encoded.tobytes() if ok else None

    def save_snapshot(self, frame: Optional[np.ndarray] = None, prefix: str = "spectra") -> Tuple[bool, str]:
        target = frame
        if target is None:
            packet = self.buffer.get_latest()
            if packet is None:
                return False, "No camera frame available to save."
            target = packet.frame
        if not is_valid_frame(target):
            return False, "Cannot save invalid frame."
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self.snapshot_dir / f"{prefix}_{ts}.jpg"
        ok = cv2.imwrite(str(path), target)
        if not ok:
            return False, f"Failed to write snapshot to {path}."
        return True, str(path)

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.reconnect.can_retry():
                if self.reconnect.snapshot()["exhausted"]:
                    with self._lock:
                        self._connected = False
                        self._status_message = "DISCONNECTED (MAX RETRIES REACHED)"
                    break
                time.sleep(0.1)
                continue

            url = self.stream_url
            min_interval = 1.0 / max(0.5, self.target_fps)

            try:
                if self._looks_like_snapshot_url(url):
                    self._poll_http_snapshot(url, min_interval)
                else:
                    self._read_mjpeg_stream(url, min_interval)
            except Exception as exc:
                delay = self.reconnect.register_failure()
                err = f"Camera stream error ({url}): {exc}. Retrying in {delay:.1f}s."
                self.health.record_error(err)
                with self._lock:
                    self._connected = False
                    self._status_message = "RECONNECTING"
                self._stop_event.wait(timeout=delay)

    @staticmethod
    def _looks_like_snapshot_url(url: str) -> bool:
        lower = url.lower()
        return any(lower.endswith(ext) for ext in (".jpg", ".jpeg", ".png")) or "/capture" in lower

    def _poll_http_snapshot(self, url: str, min_interval: float) -> None:
        session = requests.Session()
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            resp = session.get(url, timeout=self.timeout_sec)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if not is_valid_frame(frame):
                self.health.record_invalid_frame("Snapshot decode produced invalid frame.")
                continue
            self.reconnect.reset()
            self._store_frame(frame, latency_ms, url)
            elapsed = time.perf_counter() - t0
            if elapsed < min_interval:
                self._stop_event.wait(timeout=min_interval - elapsed)

    def _read_mjpeg_stream(self, url: str, min_interval: float) -> None:
        with requests.get(url, stream=True, timeout=self.timeout_sec) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
            byte_buf = bytearray()
            last_store = 0.0
            for chunk in resp.iter_content(chunk_size=4096):
                if self._stop_event.is_set():
                    break
                if not chunk:
                    continue
                byte_buf.extend(chunk)
                # Keep memory bounded even if stream sends corrupted bytes.
                if len(byte_buf) > 2 * 1024 * 1024:
                    del byte_buf[:-512 * 1024]

                start = byte_buf.find(b"\xff\xd8")
                end = byte_buf.find(b"\xff\xd9", start + 2 if start != -1 else 0)
                if start != -1 and end != -1:
                    jpg = bytes(byte_buf[start : end + 2])
                    del byte_buf[: end + 2]
                    now_perf = time.perf_counter()
                    if (now_perf - last_store) < min_interval:
                        continue
                    t0 = now_perf
                    arr = np.frombuffer(jpg, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    if not is_valid_frame(frame):
                        self.health.record_invalid_frame("MJPEG frame decode failed.")
                        continue
                    self.reconnect.reset()
                    self._store_frame(frame, latency_ms, url)
                    last_store = now_perf

        if not self._stop_event.is_set():
            raise RuntimeError("MJPEG stream closed by remote host.")

    def _store_frame(self, frame: np.ndarray, latency_ms: float, url: str) -> None:
        now = time.time()
        h, w = frame.shape[:2]
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            self._connected = True
            self._status_message = "CONNECTED"
        self.buffer.push(
            FramePacket(
                frame=frame,
                frame_id=fid,
                timestamp=now,
                width=w,
                height=h,
                latency_ms=round(latency_ms, 2),
                source_url=url,
                simulation=False,
            )
        )
        self.health.record_frame(w, h, now, latency_ms)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "configured": self.is_configured(),
                "running": self._running,
                "connected": self._connected,
                "status": self._status_message,
                "stream_url": self.stream_url,
                "snapshot_url": self.snapshot_url,
                "target_fps": self.target_fps,
                "health": self.health.snapshot(),
                "buffer": self.buffer.stats(),
                "reconnect": self.reconnect.snapshot(),
            }
