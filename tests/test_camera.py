"""Automated tests for CameraManager, FrameBuffer, HealthMonitor, and ReconnectManager."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from vision.camera import (
    CameraHealthMonitor,
    CameraManager,
    CameraReconnectManager,
    FrameBuffer,
    FramePacket,
    is_valid_frame,
)


class TestCameraModule(unittest.TestCase):
    def test_is_valid_frame(self) -> None:
        self.assertFalse(is_valid_frame(None))
        self.assertFalse(is_valid_frame(np.array([])))
        self.assertFalse(is_valid_frame(np.zeros((8, 8, 3), dtype=np.uint8)))
        self.assertTrue(is_valid_frame(np.zeros((64, 64, 3), dtype=np.uint8)))

    def test_frame_buffer_bounded(self) -> None:
        buf = FrameBuffer(maxlen=2)
        for i in range(5):
            buf.push(
                FramePacket(
                    frame=np.zeros((32, 32, 3), dtype=np.uint8),
                    frame_id=i,
                    timestamp=time.time(),
                    width=32,
                    height=32,
                )
            )
        latest = buf.get_latest()
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.frame_id, 4)
        stats = buf.stats()
        self.assertEqual(stats["buffered"], 2)
        self.assertEqual(stats["total_dropped"], 3)

    def test_health_monitor_fps_and_latency(self) -> None:
        hm = CameraHealthMonitor()
        t0 = 100.0
        for i in range(6):
            hm.record_frame(320, 240, t0 + i * 0.1, latency_ms=12.0)
        snap = hm.snapshot()
        self.assertAlmostEqual(snap["fps"], 10.0, places=1)
        self.assertEqual(snap["resolution"], {"width": 320, "height": 240})
        self.assertAlmostEqual(snap["latency_ms"], 12.0, places=1)

    def test_reconnect_backoff(self) -> None:
        rm = CameraReconnectManager(base_interval_sec=1.0, max_attempts=2)
        self.assertTrue(rm.can_retry(now=10.0))
        delay1 = rm.register_failure(now=10.0)
        self.assertGreaterEqual(delay1, 1.0)
        self.assertFalse(rm.can_retry(now=10.2))
        self.assertTrue(rm.can_retry(now=12.0))
        rm.register_failure(now=12.0)
        self.assertTrue(rm.snapshot()["exhausted"])
        self.assertFalse(rm.can_retry(now=100.0))

    def test_unconfigured_camera_refuses_connect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cam = CameraManager(stream_url="http://NOT_CONFIGURED/stream", snapshot_dir=tmp)
            ok, msg = cam.connect()
            self.assertFalse(ok)
            self.assertIn("not configured", msg.lower())
            self.assertFalse(cam.is_connected())

    def test_ingest_external_frame_and_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cam = CameraManager(snapshot_dir=tmp)
            self.assertFalse(cam.ingest_external_frame(np.zeros((4, 4, 3), dtype=np.uint8)))
            self.assertEqual(cam.health.invalid_frames, 1)

            frame = np.full((120, 160, 3), 100, dtype=np.uint8)
            self.assertTrue(cam.ingest_external_frame(frame, latency_ms=5.0))
            jpeg = cam.get_latest_jpeg()
            self.assertIsNotNone(jpeg)
            ok, saved_path = cam.save_snapshot(prefix="unit")
            self.assertTrue(ok)
            self.assertTrue(Path(saved_path).exists())


if __name__ == "__main__":
    unittest.main()
