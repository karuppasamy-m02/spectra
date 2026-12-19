"""Integration tests for Flask REST API endpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.config import SpectraConfig
from backend.server import create_app


class TestFlaskAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        cfg = SpectraConfig(
            db_path=str(Path(self._tmp.name) / "test.db"),
            snapshot_dir=str(Path(self._tmp.name) / "snapshots"),
            log_dir=str(Path(self._tmp.name) / "logs"),
            camera_url="http://NOT_CONFIGURED/stream",
            esp32_base_url="http://NOT_CONFIGURED",
            simulation_mode=False,
        )
        self.app = create_app(cfg, start_workers=False)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.app.config["SPECTRA_RUNTIME"].shutdown()
        self._tmp.cleanup()

    def test_health_and_versioned_health(self) -> None:
        r1 = self.client.get("/api/system/health")
        r2 = self.client.get("/api/v1/system/health")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r1.get_json()["ok"])

    def test_camera_unconfigured_returns_400_and_frame_404(self) -> None:
        rc = self.client.post("/api/camera/connect", json={})
        self.assertEqual(rc.status_code, 400)
        rf = self.client.get("/api/camera/frame")
        self.assertEqual(rf.status_code, 404)

    def test_simulator_arm_drive_estop_reset_flow(self) -> None:
        # Enable simulator explicitly
        r_sim = self.client.post("/api/hardware/connect", json={"transport": "SIMULATOR"})
        self.assertEqual(r_sim.status_code, 200)
        self.assertTrue(r_sim.get_json()["hardware"]["simulation_mode"])

        # Command before arming must be rejected
        r_unarmed = self.client.post("/api/vehicle/command", json={"direction": "FORWARD", "speed_pct": 50})
        self.assertEqual(r_unarmed.status_code, 400)

        # Arm & drive
        self.assertEqual(self.client.post("/api/vehicle/arm", json={"arm": True}).status_code, 200)
        r_drive = self.client.post("/api/vehicle/command", json={"direction": "FORWARD", "speed_pct": 50})
        self.assertEqual(r_drive.status_code, 200)
        self.assertTrue(r_drive.get_json()["ack"]["simulation"])

        # Emergency stop overrides movement
        r_estop = self.client.post("/api/vehicle/emergency-stop", json={"reason": "test"})
        self.assertEqual(r_estop.status_code, 200)
        r_blocked = self.client.post("/api/vehicle/command", json={"direction": "FORWARD", "speed_pct": 50})
        self.assertEqual(r_blocked.status_code, 400)

        # Reset requires confirmation token
        self.assertEqual(
            self.client.post("/api/vehicle/reset-estop", json={"confirmation": "nope"}).status_code, 400
        )
        self.assertEqual(
            self.client.post("/api/vehicle/reset-estop", json={"confirmation": "RESET_CONFIRMED"}).status_code,
            200,
        )

    def test_csv_export(self) -> None:
        resp = self.client.get("/api/system/logs/export?table=system_events")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/csv", resp.content_type)


if __name__ == "__main__":
    unittest.main()
