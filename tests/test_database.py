"""Automated tests for SQLite database schema, repository CRUD, and CSV export."""

from __future__ import annotations

import unittest

from database.database import DatabaseManager
from database.repository import SpectraRepository


class TestDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.db = DatabaseManager(":memory:")
        self.repo = SpectraRepository(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_all_tables_crud_and_csv_export(self) -> None:
        self.repo.log_event("SYSTEM", "INFO", "Boot ok")
        self.assertEqual(len(self.repo.get_events()), 1)

        self.repo.add_detection_records(
            [{"label": "person", "confidence": 0.91, "bbox": [1, 2, 30, 40]}],
            frame_id=1,
            model_name="yolov8n.pt",
            inference_ms=25.0,
        )
        self.assertEqual(len(self.repo.get_detections()), 1)

        self.repo.add_traffic_light_record("RED", 0.88, raw_state="RED", confirmed_frames=3)
        self.assertEqual(len(self.repo.get_traffic_light_history()), 1)

        self.repo.add_obstacle_record(22.5, 22.5, "WARNING", True, "SIMULATOR", simulation=True)
        self.assertEqual(len(self.repo.get_obstacle_history()), 1)

        self.repo.add_visibility_record("MODERATE_FOG", 0.35, 0.25, 0.05, 0.48, "clahe", 4.1)
        self.assertEqual(len(self.repo.get_visibility_history()), 1)

        self.repo.add_vehicle_command("cmd1", "STOP", 0, 0, "SAFETY", True, "ACK")
        self.assertEqual(len(self.repo.get_vehicle_commands()), 1)

        self.repo.add_hardware_session("ESP32", "http://192.168.1.50", "CONNECTED")
        self.assertEqual(len(self.repo.get_hardware_sessions()), 1)

        self.repo.set_setting("camera_fps", 10, "Target FPS")
        self.assertEqual(self.repo.get_setting("camera_fps"), "10")

        csv_out = self.repo.export_table_csv("system_events")
        self.assertIn("Boot ok", csv_out)
        with self.assertRaises(ValueError):
            self.repo.export_table_csv("nonexistent_table")


if __name__ == "__main__":
    unittest.main()
