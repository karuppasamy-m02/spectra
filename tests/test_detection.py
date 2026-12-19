"""Automated tests for Object Detection, Traffic Light, Lane, Fog, and Enhancement."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from vision.fog_detection import FogDetectionEngine
from vision.image_enhancement import ImageEnhancementEngine
from vision.lane_detection import LaneDetectionEngine
from vision.object_detection import ObjectDetectionEngine
from vision.traffic_light import TrafficLightRecognizer


class TestVisionModules(unittest.TestCase):
    def test_yolo_missing_model_never_fakes_detections(self) -> None:
        engine = ObjectDetectionEngine(model_path="models/nonexistent_model.pt")
        ok, msg = engine.load_model()
        self.assertFalse(ok)
        self.assertTrue(len(msg) > 0)

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        res = engine.detect(frame)
        self.assertFalse(res["model_loaded"])
        self.assertEqual(res["detections"], [])
        self.assertEqual(res["counts"], {})

    def test_traffic_light_hsv_and_temporal_confirmation(self) -> None:
        tl = TrafficLightRecognizer(confirmation_frames=3, min_active_ratio=0.05, min_pixel_count=20)
        # Create BGR frame with a bright RED box inside the candidate ROI
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        cv2.rectangle(frame, (30, 20), (80, 70), (0, 0, 255), -1)  # BGR red
        dets = [{"label": "traffic light", "bbox": [20, 10, 90, 110], "confidence": 0.9}]

        r1 = tl.analyze(frame, dets)
        self.assertEqual(r1["raw_state"], "RED")
        self.assertEqual(r1["state"], "UNKNOWN")  # Not yet confirmed across 3 frames
        tl.analyze(frame, dets)
        r3 = tl.analyze(frame, dets)
        self.assertEqual(r3["state"], "RED")
        self.assertEqual(r3["confirmed_frames"], 3)

        # Single frame without candidates must fall back to UNKNOWN
        r_none = tl.analyze(frame, [])
        self.assertEqual(r_none["state"], "UNKNOWN")

    def test_lane_detection_blank_vs_lanes(self) -> None:
        lane = LaneDetectionEngine()
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        res_blank, _ = lane.detect(blank)
        self.assertFalse(res_blank["steering_allowed"])
        self.assertEqual(res_blank["status"], "UNCERTAIN")

        road = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.line(road, (40, 239), (130, 145), (255, 255, 255), 5)
        cv2.line(road, (280, 239), (190, 145), (255, 255, 255), 5)
        res_road, overlay = lane.detect(road, draw_overlay=True)
        self.assertIsNotNone(overlay)
        self.assertTrue(res_road["left_lane_detected"])
        self.assertTrue(res_road["right_lane_detected"])
        self.assertTrue(res_road["steering_allowed"])

    def test_fog_detection_and_enhancement(self) -> None:
        fog = FogDetectionEngine()
        enh = ImageEnhancementEngine()

        # Synthetic heavy fog frame (very bright, almost zero contrast)
        foggy = np.full((120, 160, 3), 210, dtype=np.uint8)
        res_fog = fog.analyze(foggy)
        self.assertEqual(res_fog["classification"], "HEAVY_FOG")

        # High-contrast textured frame
        clear = np.zeros((120, 160, 3), dtype=np.uint8)
        for x in range(0, 160, 16):
            cv2.rectangle(clear, (x, 0), (x + 8, 120), (255, 255, 255), -1)
        res_clear = fog.analyze(clear)
        self.assertEqual(res_clear["classification"], "CLEAR")

        # Enhancement outputs valid images
        out_clahe, meta = enh.enhance(foggy, method="clahe", gamma=1.2, white_balance=True)
        self.assertIsNotNone(out_clahe)
        self.assertEqual(out_clahe.shape, foggy.shape)
        self.assertEqual(meta["error"], "")

        out_dcp, meta_dcp = enh.enhance(clear, method="dcp")
        self.assertIsNotNone(out_dcp)
        self.assertEqual(out_dcp.shape, clear.shape)
        self.assertEqual(meta_dcp["method"], "dcp")


if __name__ == "__main__":
    unittest.main()
