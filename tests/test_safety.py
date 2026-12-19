"""Automated tests for autonomous decision priority ordering and safety manager."""

from __future__ import annotations

import unittest

from autonomy.decision_engine import DecisionEngine
from autonomy.safety_manager import AutonomySafetyManager


class TestDecisionSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DecisionEngine()
        self.clear_ultra = {"valid": True, "zone": "CLEAR", "filtered_distance_cm": 90.0}
        self.green_tl = {"state": "GREEN", "confidence": 0.9}
        self.clear_vis = {"classification": "CLEAR"}
        self.good_lane = {"steering_allowed": True, "confidence": 0.85, "lateral_offset_norm": 0.0}

    def test_priority_1_emergency_stop(self) -> None:
        d = self.engine.decide(
            emergency_stop_active=True,
            hardware_connected=True,
            ultrasonic=self.clear_ultra,
            traffic_light=self.green_tl,
            visibility=self.clear_vis,
            lane=self.good_lane,
        )
        self.assertEqual(d.priority_triggered, 1)
        self.assertEqual(d.direction, "STOP")

    def test_priority_2_disconnected(self) -> None:
        d = self.engine.decide(
            emergency_stop_active=False,
            hardware_connected=False,
            ultrasonic=self.clear_ultra,
            traffic_light=self.green_tl,
            visibility=self.clear_vis,
            lane=self.good_lane,
        )
        self.assertEqual(d.priority_triggered, 2)
        self.assertEqual(d.state, "DISCONNECTED")
        self.assertEqual(d.direction, "STOP")

    def test_priority_3_critical_obstacle(self) -> None:
        d = self.engine.decide(
            emergency_stop_active=False,
            hardware_connected=True,
            ultrasonic={"valid": True, "zone": "CRITICAL", "filtered_distance_cm": 9.5},
            traffic_light=self.green_tl,
            visibility=self.clear_vis,
            lane=self.good_lane,
        )
        self.assertEqual(d.priority_triggered, 3)
        self.assertEqual(d.state, "EMERGENCY_STOP")
        self.assertEqual(d.direction, "STOP")

    def test_priority_4_red_light_and_5_unknown(self) -> None:
        d_red = self.engine.decide(
            False, True, self.clear_ultra, {"state": "RED"}, self.clear_vis, self.good_lane
        )
        self.assertEqual(d_red.priority_triggered, 4)
        self.assertEqual(d_red.direction, "STOP")

        d_unk = self.engine.decide(
            False, True, self.clear_ultra, {"state": "UNKNOWN"}, self.clear_vis, self.good_lane
        )
        self.assertEqual(d_unk.priority_triggered, 5)
        self.assertEqual(d_unk.direction, "STOP")

    def test_priority_6_heavy_fog_and_7_low_lane_confidence(self) -> None:
        d_fog = self.engine.decide(
            False, True, self.clear_ultra, self.green_tl, {"classification": "HEAVY_FOG"}, self.good_lane
        )
        self.assertEqual(d_fog.priority_triggered, 6)
        self.assertEqual(d_fog.direction, "STOP")

        d_lane = self.engine.decide(
            False,
            True,
            self.clear_ultra,
            self.green_tl,
            self.clear_vis,
            {"steering_allowed": False, "confidence": 0.2, "lateral_offset_norm": None},
        )
        self.assertEqual(d_lane.priority_triggered, 7)
        self.assertEqual(d_lane.direction, "STOP")

    def test_priority_9_normal_navigation(self) -> None:
        d = self.engine.decide(
            False, True, self.clear_ultra, self.green_tl, self.clear_vis, self.good_lane
        )
        self.assertEqual(d.priority_triggered, 9)
        self.assertEqual(d.direction, "FORWARD")
        self.assertGreater(d.left_pwm, 0)

    def test_resume_confirmation(self) -> None:
        sm = AutonomySafetyManager()
        self.assertFalse(sm.validate_resume_after_estop("wrong")[0])
        self.assertTrue(sm.validate_resume_after_estop("RESET_CONFIRMED")[0])


if __name__ == "__main__":
    unittest.main()
