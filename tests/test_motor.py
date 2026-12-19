"""Automated tests for motor validation, safety latch, watchdog, and ultrasonic sensor."""

from __future__ import annotations

import time
import unittest

from hardware.motor_controller import L298NController, MotorCommandValidator, MotorSafetyManager
from hardware.simulator import HardwareSimulator
from hardware.ultrasonic import UltrasonicSensorManager


class TestMotorAndUltrasonic(unittest.TestCase):
    def test_motor_command_validator(self) -> None:
        v = MotorCommandValidator(max_pwm=255)
        ok, _, d, lp, rp = v.validate("forward", speed_pct=50)
        self.assertTrue(ok)
        self.assertEqual(d, "FORWARD")
        self.assertEqual(lp, 128)
        self.assertEqual(rp, 128)

        ok_bad, _, _, _, _ = v.validate("FLY", speed_pct=50)
        self.assertFalse(ok_bad)
        ok_pwm, _, _, _, _ = v.validate("FORWARD", left_pwm=300, right_pwm=100)
        self.assertFalse(ok_pwm)

    def test_arming_estop_and_watchdog(self) -> None:
        sim = HardwareSimulator()
        sim.enable()
        safety = MotorSafetyManager(command_timeout_sec=0.1, require_arm=True)
        ctrl = L298NController(
            transport_sender=sim.send_motor_command,
            is_connected_fn=sim.is_active,
            safety_manager=safety,
        )

        # Cannot move before arming
        _, ack = ctrl.execute("FORWARD", speed_pct=50)
        self.assertFalse(ack.acknowledged)
        self.assertEqual(ack.status, "REJECTED")

        # Arm and move
        ok, _ = safety.arm()
        self.assertTrue(ok)
        _, ack_ok = ctrl.execute("FORWARD", speed_pct=50)
        self.assertTrue(ack_ok.acknowledged)
        self.assertTrue(ack_ok.simulation)
        self.assertEqual(ack_ok.status, "SIMULATED")

        # Watchdog triggers after timeout
        time.sleep(0.15)
        self.assertTrue(safety.check_watchdog())

        # Emergency stop blocks movement and arming
        safety.trigger_emergency_stop("Test estop")
        self.assertFalse(safety.arm()[0])
        _, ack_block = ctrl.execute("FORWARD", speed_pct=50)
        self.assertFalse(ack_block.acknowledged)

        # Reset clears estop but keeps vehicle disarmed
        safety.reset_emergency_stop()
        self.assertFalse(safety.is_armed)

    def test_disconnected_hardware_never_reports_success(self) -> None:
        safety = MotorSafetyManager(require_arm=False)
        ctrl = L298NController(
            transport_sender=lambda _cmd: None,  # type: ignore[return-value]
            is_connected_fn=lambda: False,
            safety_manager=safety,
        )
        _, ack = ctrl.execute("FORWARD", speed_pct=40)
        self.assertFalse(ack.acknowledged)
        self.assertEqual(ack.status, "DISCONNECTED")

    def test_ultrasonic_validation_timeout_and_sudden_obstacle(self) -> None:
        u = UltrasonicSensorManager(critical_cm=15, warning_cm=30, caution_cm=50, timeout_sec=0.1)
        r_bad = u.ingest_reading(-5.0, source="ESP32_HTTP")
        self.assertFalse(r_bad.valid)
        self.assertEqual(r_bad.zone, "INVALID")

        u.ingest_reading(100.0, source="ESP32_HTTP")
        u.ingest_reading(95.0, source="ESP32_HTTP")
        # Sudden drop must NOT be masked by smoothing
        r_drop = u.ingest_reading(10.0, source="ESP32_HTTP")
        self.assertTrue(r_drop.valid)
        self.assertEqual(r_drop.zone, "CRITICAL")
        self.assertEqual(r_drop.filtered_distance_cm, 10.0)

        # Timeout handling
        time.sleep(0.15)
        r_timeout = u.get_latest()
        self.assertFalse(r_timeout.valid)
        self.assertEqual(r_timeout.zone, "TIMEOUT")


if __name__ == "__main__":
    unittest.main()
