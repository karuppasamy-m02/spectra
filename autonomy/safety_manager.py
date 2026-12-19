"""High-level autonomy safety checks and safe reset procedures."""

from __future__ import annotations

from typing import Dict, Tuple


class AutonomySafetyManager:
    """Enforces safe operating envelopes for prototype indoor robotic testing."""

    PROTOTYPE_DISCLAIMER = (
        "SPECTRA AI is an educational prototype platform. "
        "It is NOT road-certified or safe for public-road autonomous operation."
    )

    @staticmethod
    def can_enable_autonomous(
        emergency_stopped: bool,
        hardware_connected: bool,
        simulation_mode: bool,
        ultrasonic_valid: bool,
    ) -> Tuple[bool, str]:
        if emergency_stopped:
            return False, "Cannot enable autonomous mode while EMERGENCY_STOP is active."
        if not hardware_connected and not simulation_mode:
            return False, "HARDWARE NOT CONNECTED. Connect ESP32 or explicitly enable SIMULATION MODE."
        if not ultrasonic_valid and not simulation_mode:
            return False, "Ultrasonic sensor reading is invalid or timed out."
        return True, (
            "Autonomous mode permitted (SIMULATION MODE)."
            if simulation_mode and not hardware_connected
            else "Autonomous mode permitted."
        )

    @staticmethod
    def validate_resume_after_estop(confirmation_token: str) -> Tuple[bool, str]:
        if (confirmation_token or "").strip().upper() != "RESET_CONFIRMED":
            return False, "Explicit reset confirmation ('RESET_CONFIRMED') is required."
        return True, "Emergency stop reset confirmed. Vehicle remains STOPPED and DISARMED."

    def info(self) -> Dict[str, str]:
        return {"disclaimer": self.PROTOTYPE_DISCLAIMER}
