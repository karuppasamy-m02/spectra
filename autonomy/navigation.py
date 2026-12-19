"""Simple rule-based navigation planner respecting lane confidence limits."""

from __future__ import annotations

from typing import Any, Dict, Tuple


class NavigationPlanner:
    """Converts lane-center offset into safe differential motor commands."""

    def __init__(self, center_deadband_norm: float = 0.15, base_speed_pct: float = 40.0) -> None:
        self.center_deadband_norm = float(center_deadband_norm)
        self.base_speed_pct = float(base_speed_pct)

    def plan(self, lane_result: Dict[str, Any], speed_scale: float = 1.0) -> Tuple[str, int, int, str]:
        confidence = float(lane_result.get("confidence", 0.0))
        steering_allowed = bool(lane_result.get("steering_allowed", False))
        offset_norm = lane_result.get("lateral_offset_norm")

        if not steering_allowed or offset_norm is None or confidence < 0.5:
            return "STOP", 0, 0, "Low lane confidence; refusing to force steering."

        pwm_base = int(round((self.base_speed_pct * max(0.0, min(1.0, speed_scale)) / 100.0) * 255))
        if abs(float(offset_norm)) <= self.center_deadband_norm:
            return "FORWARD", pwm_base, pwm_base, f"Centered in lane (offset={offset_norm:+.2f})."
        if float(offset_norm) > self.center_deadband_norm:
            right_pwm = max(0, int(round(pwm_base * 0.55)))
            return "RIGHT", pwm_base, right_pwm, f"Lane center is right (offset={offset_norm:+.2f})."
        left_pwm = max(0, int(round(pwm_base * 0.55)))
        return "LEFT", left_pwm, pwm_base, f"Lane center is left (offset={offset_norm:+.2f})."
