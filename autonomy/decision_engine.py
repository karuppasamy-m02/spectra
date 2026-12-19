"""Rule-based autonomous decision engine with strict safety priority ordering.

Priority order:
1. Emergency stop
2. Hardware communication failure
3. Critical ultrasonic obstacle
4. Red traffic light
5. Unknown traffic signal
6. Low visibility
7. Lane confidence
8. Object detection
9. Normal navigation
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from autonomy.navigation import NavigationPlanner
from autonomy.state_manager import VehicleState


@dataclass
class DecisionOutput:
    state: str
    direction: str
    left_pwm: int
    right_pwm: int
    priority_triggered: int
    rule_name: str
    explanation: str
    timestamp: float = field(default_factory=time.time)
    safety_override: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecisionEngine:
    """Independently testable deterministic safety & navigation decision engine."""

    HAZARD_LABELS = {"person", "car", "bus", "truck", "motorcycle", "bicycle", "dog", "cat"}

    def __init__(self, planner: Optional[NavigationPlanner] = None) -> None:
        self.planner = planner or NavigationPlanner()

    def decide(
        self,
        emergency_stop_active: bool,
        hardware_connected: bool,
        ultrasonic: Dict[str, Any],
        traffic_light: Dict[str, Any],
        visibility: Dict[str, Any],
        lane: Dict[str, Any],
        detections: Optional[List[Dict[str, Any]]] = None,
        autonomous_enabled: bool = True,
    ) -> DecisionOutput:
        now = time.time()
        det_list = detections or []

        # 1. Emergency stop
        if emergency_stop_active:
            return DecisionOutput(
                state=VehicleState.EMERGENCY_STOP.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=1,
                rule_name="EMERGENCY_STOP",
                explanation="Emergency stop is latched. All movement commands blocked until explicit safe reset.",
                timestamp=now,
                safety_override=True,
            )

        # 2. Hardware communication failure
        if not hardware_connected:
            return DecisionOutput(
                state=VehicleState.DISCONNECTED.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=2,
                rule_name="HARDWARE_DISCONNECTED",
                explanation="Hardware communication is disconnected. Issuing safe STOP.",
                timestamp=now,
                safety_override=True,
            )

        # 3. Critical ultrasonic obstacle (never wait for YOLO!)
        u_zone = str(ultrasonic.get("zone", "DISCONNECTED")).upper()
        u_valid = bool(ultrasonic.get("valid", False))
        u_dist = ultrasonic.get("filtered_distance_cm") or ultrasonic.get("raw_distance_cm")
        if u_valid and u_zone == "CRITICAL":
            return DecisionOutput(
                state=VehicleState.EMERGENCY_STOP.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=3,
                rule_name="CRITICAL_OBSTACLE",
                explanation=f"Critical ultrasonic obstacle detected at {u_dist} cm. Immediate STOP.",
                timestamp=now,
                safety_override=True,
            )
        if not u_valid or u_zone in {"TIMEOUT", "INVALID", "DISCONNECTED"}:
            return DecisionOutput(
                state=VehicleState.STOPPED.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=2,
                rule_name="SENSOR_UNAVAILABLE",
                explanation=f"Ultrasonic sensor state is {u_zone}; refusing motion without valid distance.",
                timestamp=now,
                safety_override=True,
            )

        if not autonomous_enabled:
            return DecisionOutput(
                state=VehicleState.MANUAL.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=0,
                rule_name="MANUAL_MODE",
                explanation="Autonomous mode is disabled; manual operator controls vehicle.",
                timestamp=now,
                safety_override=False,
            )

        if u_zone == "WARNING":
            return DecisionOutput(
                state=VehicleState.STOPPED.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=3,
                rule_name="WARNING_OBSTACLE",
                explanation=f"Obstacle in warning zone ({u_dist} cm). Holding STOP.",
                timestamp=now,
                safety_override=True,
            )

        # 4. Red (or Yellow) traffic light
        tl_state = str(traffic_light.get("state", "UNKNOWN")).upper()
        if tl_state == "RED":
            return DecisionOutput(
                state=VehicleState.STOPPED.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=4,
                rule_name="TRAFFIC_LIGHT_RED",
                explanation="Confirmed RED traffic light detected. Vehicle stopped.",
                timestamp=now,
                safety_override=True,
            )
        if tl_state == "YELLOW":
            return DecisionOutput(
                state=VehicleState.STOPPED.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=4,
                rule_name="TRAFFIC_LIGHT_YELLOW",
                explanation="YELLOW traffic light detected. Stopping safely.",
                timestamp=now,
                safety_override=True,
            )

        # 5. Unknown traffic signal (never assume green)
        if tl_state == "UNKNOWN":
            return DecisionOutput(
                state=VehicleState.CAUTION.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=5,
                rule_name="TRAFFIC_LIGHT_UNKNOWN",
                explanation="Traffic signal is UNKNOWN. Refusing to assume green.",
                timestamp=now,
                safety_override=False,
            )

        # 6. Low visibility
        vis_class = str(visibility.get("classification", "UNKNOWN")).upper()
        if vis_class == "HEAVY_FOG":
            return DecisionOutput(
                state=VehicleState.STOPPED.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=6,
                rule_name="HEAVY_FOG",
                explanation="Heavy fog / severe visibility degradation detected. Holding STOP.",
                timestamp=now,
                safety_override=True,
            )
        speed_scale = 0.6 if vis_class == "MODERATE_FOG" else 1.0

        # 7. Lane confidence
        if not bool(lane.get("steering_allowed", False)):
            return DecisionOutput(
                state=VehicleState.CAUTION.value,
                direction="STOP",
                left_pwm=0,
                right_pwm=0,
                priority_triggered=7,
                rule_name="LOW_LANE_CONFIDENCE",
                explanation=lane.get("reason", "Lane confidence is too low to steer safely."),
                timestamp=now,
                safety_override=False,
            )

        # 8. Object detection
        hazards = [d for d in det_list if str(d.get("label", "")).lower() in self.HAZARD_LABELS]
        if hazards:
            labels = ", ".join(sorted({str(d.get("label", "object")) for d in hazards}))
            speed_scale = min(speed_scale, 0.5)
            state_out = VehicleState.CAUTION.value
            extra = f"Caution for detected object(s): {labels}. "
            prio = 8
            rule = "OBJECT_CAUTION"
        elif u_zone == "CAUTION" or vis_class == "MODERATE_FOG":
            speed_scale = min(speed_scale, 0.6)
            state_out = VehicleState.CAUTION.value
            extra = f"Reduced speed (zone={u_zone}, visibility={vis_class}). "
            prio = 8
            rule = "CAUTION_NAVIGATION"
        else:
            state_out = VehicleState.AUTONOMOUS.value
            extra = ""
            prio = 9
            rule = "NORMAL_NAVIGATION"

        # 9. Normal navigation
        direction, lp, rp, nav_msg = self.planner.plan(lane, speed_scale=speed_scale)
        return DecisionOutput(
            state=state_out,
            direction=direction,
            left_pwm=lp,
            right_pwm=rp,
            priority_triggered=prio,
            rule_name=rule,
            explanation=f"{extra}{nav_msg}".strip(),
            timestamp=now,
            safety_override=False,
        )
