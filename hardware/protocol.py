"""Structured firmware communication protocol between Laptop and ESP32."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class MotorDirection(str, Enum):
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STOP = "STOP"


VALID_DIRECTIONS = {d.value for d in MotorDirection}


@dataclass
class MotorCommand:
    """Canonical motor command packet sent to ESP32 firmware."""

    direction: str
    left_pwm: int
    right_pwm: int
    command_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    sequence: int = 0
    timestamp: float = field(default_factory=time.time)
    origin: str = "MANUAL"

    def to_payload(self) -> Dict[str, Any]:
        return {
            "command_id": self.command_id,
            "direction": self.direction.upper(),
            "left_pwm": int(self.left_pwm),
            "right_pwm": int(self.right_pwm),
            "sequence": int(self.sequence),
            "timestamp": round(float(self.timestamp), 3),
        }

    def to_json_line(self) -> str:
        return json.dumps(self.to_payload(), separators=(",", ":")) + "\n"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CommandAck:
    """Acknowledgement returned by ESP32 firmware (or explicitly marked simulated)."""

    command_id: str
    acknowledged: bool
    status: str  # ACK, REJECTED, TIMEOUT, DISCONNECTED, ERROR, SIMULATED
    message: str = ""
    sequence: Optional[int] = None
    applied_direction: Optional[str] = None
    applied_left_pwm: Optional[int] = None
    applied_right_pwm: Optional[int] = None
    latency_ms: Optional[float] = None
    timestamp: float = field(default_factory=time.time)
    simulation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_ack_payload(
    raw: Dict[str, Any],
    expected_command_id: str,
    latency_ms: Optional[float] = None,
    simulation: bool = False,
) -> CommandAck:
    """Validate and convert an ESP32 JSON acknowledgement payload."""
    if not isinstance(raw, dict):
        return CommandAck(
            command_id=expected_command_id,
            acknowledged=False,
            status="ERROR",
            message="Malformed acknowledgement payload (expected JSON object).",
            latency_ms=latency_ms,
            simulation=simulation,
        )

    cmd_id = str(raw.get("command_id", ""))
    status = str(raw.get("status", "")).upper()
    ok = bool(raw.get("ok", status in {"ACK", "OK", "SIMULATED"}))

    if cmd_id and cmd_id != expected_command_id:
        return CommandAck(
            command_id=expected_command_id,
            acknowledged=False,
            status="ERROR",
            message=f"Mismatched command_id in ack (got {cmd_id}, expected {expected_command_id}).",
            latency_ms=latency_ms,
            simulation=simulation,
        )

    return CommandAck(
        command_id=expected_command_id,
        acknowledged=ok,
        status=("SIMULATED" if simulation and ok else ("ACK" if ok else (status or "REJECTED"))),
        message=str(raw.get("message", raw.get("error", ""))),
        sequence=raw.get("sequence"),
        applied_direction=raw.get("direction"),
        applied_left_pwm=raw.get("left_pwm"),
        applied_right_pwm=raw.get("right_pwm"),
        latency_ms=latency_ms,
        simulation=simulation,
    )
