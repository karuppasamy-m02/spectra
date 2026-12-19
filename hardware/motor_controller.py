"""Motor control abstraction, validation, watchdog, and L298N controller."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Tuple

from hardware.protocol import CommandAck, MotorCommand, VALID_DIRECTIONS


class MotorCommandValidator:
    """Validates direction, PWM bounds, and speed percentage before dispatch."""

    def __init__(self, max_pwm: int = 255) -> None:
        self.max_pwm = max(0, min(255, int(max_pwm)))

    def validate(
        self,
        direction: str,
        left_pwm: Optional[int] = None,
        right_pwm: Optional[int] = None,
        speed_pct: Optional[float] = None,
    ) -> Tuple[bool, str, Optional[str], int, int]:
        if not isinstance(direction, str) or direction.strip().upper() not in VALID_DIRECTIONS:
            return (
                False,
                f"Invalid direction '{direction}'. Allowed: {sorted(VALID_DIRECTIONS)}",
                None,
                0,
                0,
            )
        norm_dir = direction.strip().upper()

        if norm_dir == "STOP":
            return True, "Validated STOP command.", "STOP", 0, 0

        if left_pwm is None or right_pwm is None:
            pct = 50.0 if speed_pct is None else float(speed_pct)
            if pct < 0.0 or pct > 100.0:
                return False, f"speed_pct {pct} out of range [0, 100].", None, 0, 0
            pwm = int(round((pct / 100.0) * self.max_pwm))
            if left_pwm is None:
                left_pwm = pwm
            if right_pwm is None:
                right_pwm = pwm

        try:
            lp = int(left_pwm)
            rp = int(right_pwm)
        except (TypeError, ValueError):
            return False, "PWM values must be integers.", None, 0, 0

        if lp < 0 or lp > self.max_pwm or rp < 0 or rp > self.max_pwm:
            return (
                False,
                f"PWM values ({lp}, {rp}) out of range [0, {self.max_pwm}].",
                None,
                0,
                0,
            )

        return True, "Validated motor command.", norm_dir, lp, rp


class MotorSafetyManager:
    """Enforces arming, emergency-stop latch, and command timeout watchdog."""

    def __init__(
        self,
        command_timeout_sec: float = 1.0,
        require_arm: bool = True,
    ) -> None:
        self.command_timeout_sec = float(command_timeout_sec)
        self.require_arm = bool(require_arm)
        self._lock = threading.Lock()
        self._armed: bool = False
        self._emergency_stopped: bool = False
        self._estop_reason: str = ""
        self._last_command_ts: float = 0.0
        self._last_direction: str = "STOP"

    @property
    def is_armed(self) -> bool:
        with self._lock:
            return self._armed

    @property
    def is_emergency_stopped(self) -> bool:
        with self._lock:
            return self._emergency_stopped

    def arm(self) -> Tuple[bool, str]:
        with self._lock:
            if self._emergency_stopped:
                return False, "Cannot arm while EMERGENCY_STOP is latched. Reset emergency stop first."
            self._armed = True
            self._last_command_ts = time.time()
            return True, "Motors armed."

    def disarm(self, reason: str = "Manual disarm.") -> str:
        with self._lock:
            self._armed = False
            self._last_direction = "STOP"
            return reason

    def trigger_emergency_stop(self, reason: str = "Emergency stop requested.") -> None:
        with self._lock:
            self._emergency_stopped = True
            self._estop_reason = reason
            self._armed = False
            self._last_direction = "STOP"

    def reset_emergency_stop(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._emergency_stopped:
                return True, "Emergency stop is not active."
            self._emergency_stopped = False
            self._estop_reason = ""
            # Never auto-arm after reset; require explicit arming procedure.
            self._armed = False
            self._last_direction = "STOP"
            return True, "Emergency stop cleared. Vehicle remains disarmed until explicitly armed."

    def authorize_command(self, direction: str, origin: str = "MANUAL") -> Tuple[bool, str]:
        norm_dir = direction.upper()
        with self._lock:
            if norm_dir == "STOP":
                self._last_command_ts = time.time()
                self._last_direction = "STOP"
                return True, "STOP command always permitted."
            if self._emergency_stopped:
                return False, f"Blocked by EMERGENCY_STOP: {self._estop_reason}"
            if self.require_arm and not self._armed:
                return False, "Vehicle is disarmed. Explicitly arm motors before sending movement commands."
            self._last_command_ts = time.time()
            self._last_direction = norm_dir
            return True, f"Authorized ({origin})."

    def check_watchdog(self, now: Optional[float] = None) -> bool:
        """Returns True if watchdog timeout expired while vehicle was not stopped."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            if self._last_direction == "STOP":
                return False
            if self._last_command_ts <= 0:
                return False
            return (ts - self._last_command_ts) > self.command_timeout_sec

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "armed": self._armed,
                "emergency_stopped": self._emergency_stopped,
                "estop_reason": self._estop_reason,
                "require_arm": self.require_arm,
                "command_timeout_sec": self.command_timeout_sec,
                "last_direction": self._last_direction,
                "last_command_age_sec": (
                    round(max(0.0, time.time() - self._last_command_ts), 3)
                    if self._last_command_ts > 0
                    else None
                ),
            }


class MotorController(ABC):
    """Abstract motor controller interface decoupled from transport (Wi-Fi/Serial/Sim)."""

    @abstractmethod
    def send_command(self, command: MotorCommand) -> CommandAck:
        raise NotImplementedError

    @abstractmethod
    def stop(self, origin: str = "SAFETY") -> CommandAck:
        raise NotImplementedError

    @abstractmethod
    def is_connected(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        raise NotImplementedError


class L298NController(MotorController):
    """L298N dual H-bridge motor controller using a pluggable transport callback."""

    def __init__(
        self,
        transport_sender: Callable[[MotorCommand], CommandAck],
        is_connected_fn: Callable[[], bool],
        validator: Optional[MotorCommandValidator] = None,
        safety_manager: Optional[MotorSafetyManager] = None,
        max_pwm: int = 255,
    ) -> None:
        self._transport_sender = transport_sender
        self._is_connected_fn = is_connected_fn
        self.validator = validator or MotorCommandValidator(max_pwm=max_pwm)
        self.safety = safety_manager or MotorSafetyManager()
        self._lock = threading.Lock()
        self._sequence: int = 0
        self._current_direction: str = "STOP"
        self._left_pwm: int = 0
        self._right_pwm: int = 0
        self._last_ack: Optional[CommandAck] = None

    def set_transport(
        self,
        transport_sender: Callable[[MotorCommand], CommandAck],
        is_connected_fn: Callable[[], bool],
    ) -> None:
        with self._lock:
            self._transport_sender = transport_sender
            self._is_connected_fn = is_connected_fn

    def is_connected(self) -> bool:
        try:
            return bool(self._is_connected_fn())
        except Exception:
            return False

    def next_sequence(self) -> int:
        with self._lock:
            self._sequence += 1
            return self._sequence

    def execute(
        self,
        direction: str,
        left_pwm: Optional[int] = None,
        right_pwm: Optional[int] = None,
        speed_pct: Optional[float] = None,
        origin: str = "MANUAL",
    ) -> Tuple[MotorCommand, CommandAck]:
        ok, msg, norm_dir, lp, rp = self.validator.validate(
            direction=direction,
            left_pwm=left_pwm,
            right_pwm=right_pwm,
            speed_pct=speed_pct,
        )
        if not ok or norm_dir is None:
            cmd = MotorCommand(direction="STOP", left_pwm=0, right_pwm=0, origin=origin)
            ack = CommandAck(
                command_id=cmd.command_id,
                acknowledged=False,
                status="REJECTED",
                message=msg,
            )
            with self._lock:
                self._last_ack = ack
            return cmd, ack

        auth_ok, auth_msg = self.safety.authorize_command(norm_dir, origin=origin)
        if not auth_ok:
            cmd = MotorCommand(direction=norm_dir, left_pwm=lp, right_pwm=rp, origin=origin)
            ack = CommandAck(
                command_id=cmd.command_id,
                acknowledged=False,
                status="REJECTED",
                message=auth_msg,
            )
            with self._lock:
                self._last_ack = ack
            return cmd, ack

        cmd = MotorCommand(
            direction=norm_dir,
            left_pwm=lp,
            right_pwm=rp,
            sequence=self.next_sequence(),
            origin=origin,
        )
        ack = self.send_command(cmd)
        return cmd, ack

    def send_command(self, command: MotorCommand) -> CommandAck:
        if not self.is_connected():
            ack = CommandAck(
                command_id=command.command_id,
                acknowledged=False,
                status="DISCONNECTED",
                message="HARDWARE NOT CONNECTED — motor command not executed.",
                sequence=command.sequence,
            )
            with self._lock:
                self._current_direction = "STOP"
                self._left_pwm = 0
                self._right_pwm = 0
                self._last_ack = ack
            return ack

        ack = self._transport_sender(command)
        with self._lock:
            self._last_ack = ack
            if ack.acknowledged:
                self._current_direction = command.direction
                self._left_pwm = command.left_pwm
                self._right_pwm = command.right_pwm
            else:
                # Never assume a motor command succeeded without acknowledgement.
                self._current_direction = "STOP"
                self._left_pwm = 0
                self._right_pwm = 0
        return ack

    def stop(self, origin: str = "SAFETY") -> CommandAck:
        cmd = MotorCommand(
            direction="STOP",
            left_pwm=0,
            right_pwm=0,
            sequence=self.next_sequence(),
            origin=origin,
        )
        self.safety.authorize_command("STOP", origin=origin)
        ack = self.send_command(cmd)
        with self._lock:
            self._current_direction = "STOP"
            self._left_pwm = 0
            self._right_pwm = 0
        return ack

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "connected": self.is_connected(),
                "direction": self._current_direction,
                "left_pwm": self._left_pwm,
                "right_pwm": self._right_pwm,
                "sequence": self._sequence,
                "safety": self.safety.get_status(),
                "last_ack": self._last_ack.to_dict() if self._last_ack else None,
            }
