"""Explicit vehicle state machine for SPECTRA AI."""

from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Any, Dict, List


class VehicleState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    INITIALIZING = "INITIALIZING"
    MANUAL = "MANUAL"
    AUTONOMOUS = "AUTONOMOUS"
    CAUTION = "CAUTION"
    STOPPED = "STOPPED"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    ERROR = "ERROR"


class VehicleStateManager:
    """Thread-safe state machine with explicit transition history and estop lock."""

    def __init__(self, initial_state: VehicleState = VehicleState.DISCONNECTED) -> None:
        self._state: VehicleState = initial_state
        self._reason: str = "System initialized; awaiting hardware connection."
        self._updated_at: float = time.time()
        self._lock = threading.Lock()
        self._history: List[Dict[str, Any]] = []

    @property
    def state(self) -> VehicleState:
        with self._lock:
            return self._state

    def transition(self, new_state: VehicleState, reason: str, force: bool = False) -> bool:
        """Transition state. EMERGENCY_STOP cannot be left unless force=True (explicit safe reset)."""
        with self._lock:
            if self._state == VehicleState.EMERGENCY_STOP and new_state != VehicleState.EMERGENCY_STOP and not force:
                return False
            if self._state == new_state and self._reason == reason:
                return True
            prev = self._state
            self._state = new_state
            self._reason = reason
            self._updated_at = time.time()
            self._history.append(
                {
                    "timestamp": self._updated_at,
                    "from": prev.value,
                    "to": new_state.value,
                    "reason": reason,
                }
            )
            if len(self._history) > 200:
                self._history = self._history[-200:]
            return True

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state.value,
                "reason": self._reason,
                "updated_at": self._updated_at,
                "recent_transitions": list(self._history[-10:]),
            }
