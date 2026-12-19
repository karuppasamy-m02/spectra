"""Ultrasonic distance sensor validation, timeout handling, and obstacle zoning."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Dict, List, Optional


@dataclass
class UltrasonicReading:
    raw_distance_cm: Optional[float]
    filtered_distance_cm: Optional[float]
    zone: str  # CRITICAL, WARNING, CAUTION, CLEAR, INVALID, TIMEOUT, DISCONNECTED
    valid: bool
    source: str  # ESP32_HTTP, SERIAL, SIMULATOR, NONE
    timestamp: float
    age_sec: float = 0.0
    reason: str = ""
    simulation: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


class UltrasonicSensorManager:
    """Validates raw ultrasonic distances without masking sudden close obstacles."""

    def __init__(
        self,
        critical_cm: float = 15.0,
        warning_cm: float = 30.0,
        caution_cm: float = 50.0,
        min_valid_cm: float = 2.0,
        max_valid_cm: float = 400.0,
        timeout_sec: float = 1.5,
        smoothing_window: int = 3,
    ) -> None:
        self.critical_cm = float(critical_cm)
        self.warning_cm = float(warning_cm)
        self.caution_cm = float(caution_cm)
        self.min_valid_cm = float(min_valid_cm)
        self.max_valid_cm = float(max_valid_cm)
        self.timeout_sec = float(timeout_sec)
        self._window: Deque[float] = deque(maxlen=max(1, smoothing_window))
        self._history: Deque[UltrasonicReading] = deque(maxlen=200)
        self._last_reading: Optional[UltrasonicReading] = None
        self._last_valid_ts: Optional[float] = None
        self._lock = threading.Lock()
        self._connected: bool = False
        self._last_error: str = "HARDWARE NOT CONNECTED"

    def update_thresholds(
        self,
        critical_cm: Optional[float] = None,
        warning_cm: Optional[float] = None,
        caution_cm: Optional[float] = None,
        timeout_sec: Optional[float] = None,
    ) -> None:
        with self._lock:
            if critical_cm is not None:
                self.critical_cm = float(critical_cm)
            if warning_cm is not None:
                self.warning_cm = float(warning_cm)
            if caution_cm is not None:
                self.caution_cm = float(caution_cm)
            if timeout_sec is not None:
                self.timeout_sec = float(timeout_sec)

    def classify_zone(self, distance_cm: float) -> str:
        if distance_cm <= self.critical_cm:
            return "CRITICAL"
        if distance_cm <= self.warning_cm:
            return "WARNING"
        if distance_cm <= self.caution_cm:
            return "CAUTION"
        return "CLEAR"

    def ingest_reading(
        self,
        distance_cm: Optional[float],
        source: str = "ESP32_HTTP",
        timestamp: Optional[float] = None,
        simulation: bool = False,
        error: Optional[str] = None,
    ) -> UltrasonicReading:
        now = time.time() if timestamp is None else float(timestamp)
        with self._lock:
            if error:
                self._connected = False
                self._last_error = error
                reading = UltrasonicReading(
                    raw_distance_cm=None,
                    filtered_distance_cm=None,
                    zone="TIMEOUT" if "timeout" in error.lower() else "DISCONNECTED",
                    valid=False,
                    source=source,
                    timestamp=now,
                    age_sec=0.0,
                    reason=error,
                    simulation=simulation,
                )
                self._last_reading = reading
                self._history.append(reading)
                return reading

            if distance_cm is None:
                self._last_error = "Sensor returned null distance reading."
                reading = UltrasonicReading(
                    raw_distance_cm=None,
                    filtered_distance_cm=None,
                    zone="INVALID",
                    valid=False,
                    source=source,
                    timestamp=now,
                    reason=self._last_error,
                    simulation=simulation,
                )
                self._last_reading = reading
                self._history.append(reading)
                return reading

            try:
                value = float(distance_cm)
            except (TypeError, ValueError):
                self._last_error = f"Non-numeric distance reading: {distance_cm!r}"
                reading = UltrasonicReading(
                    raw_distance_cm=None,
                    filtered_distance_cm=None,
                    zone="INVALID",
                    valid=False,
                    source=source,
                    timestamp=now,
                    reason=self._last_error,
                    simulation=simulation,
                )
                self._last_reading = reading
                self._history.append(reading)
                return reading

            if value != value or value < self.min_valid_cm or value > self.max_valid_cm:
                self._last_error = (
                    f"Distance {value:.1f} cm outside valid sensor range "
                    f"[{self.min_valid_cm}, {self.max_valid_cm}] cm."
                )
                reading = UltrasonicReading(
                    raw_distance_cm=value,
                    filtered_distance_cm=None,
                    zone="INVALID",
                    valid=False,
                    source=source,
                    timestamp=now,
                    reason=self._last_error,
                    simulation=simulation,
                )
                self._last_reading = reading
                self._history.append(reading)
                return reading

            # Conservative smoothing: NEVER hide sudden close obstacles!
            # Use the minimum of the raw reading and the moving average when the reading drops sharply.
            self._window.append(value)
            avg = sum(self._window) / len(self._window)
            if value <= self.critical_cm or (avg - value) > 10.0:
                filtered = value
                self._window.clear()
                self._window.append(value)
            else:
                filtered = round(avg, 2)

            self._connected = True
            self._last_valid_ts = now
            self._last_error = ""
            zone = self.classify_zone(min(value, filtered))
            reason = (
                f"Prototype zone {zone}: raw={value:.1f} cm, filtered={filtered:.1f} cm."
            )
            reading = UltrasonicReading(
                raw_distance_cm=round(value, 2),
                filtered_distance_cm=round(filtered, 2),
                zone=zone,
                valid=True,
                source=source,
                timestamp=now,
                age_sec=0.0,
                reason=reason,
                simulation=simulation,
            )
            self._last_reading = reading
            self._history.append(reading)
            return reading

    def get_latest(self) -> UltrasonicReading:
        now = time.time()
        with self._lock:
            if self._last_reading is None:
                return UltrasonicReading(
                    raw_distance_cm=None,
                    filtered_distance_cm=None,
                    zone="DISCONNECTED",
                    valid=False,
                    source="NONE",
                    timestamp=now,
                    age_sec=0.0,
                    reason="HARDWARE NOT CONNECTED — no ultrasonic readings received.",
                    simulation=False,
                )
            age = max(0.0, now - self._last_reading.timestamp)
            if self._last_reading.valid and age > self.timeout_sec:
                return UltrasonicReading(
                    raw_distance_cm=self._last_reading.raw_distance_cm,
                    filtered_distance_cm=self._last_reading.filtered_distance_cm,
                    zone="TIMEOUT",
                    valid=False,
                    source=self._last_reading.source,
                    timestamp=self._last_reading.timestamp,
                    age_sec=round(age, 3),
                    reason=f"Ultrasonic sensor timeout ({age:.2f}s > {self.timeout_sec:.2f}s).",
                    simulation=self._last_reading.simulation,
                )
            return UltrasonicReading(
                raw_distance_cm=self._last_reading.raw_distance_cm,
                filtered_distance_cm=self._last_reading.filtered_distance_cm,
                zone=self._last_reading.zone,
                valid=self._last_reading.valid,
                source=self._last_reading.source,
                timestamp=self._last_reading.timestamp,
                age_sec=round(age, 3),
                reason=self._last_reading.reason,
                simulation=self._last_reading.simulation,
            )

    def get_status(self) -> Dict:
        latest = self.get_latest()
        with self._lock:
            return {
                "connected": self._connected and latest.valid,
                "status": "SIMULATION MODE" if (latest.simulation and latest.valid) else (
                    "CONNECTED" if (self._connected and latest.valid) else latest.zone
                ),
                "latest": latest.to_dict(),
                "thresholds_cm": {
                    "critical": self.critical_cm,
                    "warning": self.warning_cm,
                    "caution": self.caution_cm,
                    "min_valid": self.min_valid_cm,
                    "max_valid": self.max_valid_cm,
                },
                "timeout_sec": self.timeout_sec,
                "note": "Initial prototype thresholds only; not universal safe driving distances.",
                "error": self._last_error,
            }

    def get_history(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            items = list(self._history)[-max(1, min(limit, 200)):]
        return [r.to_dict() for r in items]

    def reset(self) -> None:
        with self._lock:
            self._window.clear()
            self._last_reading = None
            self._last_valid_ts = None
            self._connected = False
            self._last_error = "HARDWARE NOT CONNECTED"
