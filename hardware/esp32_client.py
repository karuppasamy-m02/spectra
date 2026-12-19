"""ESP32 Wi-Fi HTTP client with strict timeouts and explicit disconnection handling."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional, Tuple

import requests

from hardware.protocol import CommandAck, MotorCommand, parse_ack_payload


class ESP32WiFiClient:
    """Communicates with ESP32 motor/ultrasonic firmware over local Wi-Fi HTTP."""

    def __init__(self, base_url: str = "http://NOT_CONFIGURED", timeout_sec: float = 1.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._connected: bool = False
        self._last_error: str = "HARDWARE NOT CONNECTED"
        self._last_latency_ms: Optional[float] = None
        self._last_seen_ts: Optional[float] = None
        self._lock = threading.Lock()
        self._session = requests.Session()

    def is_configured(self) -> bool:
        return bool(self.base_url) and "NOT_CONFIGURED" not in self.base_url.upper()

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def configure(self, base_url: str, timeout_sec: Optional[float] = None) -> None:
        with self._lock:
            self.base_url = base_url.strip().rstrip("/")
            if timeout_sec is not None:
                self.timeout_sec = float(timeout_sec)
            self._connected = False
            self._last_error = "Configuration updated; awaiting connection test."

    def connect(self) -> Tuple[bool, str]:
        if not self.is_configured():
            with self._lock:
                self._connected = False
                self._last_error = "ESP32 IP not configured."
            return False, self._last_error

        t0 = time.perf_counter()
        try:
            resp = self._session.get(f"{self.base_url}/status", timeout=self.timeout_sec)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 200:
                with self._lock:
                    self._connected = True
                    self._last_error = ""
                    self._last_latency_ms = round(latency_ms, 2)
                    self._last_seen_ts = time.time()
                return True, f"Connected to ESP32 at {self.base_url} ({latency_ms:.1f} ms)."
            err = f"ESP32 returned HTTP {resp.status_code}."
            with self._lock:
                self._connected = False
                self._last_error = err
            return False, err
        except requests.RequestException as exc:
            err = f"Failed to reach ESP32 at {self.base_url}: {exc}"
            with self._lock:
                self._connected = False
                self._last_error = err
            return False, err

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._last_error = "Disconnected by user."

    def send_motor_command(self, command: MotorCommand) -> CommandAck:
        if not self.is_configured():
            return CommandAck(
                command_id=command.command_id,
                acknowledged=False,
                status="DISCONNECTED",
                message="ESP32 IP not configured.",
                sequence=command.sequence,
            )

        t0 = time.perf_counter()
        try:
            resp = self._session.post(
                f"{self.base_url}/motor",
                json=command.to_payload(),
                timeout=self.timeout_sec,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                self._last_latency_ms = latency_ms
                self._last_seen_ts = time.time()
            if resp.status_code != 200:
                with self._lock:
                    self._last_error = f"Motor command HTTP {resp.status_code}"
                return CommandAck(
                    command_id=command.command_id,
                    acknowledged=False,
                    status="ERROR",
                    message=f"ESP32 returned HTTP {resp.status_code}: {resp.text[:160]}",
                    sequence=command.sequence,
                    latency_ms=latency_ms,
                )
            data = resp.json()
            ack = parse_ack_payload(data, command.command_id, latency_ms=latency_ms, simulation=False)
            with self._lock:
                self._connected = ack.acknowledged
                self._last_error = "" if ack.acknowledged else ack.message
            return ack
        except requests.Timeout:
            with self._lock:
                self._connected = False
                self._last_error = "ESP32 motor command timed out."
            return CommandAck(
                command_id=command.command_id,
                acknowledged=False,
                status="TIMEOUT",
                message="ESP32 motor command timed out.",
                sequence=command.sequence,
            )
        except Exception as exc:
            with self._lock:
                self._connected = False
                self._last_error = f"ESP32 communication error: {exc}"
            return CommandAck(
                command_id=command.command_id,
                acknowledged=False,
                status="ERROR",
                message=str(exc),
                sequence=command.sequence,
            )

    def read_ultrasonic(self) -> Tuple[Optional[float], Optional[str]]:
        if not self.is_configured():
            return None, "ESP32 IP not configured."
        t0 = time.perf_counter()
        try:
            resp = self._session.get(f"{self.base_url}/ultrasonic", timeout=self.timeout_sec)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                self._last_latency_ms = latency_ms
                self._last_seen_ts = time.time()
            if resp.status_code != 200:
                return None, f"Ultrasonic endpoint HTTP {resp.status_code}"
            data = resp.json()
            dist = data.get("distance_cm")
            if dist is None:
                return None, data.get("error", "No distance_cm field in ESP32 response.")
            with self._lock:
                self._connected = True
                self._last_error = ""
            return float(dist), None
        except requests.Timeout:
            with self._lock:
                self._connected = False
                self._last_error = "Ultrasonic request timeout."
            return None, "Ultrasonic request timeout."
        except Exception as exc:
            with self._lock:
                self._connected = False
                self._last_error = str(exc)
            return None, f"Ultrasonic read failed: {exc}"

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "transport": "WIFI_HTTP",
                "base_url": self.base_url,
                "configured": self.is_configured(),
                "connected": self._connected,
                "latency_ms": self._last_latency_ms,
                "last_seen_ts": self._last_seen_ts,
                "error": self._last_error,
            }
