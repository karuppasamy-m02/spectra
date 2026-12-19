"""Optional USB Serial client for ESP32 development and debugging."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from hardware.protocol import CommandAck, MotorCommand, parse_ack_payload

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore

    SERIAL_AVAILABLE = True
except ImportError:
    serial = None
    SERIAL_AVAILABLE = False


class SerialESP32Client:
    """Line-delimited JSON serial transport for ESP32 (requires pyserial)."""

    def __init__(self, port: str = "", baudrate: int = 115200, timeout_sec: float = 1.0) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_sec = float(timeout_sec)
        self._conn = None
        self._lock = threading.Lock()
        self._last_error: str = (
            "pyserial is not installed." if not SERIAL_AVAILABLE else "Serial port not connected."
        )

    @staticmethod
    def list_ports() -> List[str]:
        if not SERIAL_AVAILABLE:
            return []
        try:
            return [p.device for p in serial.tools.list_ports.comports()]
        except Exception:
            return []

    def is_connected(self) -> bool:
        with self._lock:
            return bool(self._conn is not None and getattr(self._conn, "is_open", False))

    def connect(self, port: Optional[str] = None, baudrate: Optional[int] = None) -> Tuple[bool, str]:
        if not SERIAL_AVAILABLE:
            self._last_error = "pyserial is not installed. Run: pip install pyserial"
            return False, self._last_error

        target_port = (port if port is not None else self.port).strip()
        target_baud = int(baudrate if baudrate is not None else self.baudrate)
        if not target_port:
            self._last_error = "No serial port specified."
            return False, self._last_error

        with self._lock:
            self._close_locked()
            try:
                self._conn = serial.Serial(target_port, target_baud, timeout=self.timeout_sec)
                self.port = target_port
                self.baudrate = target_baud
                self._last_error = ""
                return True, f"Opened serial port {target_port} @ {target_baud} baud."
            except Exception as exc:
                self._conn = None
                self._last_error = f"Failed to open serial port {target_port}: {exc}"
                return False, self._last_error

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def disconnect(self) -> None:
        with self._lock:
            self._close_locked()
            self._last_error = "Disconnected by user."

    def send_motor_command(self, command: MotorCommand) -> CommandAck:
        if not self.is_connected():
            return CommandAck(
                command_id=command.command_id,
                acknowledged=False,
                status="DISCONNECTED",
                message=self._last_error or "Serial port not connected.",
                sequence=command.sequence,
            )
        t0 = time.perf_counter()
        with self._lock:
            try:
                assert self._conn is not None
                self._conn.write(command.to_json_line().encode("utf-8"))
                self._conn.flush()
                raw_line = self._conn.readline().decode("utf-8", errors="replace").strip()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if not raw_line:
                    return CommandAck(
                        command_id=command.command_id,
                        acknowledged=False,
                        status="TIMEOUT",
                        message="No serial acknowledgement received before timeout.",
                        sequence=command.sequence,
                        latency_ms=latency_ms,
                    )
                payload = json.loads(raw_line)
                return parse_ack_payload(payload, command.command_id, latency_ms=latency_ms)
            except Exception as exc:
                self._last_error = f"Serial error: {exc}"
                return CommandAck(
                    command_id=command.command_id,
                    acknowledged=False,
                    status="ERROR",
                    message=self._last_error,
                    sequence=command.sequence,
                )

    def get_status(self) -> Dict[str, Any]:
        return {
            "transport": "USB_SERIAL",
            "library_available": SERIAL_AVAILABLE,
            "port": self.port,
            "baudrate": self.baudrate,
            "connected": self.is_connected(),
            "available_ports": self.list_ports(),
            "error": self._last_error,
        }
