"""Central configuration management for SPECTRA AI."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_PLACEHOLDER_CAMERA_URL = "http://NOT_CONFIGURED/stream"
DEFAULT_PLACEHOLDER_ESP32_URL = "http://NOT_CONFIGURED"
CONFIG_OVERRIDE_FILE = BASE_DIR / "data" / "runtime_config.json"


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


@dataclass
class SpectraConfig:
    """Typed runtime configuration loaded from environment variables and optional JSON overrides."""

    # Server
    host: str = field(default_factory=lambda: os.getenv("SPECTRA_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("SPECTRA_PORT", 5000))
    debug: bool = field(default_factory=lambda: _env_bool("SPECTRA_DEBUG", False))
    api_key: str = field(default_factory=lambda: os.getenv("SPECTRA_API_KEY", ""))
    api_base_url: str = field(
        default_factory=lambda: os.getenv("SPECTRA_API_BASE_URL", "http://127.0.0.1:5000")
    )

    # Camera
    camera_url: str = field(
        default_factory=lambda: os.getenv("SPECTRA_CAMERA_URL", DEFAULT_PLACEHOLDER_CAMERA_URL)
    )
    camera_snapshot_url: str = field(
        default_factory=lambda: os.getenv(
            "SPECTRA_CAMERA_SNAPSHOT_URL", "http://NOT_CONFIGURED/capture"
        )
    )
    camera_fps_target: float = field(
        default_factory=lambda: _env_float("SPECTRA_CAMERA_FPS_TARGET", 10.0)
    )
    camera_timeout_sec: float = field(
        default_factory=lambda: _env_float("SPECTRA_CAMERA_TIMEOUT_SEC", 3.0)
    )
    camera_reconnect_interval_sec: float = field(
        default_factory=lambda: _env_float("SPECTRA_CAMERA_RECONNECT_INTERVAL_SEC", 2.0)
    )
    camera_max_reconnect_attempts: int = field(
        default_factory=lambda: _env_int("SPECTRA_CAMERA_MAX_RECONNECT_ATTEMPTS", 0)
    )

    # Hardware / ESP32
    esp32_base_url: str = field(
        default_factory=lambda: os.getenv("SPECTRA_ESP32_BASE_URL", DEFAULT_PLACEHOLDER_ESP32_URL)
    )
    esp32_timeout_sec: float = field(
        default_factory=lambda: _env_float("SPECTRA_ESP32_TIMEOUT_SEC", 1.5)
    )
    serial_port: str = field(default_factory=lambda: os.getenv("SPECTRA_SERIAL_PORT", ""))
    serial_baud: int = field(default_factory=lambda: _env_int("SPECTRA_SERIAL_BAUD", 115200))
    simulation_mode: bool = field(
        default_factory=lambda: _env_bool("SPECTRA_SIMULATION_MODE", False)
    )

    # Detection
    model_path: str = field(
        default_factory=lambda: os.getenv("SPECTRA_MODEL_PATH", "models/yolov8n.pt")
    )
    detection_confidence: float = field(
        default_factory=lambda: _env_float("SPECTRA_DETECTION_CONFIDENCE", 0.35)
    )
    detection_imgsz: int = field(
        default_factory=lambda: _env_int("SPECTRA_DETECTION_IMGSZ", 640)
    )
    detection_device: str = field(
        default_factory=lambda: os.getenv("SPECTRA_DETECTION_DEVICE", "cpu")
    )

    # Obstacle Thresholds (initial prototype settings)
    obstacle_critical_cm: float = field(
        default_factory=lambda: _env_float("SPECTRA_OBSTACLE_CRITICAL_CM", 15.0)
    )
    obstacle_warning_cm: float = field(
        default_factory=lambda: _env_float("SPECTRA_OBSTACLE_WARNING_CM", 30.0)
    )
    obstacle_caution_cm: float = field(
        default_factory=lambda: _env_float("SPECTRA_OBSTACLE_CAUTION_CM", 50.0)
    )
    ultrasonic_min_cm: float = field(
        default_factory=lambda: _env_float("SPECTRA_ULTRASONIC_MIN_CM", 2.0)
    )
    ultrasonic_max_cm: float = field(
        default_factory=lambda: _env_float("SPECTRA_ULTRASONIC_MAX_CM", 400.0)
    )
    sensor_timeout_sec: float = field(
        default_factory=lambda: _env_float("SPECTRA_SENSOR_TIMEOUT_SEC", 1.5)
    )

    # Safety & Motors
    command_timeout_sec: float = field(
        default_factory=lambda: _env_float("SPECTRA_COMMAND_TIMEOUT_SEC", 1.0)
    )
    max_pwm: int = field(default_factory=lambda: _env_int("SPECTRA_MAX_PWM", 255))
    default_speed_pct: int = field(
        default_factory=lambda: _env_int("SPECTRA_DEFAULT_SPEED_PCT", 50)
    )
    require_arm_for_motion: bool = field(
        default_factory=lambda: _env_bool("SPECTRA_REQUIRE_ARM_FOR_MOTION", True)
    )

    # Storage & Logging
    db_path: str = field(
        default_factory=lambda: os.getenv("SPECTRA_DB_PATH", "data/spectra_ai.db")
    )
    snapshot_dir: str = field(
        default_factory=lambda: os.getenv("SPECTRA_SNAPSHOT_DIR", "data/snapshots")
    )
    log_dir: str = field(default_factory=lambda: os.getenv("SPECTRA_LOG_DIR", "logs"))
    log_level: str = field(default_factory=lambda: os.getenv("SPECTRA_LOG_LEVEL", "INFO"))
    log_retention_days: int = field(
        default_factory=lambda: _env_int("SPECTRA_LOG_RETENTION_DAYS", 30)
    )

    # Processing
    processing_fps: float = field(
        default_factory=lambda: _env_float("SPECTRA_PROCESSING_FPS", 5.0)
    )

    def resolve_path(self, relative_or_abs: str) -> Path:
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return BASE_DIR / p

    def to_dict(self, redact_secrets: bool = True) -> Dict[str, Any]:
        data = asdict(self)
        if redact_secrets and data.get("api_key"):
            data["api_key"] = "***REDACTED***"
        return data

    def is_camera_configured(self) -> bool:
        url = (self.camera_url or "").strip()
        return bool(url) and "NOT_CONFIGURED" not in url.upper()

    def is_esp32_configured(self) -> bool:
        url = (self.esp32_base_url or "").strip()
        return bool(url) and "NOT_CONFIGURED" not in url.upper()

    def update(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        applied: Dict[str, Any] = {}
        allowed = set(asdict(self).keys()) - {"api_key"}
        for key, value in updates.items():
            if key not in allowed:
                continue
            current = getattr(self, key)
            if isinstance(current, bool):
                if isinstance(value, str):
                    value = value.strip().lower() in {"1", "true", "yes", "on"}
                else:
                    value = bool(value)
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, str):
                value = str(value).strip()
            setattr(self, key, value)
            applied[key] = value
        self.save_overrides()
        return applied

    def save_overrides(self) -> None:
        CONFIG_OVERRIDE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_OVERRIDE_FILE.write_text(
            json.dumps(self.to_dict(redact_secrets=True), indent=2),
            encoding="utf-8",
        )

    def load_overrides(self) -> None:
        if not CONFIG_OVERRIDE_FILE.exists():
            return
        try:
            data = json.loads(CONFIG_OVERRIDE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                allowed = set(asdict(self).keys()) - {"api_key"}
                for key, value in data.items():
                    if key in allowed and value is not None:
                        setattr(self, key, value)
        except Exception:
            # Never crash startup because of a malformed override file.
            pass


def load_config(load_runtime_overrides: bool = True) -> SpectraConfig:
    cfg = SpectraConfig()
    if load_runtime_overrides:
        cfg.load_overrides()
    cfg.resolve_path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    cfg.resolve_path(cfg.snapshot_dir).mkdir(parents=True, exist_ok=True)
    cfg.resolve_path(cfg.db_path).parent.mkdir(parents=True, exist_ok=True)
    return cfg
