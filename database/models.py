"""SQLAlchemy ORM models for SPECTRA AI SQLite database."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SystemEvent(Base):
    __tablename__ = "system_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    category = Column(String(64), nullable=False, index=True)
    severity = Column(String(16), nullable=False, index=True)  # INFO, WARNING, ERROR, CRITICAL
    message = Column(Text, nullable=False)
    source = Column(String(64), nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)
    metadata_json = Column(Text, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "source": self.source,
            "simulation": self.simulation,
            "metadata_json": self.metadata_json,
        }


class DetectionRecord(Base):
    __tablename__ = "detection_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    label = Column(String(64), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)
    frame_id = Column(Integer, nullable=True)
    model_name = Column(String(128), nullable=True)
    inference_ms = Column(Float, nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "label": self.label,
            "confidence": self.confidence,
            "bbox": [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2],
            "frame_id": self.frame_id,
            "model_name": self.model_name,
            "inference_ms": self.inference_ms,
            "simulation": self.simulation,
        }


class TrafficLightRecord(Base):
    __tablename__ = "traffic_light_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    state = Column(String(16), nullable=False, index=True)  # RED, YELLOW, GREEN, UNKNOWN
    raw_state = Column(String(16), nullable=True)
    confidence = Column(Float, nullable=False)
    candidates_count = Column(Integer, default=0, nullable=False)
    confirmed_frames = Column(Integer, default=0, nullable=False)
    reason = Column(Text, nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "state": self.state,
            "raw_state": self.raw_state,
            "confidence": self.confidence,
            "candidates_count": self.candidates_count,
            "confirmed_frames": self.confirmed_frames,
            "reason": self.reason,
            "simulation": self.simulation,
        }


class ObstacleRecord(Base):
    __tablename__ = "obstacle_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    distance_cm = Column(Float, nullable=True)
    filtered_distance_cm = Column(Float, nullable=True)
    zone = Column(String(32), nullable=False, index=True)  # CRITICAL, WARNING, CAUTION, CLEAR, INVALID, TIMEOUT
    valid = Column(Boolean, nullable=False)
    source = Column(String(32), nullable=False)  # ESP32_HTTP, SERIAL, SIMULATOR
    reason = Column(Text, nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "distance_cm": self.distance_cm,
            "filtered_distance_cm": self.filtered_distance_cm,
            "zone": self.zone,
            "valid": self.valid,
            "source": self.source,
            "reason": self.reason,
            "simulation": self.simulation,
        }


class VisibilityRecord(Base):
    __tablename__ = "visibility_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    classification = Column(String(32), nullable=False, index=True)  # CLEAR, MODERATE_FOG, HEAVY_FOG, UNKNOWN
    contrast_score = Column(Float, nullable=False)
    local_contrast_score = Column(Float, nullable=False)
    edge_density = Column(Float, nullable=False)
    dark_channel_mean = Column(Float, nullable=True)
    enhancement_method = Column(String(64), nullable=True)
    processing_ms = Column(Float, nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "classification": self.classification,
            "contrast_score": self.contrast_score,
            "local_contrast_score": self.local_contrast_score,
            "edge_density": self.edge_density,
            "dark_channel_mean": self.dark_channel_mean,
            "enhancement_method": self.enhancement_method,
            "processing_ms": self.processing_ms,
            "simulation": self.simulation,
        }


class VehicleCommandRecord(Base):
    __tablename__ = "vehicle_commands"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    command_id = Column(String(64), nullable=False, index=True)
    direction = Column(String(16), nullable=False)  # FORWARD, BACKWARD, LEFT, RIGHT, STOP
    left_pwm = Column(Integer, nullable=False)
    right_pwm = Column(Integer, nullable=False)
    origin = Column(String(32), nullable=False)  # MANUAL, AUTONOMOUS, SAFETY, WATCHDOG, ESTOP
    acknowledged = Column(Boolean, default=False, nullable=False)
    status = Column(String(32), nullable=False)  # SENT, ACK, REJECTED, TIMEOUT, FAILED, SIMULATED
    reason = Column(Text, nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "command_id": self.command_id,
            "direction": self.direction,
            "left_pwm": self.left_pwm,
            "right_pwm": self.right_pwm,
            "origin": self.origin,
            "acknowledged": self.acknowledged,
            "status": self.status,
            "reason": self.reason,
            "simulation": self.simulation,
        }


class HardwareSession(Base):
    __tablename__ = "hardware_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    ended_at = Column(DateTime(timezone=True), nullable=True)
    component = Column(String(64), nullable=False, index=True)  # CAMERA, ESP32, SERIAL, ULTRASONIC, MOTOR
    endpoint = Column(String(256), nullable=True)
    status = Column(String(32), nullable=False)  # CONNECTED, DISCONNECTED, ERROR, SIMULATED
    details = Column(Text, nullable=True)
    simulation = Column(Boolean, default=False, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "component": self.component,
            "endpoint": self.endpoint,
            "status": self.status,
            "details": self.details,
            "simulation": self.simulation,
        }


class SystemSetting(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    key = Column(String(128), unique=True, nullable=False, index=True)
    value = Column(Text, nullable=False)
    description = Column(Text, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "key": self.key,
            "value": self.value,
            "description": self.description,
        }
