"""Repository providing CRUD, retention pruning, and CSV export over SQLite."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Type

from sqlalchemy import desc

from database.database import DatabaseManager
from database.models import (
    Base,
    DetectionRecord,
    HardwareSession,
    ObstacleRecord,
    SystemEvent,
    SystemSetting,
    TrafficLightRecord,
    VehicleCommandRecord,
    VisibilityRecord,
)

EXPORTABLE_TABLES: Dict[str, Type[Base]] = {
    "system_events": SystemEvent,
    "detection_records": DetectionRecord,
    "traffic_light_records": TrafficLightRecord,
    "obstacle_records": ObstacleRecord,
    "visibility_records": VisibilityRecord,
    "vehicle_commands": VehicleCommandRecord,
    "hardware_sessions": HardwareSession,
    "system_settings": SystemSetting,
}


class SpectraRepository:
    """High-level persistence API used by backend services and tests."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    # --- System Events ---
    def log_event(
        self,
        category: str,
        severity: str,
        message: str,
        source: str = "system",
        simulation: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self.db.session() as session:
            record = SystemEvent(
                category=category.upper(),
                severity=severity.upper(),
                message=message,
                source=source,
                simulation=simulation,
                metadata_json=json.dumps(metadata) if metadata else None,
            )
            session.add(record)
            session.flush()
            return record.to_dict()

    def get_events(
        self,
        limit: int = 100,
        category: Optional[str] = None,
        severity: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            query = session.query(SystemEvent)
            if category:
                query = query.filter(SystemEvent.category == category.upper())
            if severity:
                query = query.filter(SystemEvent.severity == severity.upper())
            rows = query.order_by(desc(SystemEvent.timestamp)).limit(max(1, min(limit, 1000))).all()
            return [r.to_dict() for r in rows]

    # --- Detection Records ---
    def add_detection_records(
        self,
        detections: List[Dict[str, Any]],
        frame_id: Optional[int] = None,
        model_name: Optional[str] = None,
        inference_ms: Optional[float] = None,
        simulation: bool = False,
    ) -> int:
        if not detections:
            return 0
        with self.db.session() as session:
            for det in detections:
                bbox = det.get("bbox", [0.0, 0.0, 0.0, 0.0])
                session.add(
                    DetectionRecord(
                        label=str(det.get("label", "unknown")),
                        confidence=float(det.get("confidence", 0.0)),
                        bbox_x1=float(bbox[0]),
                        bbox_y1=float(bbox[1]),
                        bbox_x2=float(bbox[2]),
                        bbox_y2=float(bbox[3]),
                        frame_id=frame_id,
                        model_name=model_name,
                        inference_ms=inference_ms,
                        simulation=simulation,
                    )
                )
        return len(detections)

    def get_detections(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = (
                session.query(DetectionRecord)
                .order_by(desc(DetectionRecord.timestamp))
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [r.to_dict() for r in rows]

    # --- Traffic Light Records ---
    def add_traffic_light_record(
        self,
        state: str,
        confidence: float,
        raw_state: Optional[str] = None,
        candidates_count: int = 0,
        confirmed_frames: int = 0,
        reason: Optional[str] = None,
        simulation: bool = False,
    ) -> Dict[str, Any]:
        with self.db.session() as session:
            rec = TrafficLightRecord(
                state=state.upper(),
                raw_state=raw_state.upper() if raw_state else None,
                confidence=float(confidence),
                candidates_count=int(candidates_count),
                confirmed_frames=int(confirmed_frames),
                reason=reason,
                simulation=simulation,
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def get_traffic_light_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = (
                session.query(TrafficLightRecord)
                .order_by(desc(TrafficLightRecord.timestamp))
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [r.to_dict() for r in rows]

    # --- Obstacle Records ---
    def add_obstacle_record(
        self,
        distance_cm: Optional[float],
        filtered_distance_cm: Optional[float],
        zone: str,
        valid: bool,
        source: str,
        reason: Optional[str] = None,
        simulation: bool = False,
    ) -> Dict[str, Any]:
        with self.db.session() as session:
            rec = ObstacleRecord(
                distance_cm=distance_cm,
                filtered_distance_cm=filtered_distance_cm,
                zone=zone.upper(),
                valid=bool(valid),
                source=source,
                reason=reason,
                simulation=simulation,
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def get_obstacle_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = (
                session.query(ObstacleRecord)
                .order_by(desc(ObstacleRecord.timestamp))
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [r.to_dict() for r in rows]

    # --- Visibility Records ---
    def add_visibility_record(
        self,
        classification: str,
        contrast_score: float,
        local_contrast_score: float,
        edge_density: float,
        dark_channel_mean: Optional[float] = None,
        enhancement_method: Optional[str] = None,
        processing_ms: Optional[float] = None,
        simulation: bool = False,
    ) -> Dict[str, Any]:
        with self.db.session() as session:
            rec = VisibilityRecord(
                classification=classification.upper(),
                contrast_score=float(contrast_score),
                local_contrast_score=float(local_contrast_score),
                edge_density=float(edge_density),
                dark_channel_mean=dark_channel_mean,
                enhancement_method=enhancement_method,
                processing_ms=processing_ms,
                simulation=simulation,
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def get_visibility_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = (
                session.query(VisibilityRecord)
                .order_by(desc(VisibilityRecord.timestamp))
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [r.to_dict() for r in rows]

    # --- Vehicle Commands ---
    def add_vehicle_command(
        self,
        command_id: str,
        direction: str,
        left_pwm: int,
        right_pwm: int,
        origin: str,
        acknowledged: bool,
        status: str,
        reason: Optional[str] = None,
        simulation: bool = False,
    ) -> Dict[str, Any]:
        with self.db.session() as session:
            rec = VehicleCommandRecord(
                command_id=command_id,
                direction=direction.upper(),
                left_pwm=int(left_pwm),
                right_pwm=int(right_pwm),
                origin=origin.upper(),
                acknowledged=bool(acknowledged),
                status=status.upper(),
                reason=reason,
                simulation=simulation,
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def get_vehicle_commands(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = (
                session.query(VehicleCommandRecord)
                .order_by(desc(VehicleCommandRecord.timestamp))
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [r.to_dict() for r in rows]

    # --- Hardware Sessions ---
    def add_hardware_session(
        self,
        component: str,
        endpoint: Optional[str],
        status: str,
        details: Optional[str] = None,
        simulation: bool = False,
    ) -> Dict[str, Any]:
        with self.db.session() as session:
            rec = HardwareSession(
                component=component.upper(),
                endpoint=endpoint,
                status=status.upper(),
                details=details,
                simulation=simulation,
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def get_hardware_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = (
                session.query(HardwareSession)
                .order_by(desc(HardwareSession.timestamp))
                .limit(max(1, min(limit, 500)))
                .all()
            )
            return [r.to_dict() for r in rows]

    # --- System Settings ---
    def set_setting(self, key: str, value: Any, description: Optional[str] = None) -> Dict[str, Any]:
        encoded = json.dumps(value) if not isinstance(value, str) else value
        with self.db.session() as session:
            rec = session.query(SystemSetting).filter(SystemSetting.key == key).one_or_none()
            if rec is None:
                rec = SystemSetting(key=key, value=encoded, description=description)
                session.add(rec)
            else:
                rec.value = encoded
                if description is not None:
                    rec.description = description
            session.flush()
            return rec.to_dict()

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.db.session() as session:
            rec = session.query(SystemSetting).filter(SystemSetting.key == key).one_or_none()
            return rec.value if rec is not None else default

    def get_all_settings(self) -> List[Dict[str, Any]]:
        with self.db.session() as session:
            rows = session.query(SystemSetting).order_by(SystemSetting.key).all()
            return [r.to_dict() for r in rows]

    # --- Retention & CSV Export ---
    def prune_old_records(self, retention_days: int) -> Dict[str, int]:
        if retention_days <= 0:
            return {}
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        deleted: Dict[str, int] = {}
        with self.db.session() as session:
            for name, model in EXPORTABLE_TABLES.items():
                if name == "system_settings":
                    continue
                count = session.query(model).filter(model.timestamp < cutoff).delete(synchronize_session=False)
                deleted[name] = int(count)
        return deleted

    def export_table_csv(self, table_name: str, limit: int = 5000) -> str:
        model = EXPORTABLE_TABLES.get(table_name)
        if model is None:
            raise ValueError(f"Unknown table '{table_name}'. Allowed: {sorted(EXPORTABLE_TABLES.keys())}")
        with self.db.session() as session:
            rows = (
                session.query(model)
                .order_by(desc(model.timestamp))
                .limit(max(1, min(limit, 50000)))
                .all()
            )
            dicts = [r.to_dict() for r in rows]
        output = io.StringIO()
        if not dicts:
            columns = [c.name for c in model.__table__.columns]
            writer = csv.writer(output)
            writer.writerow(columns)
            return output.getvalue()
        writer = csv.DictWriter(output, fieldnames=list(dicts[0].keys()))
        writer.writeheader()
        for row in dicts:
            flat = {
                k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                for k, v in row.items()
            }
            writer.writerow(flat)
        return output.getvalue()
