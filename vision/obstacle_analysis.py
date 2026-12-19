"""Obstacle fusion analysis combining ultrasonic readings and visual detections."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class ObstacleAnalysisEngine:
    """Fuses ultrasonic distance with vision status without faking bounding-box distance."""

    PRIORITY_CLASSES = {"person", "car", "bus", "truck", "motorcycle", "bicycle", "dog", "cat"}

    def analyze(
        self,
        ultrasonic: Dict[str, Any],
        detections: Optional[List[Dict[str, Any]]] = None,
        camera_connected: bool = False,
        vehicle_speed_pct: float = 0.0,
    ) -> Dict[str, Any]:
        zone = str(ultrasonic.get("zone", "DISCONNECTED")).upper()
        valid = bool(ultrasonic.get("valid", False))
        distance_cm = ultrasonic.get("filtered_distance_cm") or ultrasonic.get("raw_distance_cm")
        det_list = detections or []
        hazard_objects = [
            d for d in det_list
            if str(d.get("label", "")).lower() in self.PRIORITY_CLASSES
        ]

        immediate_stop = False
        action = "CLEAR"
        reasons: List[str] = []

        if zone == "CRITICAL" and valid:
            immediate_stop = True
            action = "EMERGENCY_STOP"
            reasons.append(f"Critical ultrasonic obstacle at {distance_cm} cm (immediate stop).")
        elif zone in {"TIMEOUT", "DISCONNECTED", "INVALID"}:
            immediate_stop = True
            action = "STOP"
            reasons.append(f"Ultrasonic sensor unavailable ({zone}).")
        elif zone == "WARNING":
            action = "SLOW_STOP"
            reasons.append(f"Ultrasonic warning zone at {distance_cm} cm.")
        elif zone == "CAUTION":
            action = "CAUTION"
            reasons.append(f"Ultrasonic caution zone at {distance_cm} cm.")
        else:
            reasons.append(f"Ultrasonic zone CLEAR ({distance_cm} cm).")

        if hazard_objects:
            labels = sorted({str(d.get("label", "object")) for d in hazard_objects})
            reasons.append(
                f"Visual detector sees {len(hazard_objects)} road-relevant object(s): {', '.join(labels)}. "
                "Exact metric distance is NOT estimated from uncalibrated bounding boxes."
            )
            if action == "CLEAR":
                action = "CAUTION"

        if not camera_connected:
            reasons.append("Camera disconnected; relying on ultrasonic sensor only.")

        return {
            "immediate_stop": immediate_stop,
            "recommended_action": action,
            "ultrasonic_zone": zone,
            "ultrasonic_valid": valid,
            "distance_cm": distance_cm,
            "hazard_object_count": len(hazard_objects),
            "camera_connected": bool(camera_connected),
            "vehicle_speed_pct": float(vehicle_speed_pct),
            "reasons": reasons,
            "calibration_note": "Bounding-box size is never converted to metric distance without camera calibration.",
        }
