"""Flask REST API routes for SPECTRA AI."""

from __future__ import annotations

from functools import wraps
from typing import Callable

from flask import Blueprint, Response, current_app, jsonify, request

from backend.services.runtime import SpectraRuntime


def _runtime() -> SpectraRuntime:
    return current_app.config["SPECTRA_RUNTIME"]


def _require_api_key(fn: Callable):
    """Enforce optional API key on motor-control endpoints when SPECTRA_API_KEY is set."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        expected = _runtime().config.api_key
        if expected:
            provided = request.headers.get("X-API-Key", "")
            if provided != expected:
                return jsonify({"ok": False, "error": "Unauthorized: invalid or missing X-API-Key."}), 401
        return fn(*args, **kwargs)

    return wrapper


def create_api_blueprint(name: str = "api", url_prefix: str = "/api") -> Blueprint:
    bp = Blueprint(name, __name__, url_prefix=url_prefix)

    # ---------------- Camera ----------------
    @bp.route("/camera/status", methods=["GET"])
    def camera_status():
        return jsonify({"ok": True, "camera": _runtime().camera.get_status()})

    @bp.route("/camera/frame", methods=["GET"])
    def camera_frame():
        mode = request.args.get("mode", "raw")
        jpeg = _runtime().get_frame_bytes(mode=mode)
        if jpeg is None:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "No real camera frame available. Connect ESP32-CAM OV3660 first.",
                        "camera_status": _runtime().camera.get_status()["status"],
                    }
                ),
                404,
            )
        return Response(jpeg, mimetype="image/jpeg")

    @bp.route("/camera/connect", methods=["POST"])
    def camera_connect():
        data = request.get_json(silent=True) or {}
        url = data.get("stream_url") or data.get("camera_url")
        if url is not None:
            _runtime().config.update({"camera_url": str(url)})
        ok, msg = _runtime().camera.connect(stream_url=url)
        _runtime().repo.add_hardware_session(
            "CAMERA", _runtime().camera.stream_url, "CONNECTED" if ok else "ERROR", msg
        )
        _runtime().repo.log_event("CAMERA", "INFO" if ok else "WARNING", msg, "api")
        return jsonify({"ok": ok, "message": msg, "camera": _runtime().camera.get_status()}), (
            200 if ok else 400
        )

    @bp.route("/camera/disconnect", methods=["POST"])
    def camera_disconnect():
        _runtime().camera.disconnect()
        _runtime().repo.log_event("CAMERA", "INFO", "Camera disconnected via API.", "api")
        return jsonify({"ok": True, "message": "Camera disconnected.", "camera": _runtime().camera.get_status()})

    @bp.route("/camera/snapshot", methods=["POST"])
    def camera_snapshot():
        ok, path_or_err = _runtime().camera.save_snapshot()
        if not ok:
            return jsonify({"ok": False, "error": path_or_err}), 404
        _runtime().repo.log_event("CAMERA", "INFO", f"Saved snapshot to {path_or_err}.", "api")
        return jsonify({"ok": True, "path": path_or_err})

    # ---------------- Detection ----------------
    @bp.route("/detection/status", methods=["GET"])
    def detection_status():
        return jsonify({"ok": True, "detection": _runtime().detector.get_status()})

    @bp.route("/detection/results", methods=["GET"])
    def detection_results():
        limit = request.args.get("limit", default=20, type=int)
        return jsonify(
            {
                "ok": True,
                "latest": _runtime().detector.get_latest_results(),
                "history": _runtime().repo.get_detections(limit=limit),
            }
        )

    @bp.route("/detection/config", methods=["POST"])
    def detection_config():
        data = request.get_json(silent=True) or {}
        try:
            status = _runtime().detector.configure(
                confidence=data.get("confidence"),
                imgsz=data.get("imgsz"),
                model_path=data.get("model_path"),
                device=data.get("device"),
            )
            cfg_updates = {}
            if "confidence" in data:
                cfg_updates["detection_confidence"] = data["confidence"]
            if "imgsz" in data:
                cfg_updates["detection_imgsz"] = data["imgsz"]
            if "model_path" in data:
                cfg_updates["model_path"] = data["model_path"]
            if "device" in data:
                cfg_updates["detection_device"] = data["device"]
            if cfg_updates:
                _runtime().config.update(cfg_updates)
            return jsonify({"ok": True, "detection": status})
        except (TypeError, ValueError) as exc:
            return jsonify({"ok": False, "error": f"Invalid detection config: {exc}"}), 400

    @bp.route("/detection/load", methods=["POST"])
    def detection_load():
        ok, msg = _runtime().detector.load_model()
        return jsonify({"ok": ok, "message": msg, "detection": _runtime().detector.get_status()}), (
            200 if ok else 400
        )

    # ---------------- Traffic ----------------
    @bp.route("/traffic/status", methods=["GET"])
    def traffic_status():
        return jsonify({"ok": True, "traffic": _runtime().traffic_light.get_status()})

    @bp.route("/traffic/history", methods=["GET"])
    def traffic_history():
        limit = request.args.get("limit", default=50, type=int)
        return jsonify({"ok": True, "history": _runtime().traffic_light.get_history(limit=limit)})

    # ---------------- Lane ----------------
    @bp.route("/lane/status", methods=["GET"])
    def lane_status():
        return jsonify({"ok": True, "lane": _runtime().lane_detector.get_status()})

    @bp.route("/lane/results", methods=["GET"])
    def lane_results():
        return jsonify({"ok": True, "results": _runtime().lane_detector.get_status()})

    # ---------------- Visibility ----------------
    @bp.route("/visibility/status", methods=["GET"])
    def visibility_status():
        return jsonify({"ok": True, "visibility": _runtime().fog_detector.get_status()})

    @bp.route("/visibility/results", methods=["GET"])
    def visibility_results():
        limit = request.args.get("limit", default=50, type=int)
        return jsonify(
            {
                "ok": True,
                "latest": _runtime().fog_detector.get_status(),
                "history": _runtime().fog_detector.get_history(limit=limit),
            }
        )

    @bp.route("/visibility/enhance", methods=["POST"])
    def visibility_enhance():
        data = request.get_json(silent=True) or {}
        try:
            res = _runtime().set_enhancement(
                method=data.get("method", "clahe"),
                gamma=float(data.get("gamma", 1.0)),
                white_balance=bool(data.get("white_balance", False)),
            )
            return jsonify({"ok": True, "enhancement": res})
        except (TypeError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # ---------------- Ultrasonic Sensors ----------------
    @bp.route("/sensors/distance", methods=["GET"])
    def sensors_distance():
        latest = _runtime().ultrasonic.get_latest().to_dict()
        fusion = _runtime().obstacle_analyzer.analyze(
            ultrasonic=latest,
            detections=_runtime().detector.get_latest_results().get("detections", []),
            camera_connected=_runtime().camera.is_connected(),
        )
        return jsonify({"ok": True, "reading": latest, "analysis": fusion})

    @bp.route("/sensors/status", methods=["GET"])
    def sensors_status():
        return jsonify(
            {
                "ok": True,
                "ultrasonic": _runtime().ultrasonic.get_status(),
                "history": _runtime().ultrasonic.get_history(limit=50),
            }
        )

    @bp.route("/sensors/simulate-distance", methods=["POST"])
    def sensors_simulate_distance():
        if not _runtime().is_simulation_mode():
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Enable SIMULATION MODE before setting simulated ultrasonic distance.",
                    }
                ),
                400,
            )
        data = request.get_json(silent=True) or {}
        if "distance_cm" not in data:
            return jsonify({"ok": False, "error": "Missing 'distance_cm' field."}), 400
        try:
            dist = float(data["distance_cm"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "distance_cm must be numeric."}), 400
        _runtime().simulator.set_distance_cm(dist)
        reading = _runtime().ultrasonic.ingest_reading(dist, source="SIMULATOR", simulation=True)
        return jsonify({"ok": True, "simulation": True, "reading": reading.to_dict()})

    # ---------------- Vehicle Control ----------------
    @bp.route("/vehicle/status", methods=["GET"])
    def vehicle_status():
        return jsonify({"ok": True, "vehicle": _runtime().get_vehicle_status()})

    @bp.route("/vehicle/arm", methods=["POST"])
    @_require_api_key
    def vehicle_arm():
        data = request.get_json(silent=True) or {}
        arm_flag = data.get("arm", True)
        if arm_flag:
            ok, msg = _runtime().motor_safety.arm()
            _runtime().repo.log_event("SAFETY", "INFO" if ok else "WARNING", msg, "api", _runtime().is_simulation_mode())
            return jsonify({"ok": ok, "message": msg, "safety": _runtime().motor_safety.get_status()}), (
                200 if ok else 409
            )
        msg = _runtime().motor_safety.disarm("Disarmed via API.")
        _runtime().motor.stop(origin="DISARM")
        _runtime().repo.log_event("SAFETY", "INFO", msg, "api", _runtime().is_simulation_mode())
        return jsonify({"ok": True, "message": msg, "safety": _runtime().motor_safety.get_status()})

    @bp.route("/vehicle/mode", methods=["POST"])
    @_require_api_key
    def vehicle_mode():
        data = request.get_json(silent=True) or {}
        mode = data.get("mode", "")
        ok, msg = _runtime().set_mode(mode)
        return jsonify({"ok": ok, "message": msg, "vehicle": _runtime().get_vehicle_status()}), (
            200 if ok else 400
        )

    @bp.route("/vehicle/command", methods=["POST"])
    @_require_api_key
    def vehicle_command():
        data = request.get_json(silent=True) or {}
        direction = data.get("direction")
        if not direction:
            return jsonify({"ok": False, "error": "Missing required 'direction' field."}), 400
        ok, result = _runtime().execute_vehicle_command(
            direction=str(direction),
            left_pwm=data.get("left_pwm"),
            right_pwm=data.get("right_pwm"),
            speed_pct=data.get("speed_pct"),
            origin=str(data.get("origin", "MANUAL")),
        )
        return jsonify({"ok": ok, **result}), (200 if ok else 400)

    @bp.route("/vehicle/emergency-stop", methods=["POST"])
    def vehicle_emergency_stop():
        data = request.get_json(silent=True) or {}
        reason = str(data.get("reason", "Manual emergency stop triggered via API."))
        res = _runtime().trigger_emergency_stop(reason=reason, source="api")
        return jsonify({"ok": True, **res})

    @bp.route("/vehicle/reset-estop", methods=["POST"])
    @_require_api_key
    def vehicle_reset_estop():
        data = request.get_json(silent=True) or {}
        confirmation = str(data.get("confirmation", ""))
        ok, msg = _runtime().reset_emergency_stop(confirmation)
        return jsonify({"ok": ok, "message": msg, "safety": _runtime().motor_safety.get_status()}), (
            200 if ok else 400
        )

    # ---------------- Hardware ----------------
    @bp.route("/hardware/status", methods=["GET"])
    def hardware_status():
        return jsonify({"ok": True, "hardware": _runtime().get_hardware_status()})

    @bp.route("/hardware/connect", methods=["POST"])
    def hardware_connect():
        data = request.get_json(silent=True) or {}
        ok, msg = _runtime().connect_hardware(
            transport=str(data.get("transport", "WIFI_HTTP")),
            esp32_base_url=data.get("esp32_base_url"),
            serial_port=data.get("serial_port"),
            baudrate=data.get("baudrate"),
        )
        return jsonify({"ok": ok, "message": msg, "hardware": _runtime().get_hardware_status()}), (
            200 if ok else 400
        )

    @bp.route("/hardware/disconnect", methods=["POST"])
    def hardware_disconnect():
        res = _runtime().disconnect_hardware()
        return jsonify({"ok": True, **res, "hardware": _runtime().get_hardware_status()})

    # ---------------- System ----------------
    @bp.route("/system/health", methods=["GET"])
    def system_health():
        return jsonify(
            {
                "ok": True,
                "service": "SPECTRA AI Backend",
                "api_version": "1.0.0",
                "simulation_mode": _runtime().is_simulation_mode(),
                "emergency_stop": _runtime().motor_safety.is_emergency_stopped,
                "hardware_connected": _runtime().is_motor_hardware_connected(),
                "camera_connected": _runtime().camera.is_connected(),
            }
        )

    @bp.route("/system/metrics", methods=["GET"])
    def system_metrics():
        return jsonify({"ok": True, "metrics": _runtime().get_system_metrics()})

    @bp.route("/system/logs", methods=["GET"])
    def system_logs():
        limit = request.args.get("limit", default=100, type=int)
        category = request.args.get("category")
        severity = request.args.get("severity")
        return jsonify(
            {
                "ok": True,
                "logs": _runtime().repo.get_events(limit=limit, category=category, severity=severity),
            }
        )

    @bp.route("/system/logs/export", methods=["GET"])
    def system_logs_export():
        table = request.args.get("table", default="system_events")
        try:
            csv_data = _runtime().repo.export_table_csv(table_name=table)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        return Response(
            csv_data,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={table}.csv"},
        )

    @bp.route("/system/config", methods=["GET", "POST"])
    def system_config():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            try:
                applied = _runtime().config.update(data)
                if any(k.startswith("obstacle_") or k == "sensor_timeout_sec" for k in applied):
                    _runtime().ultrasonic.update_thresholds(
                        critical_cm=_runtime().config.obstacle_critical_cm,
                        warning_cm=_runtime().config.obstacle_warning_cm,
                        caution_cm=_runtime().config.obstacle_caution_cm,
                        timeout_sec=_runtime().config.sensor_timeout_sec,
                    )
                if "camera_url" in applied or "camera_fps_target" in applied:
                    _runtime().camera.configure(
                        stream_url=_runtime().config.camera_url,
                        target_fps=_runtime().config.camera_fps_target,
                    )
                if "esp32_base_url" in applied:
                    _runtime().esp32_client.configure(_runtime().config.esp32_base_url)
                _runtime().repo.log_event("SYSTEM", "INFO", f"Updated config keys: {sorted(applied.keys())}", "api")
                return jsonify({"ok": True, "applied": applied, "config": _runtime().config.to_dict()})
            except (TypeError, ValueError) as exc:
                return jsonify({"ok": False, "error": f"Invalid config update: {exc}"}), 400
        return jsonify({"ok": True, "config": _runtime().config.to_dict()})

    return bp
