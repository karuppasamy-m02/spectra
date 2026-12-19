"""Central application runtime coordinating perception, safety, hardware, and storage."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import psutil

from autonomy.decision_engine import DecisionEngine, DecisionOutput
from autonomy.safety_manager import AutonomySafetyManager
from autonomy.state_manager import VehicleState, VehicleStateManager
from backend.config import SpectraConfig
from database.database import DatabaseManager
from database.repository import SpectraRepository
from hardware.esp32_client import ESP32WiFiClient
from hardware.motor_controller import L298NController, MotorCommandValidator, MotorSafetyManager
from hardware.protocol import CommandAck, MotorCommand
from hardware.serial_client import SerialESP32Client
from hardware.simulator import HardwareSimulator
from hardware.ultrasonic import UltrasonicSensorManager
from vision.camera import CameraManager
from vision.fog_detection import FogDetectionEngine
from vision.image_enhancement import ImageEnhancementEngine
from vision.lane_detection import LaneDetectionEngine
from vision.object_detection import ObjectDetectionEngine
from vision.obstacle_analysis import ObstacleAnalysisEngine
from vision.traffic_light import TrafficLightRecognizer

logger = logging.getLogger("spectra.runtime")


class SpectraRuntime:
    """Owns all live modules, background workers, and state for a SPECTRA AI backend instance."""

    def __init__(self, config: SpectraConfig, start_workers: bool = True) -> None:
        self.config = config
        self.started_at = time.time()

        # Database
        self.db = DatabaseManager(config.resolve_path(config.db_path))
        self.repo = SpectraRepository(self.db)

        # Hardware transports & simulator
        self.esp32_client = ESP32WiFiClient(
            base_url=config.esp32_base_url,
            timeout_sec=config.esp32_timeout_sec,
        )
        self.serial_client = SerialESP32Client(
            port=config.serial_port,
            baudrate=config.serial_baud,
            timeout_sec=config.esp32_timeout_sec,
        )
        self.simulator = HardwareSimulator(initial_distance_cm=85.0)
        self.active_transport: str = "WIFI_HTTP"  # WIFI_HTTP, USB_SERIAL, SIMULATOR
        if config.simulation_mode:
            self.simulator.enable()
            self.active_transport = "SIMULATOR"

        # Ultrasonic & Motor
        self.ultrasonic = UltrasonicSensorManager(
            critical_cm=config.obstacle_critical_cm,
            warning_cm=config.obstacle_warning_cm,
            caution_cm=config.obstacle_caution_cm,
            min_valid_cm=config.ultrasonic_min_cm,
            max_valid_cm=config.ultrasonic_max_cm,
            timeout_sec=config.sensor_timeout_sec,
        )
        self.motor_validator = MotorCommandValidator(max_pwm=config.max_pwm)
        self.motor_safety = MotorSafetyManager(
            command_timeout_sec=config.command_timeout_sec,
            require_arm=config.require_arm_for_motion,
        )
        self.motor = L298NController(
            transport_sender=self._dispatch_motor_command,
            is_connected_fn=self.is_motor_hardware_connected,
            validator=self.motor_validator,
            safety_manager=self.motor_safety,
            max_pwm=config.max_pwm,
        )

        # Vision pipeline
        self.camera = CameraManager(
            stream_url=config.camera_url,
            snapshot_url=config.camera_snapshot_url,
            target_fps=config.camera_fps_target,
            timeout_sec=config.camera_timeout_sec,
            reconnect_interval_sec=config.camera_reconnect_interval_sec,
            max_reconnect_attempts=config.camera_max_reconnect_attempts,
            snapshot_dir=config.resolve_path(config.snapshot_dir),
        )
        self.detector = ObjectDetectionEngine(
            model_path=str(config.resolve_path(config.model_path)),
            confidence=config.detection_confidence,
            imgsz=config.detection_imgsz,
            device=config.detection_device,
        )
        self.traffic_light = TrafficLightRecognizer(confirmation_frames=3)
        self.lane_detector = LaneDetectionEngine()
        self.fog_detector = FogDetectionEngine()
        self.enhancer = ImageEnhancementEngine()
        self.obstacle_analyzer = ObstacleAnalysisEngine()

        # Autonomy & state
        self.state_manager = VehicleStateManager(VehicleState.DISCONNECTED)
        self.autonomy_safety = AutonomySafetyManager()
        self.decision_engine = DecisionEngine()
        self._autonomous_enabled: bool = False
        self._last_decision: DecisionOutput = self.decision_engine.decide(
            emergency_stop_active=False,
            hardware_connected=False,
            ultrasonic=self.ultrasonic.get_latest().to_dict(),
            traffic_light=self.traffic_light.get_status(),
            visibility=self.fog_detector.get_status(),
            lane=self.lane_detector.get_status(),
            detections=[],
            autonomous_enabled=False,
        )

        # Enhancement preferences
        self._enhance_method: str = "clahe"
        self._enhance_gamma: float = 1.0
        self._enhance_wb: bool = False
        self._last_enhanced_jpeg: Optional[bytes] = None
        self._last_enhance_meta: Dict[str, Any] = {"method": "clahe", "processing_ms": None}
        self._last_lane_overlay_jpeg: Optional[bytes] = None
        self._last_annotated_jpeg: Optional[bytes] = None
        self._last_processed_frame_id: int = -1
        self._lock = threading.Lock()

        # Workers
        self._stop_event = threading.Event()
        self._perception_thread: Optional[threading.Thread] = None
        self._safety_thread: Optional[threading.Thread] = None

        self.repo.log_event(
            category="SYSTEM",
            severity="INFO",
            message="SPECTRA AI backend runtime initialized.",
            source="runtime",
            simulation=self.is_simulation_mode(),
        )

        if start_workers:
            self.start_workers()

    # --- Transport / Simulation Helpers ---
    def is_simulation_mode(self) -> bool:
        return self.active_transport == "SIMULATOR" and self.simulator.is_active()

    def is_motor_hardware_connected(self) -> bool:
        if self.active_transport == "SIMULATOR":
            return self.simulator.is_active()
        if self.active_transport == "USB_SERIAL":
            return self.serial_client.is_connected()
        return self.esp32_client.is_connected()

    def _dispatch_motor_command(self, command: MotorCommand) -> CommandAck:
        if self.active_transport == "SIMULATOR":
            return self.simulator.send_motor_command(command)
        if self.active_transport == "USB_SERIAL":
            return self.serial_client.send_motor_command(command)
        return self.esp32_client.send_motor_command(command)

    def start_workers(self) -> None:
        self._stop_event.clear()
        if self._perception_thread is None or not self._perception_thread.is_alive():
            self._perception_thread = threading.Thread(
                target=self._perception_loop,
                name="spectra-perception",
                daemon=True,
            )
            self._perception_thread.start()
        if self._safety_thread is None or not self._safety_thread.is_alive():
            self._safety_thread = threading.Thread(
                target=self._safety_loop,
                name="spectra-safety-watchdog",
                daemon=True,
            )
            self._safety_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self.motor.stop(origin="SHUTDOWN")
        except Exception:
            pass
        self.camera.disconnect()
        self.serial_client.disconnect()
        self.esp32_client.disconnect()
        for t in (self._perception_thread, self._safety_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
        self.repo.log_event("SYSTEM", "INFO", "SPECTRA AI backend shut down cleanly.", "runtime")
        self.db.close()

    # --- Background Loops ---
    def _safety_loop(self) -> None:
        """Fast loop polling ultrasonic and enforcing watchdog stops without waiting for YOLO."""
        while not self._stop_event.is_set():
            try:
                if self.active_transport == "SIMULATOR" and self.simulator.is_active():
                    dist = self.simulator.read_ultrasonic()
                    reading = self.ultrasonic.ingest_reading(
                        dist, source="SIMULATOR", simulation=True
                    )
                    if reading.valid and reading.zone == "CRITICAL":
                        self._handle_critical_obstacle(reading.raw_distance_cm, simulation=True)
                elif self.active_transport == "WIFI_HTTP" and self.esp32_client.is_connected():
                    dist, err = self.esp32_client.read_ultrasonic()
                    reading = self.ultrasonic.ingest_reading(
                        dist, source="ESP32_HTTP", simulation=False, error=err
                    )
                    if reading.valid and reading.zone == "CRITICAL":
                        self._handle_critical_obstacle(reading.raw_distance_cm, simulation=False)
                # Enforce command timeout watchdog
                if self.motor_safety.check_watchdog():
                    ack = self.motor.stop(origin="WATCHDOG")
                    self.repo.add_vehicle_command(
                        command_id=ack.command_id,
                        direction="STOP",
                        left_pwm=0,
                        right_pwm=0,
                        origin="WATCHDOG",
                        acknowledged=ack.acknowledged,
                        status=ack.status,
                        reason="Command timeout watchdog stop.",
                        simulation=ack.simulation,
                    )
                    self.repo.log_event(
                        "SAFETY",
                        "WARNING",
                        "Watchdog stopped motors due to command timeout.",
                        "watchdog",
                        simulation=ack.simulation,
                    )
            except Exception as exc:
                logger.exception("Safety loop error: %s", exc)
            self._stop_event.wait(timeout=0.15)

    def _handle_critical_obstacle(self, distance_cm: Optional[float], simulation: bool) -> None:
        if not self.motor_safety.is_emergency_stopped:
            msg = f"CRITICAL ultrasonic obstacle at {distance_cm} cm. Immediate STOP triggered."
            self.trigger_emergency_stop(msg, source="ultrasonic", simulation=simulation)

    def _perception_loop(self) -> None:
        """Runs CV modules once per captured frame at configurable processing FPS."""
        while not self._stop_event.is_set():
            min_interval = 1.0 / max(0.5, float(self.config.processing_fps))
            t0 = time.perf_counter()
            try:
                packet = self.camera.get_latest_packet()
                if packet is not None and packet.frame_id != self._last_processed_frame_id:
                    self.process_frame(packet.frame, frame_id=packet.frame_id)
                    self._last_processed_frame_id = packet.frame_id
                else:
                    self._refresh_decision()
            except Exception as exc:
                logger.exception("Perception loop error: %s", exc)
            elapsed = time.perf_counter() - t0
            if elapsed < min_interval:
                self._stop_event.wait(timeout=min_interval - elapsed)

    def process_frame(self, frame: np.ndarray, frame_id: Optional[int] = None) -> Dict[str, Any]:
        """Run all perception modules once on a single frame (also callable directly in tests)."""
        det_res = self.detector.detect(frame, frame_id=frame_id)
        detections = det_res.get("detections", [])

        tl_res = self.traffic_light.analyze(frame, detections=detections)
        lane_res, lane_overlay = self.lane_detector.detect(frame, draw_overlay=True)
        fog_res = self.fog_detector.analyze(frame)

        enhanced, enh_meta = self.enhancer.enhance(
            frame,
            method=self._enhance_method,
            gamma=self._enhance_gamma,
            white_balance=self._enhance_wb,
        )

        # Build annotated & overlay JPEGs for dashboard display
        annotated = self.detector.draw_detections(frame, detections)
        ok_a, buf_a = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        ok_e, buf_e = (
            cv2.imencode(".jpg", enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if enhanced is not None
            else (False, None)
        )
        ok_l, buf_l = (
            cv2.imencode(".jpg", lane_overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if lane_overlay is not None
            else (False, None)
        )

        with self._lock:
            self._last_annotated_jpeg = buf_a.tobytes() if ok_a else None
            self._last_enhanced_jpeg = buf_e.tobytes() if ok_e and buf_e is not None else None
            self._last_lane_overlay_jpeg = buf_l.tobytes() if ok_l and buf_l is not None else None
            self._last_enhance_meta = enh_meta

        # Persist non-frame metadata
        sim = self.is_simulation_mode()
        if detections:
            self.repo.add_detection_records(
                detections,
                frame_id=frame_id,
                model_name=self.config.model_path,
                inference_ms=det_res.get("inference_ms"),
                simulation=sim,
            )
        if fog_res.get("metrics"):
            m = fog_res["metrics"]
            self.repo.add_visibility_record(
                classification=fog_res["classification"],
                contrast_score=m["contrast_score"],
                local_contrast_score=m["local_contrast_score"],
                edge_density=m["edge_density"],
                dark_channel_mean=m.get("dark_channel_mean"),
                enhancement_method=enh_meta.get("method"),
                processing_ms=fog_res.get("processing_ms"),
                simulation=sim,
            )

        decision = self._refresh_decision()
        return {
            "detection": det_res,
            "traffic_light": tl_res,
            "lane": lane_res,
            "visibility": fog_res,
            "enhancement": enh_meta,
            "decision": decision.to_dict(),
        }

    def _refresh_decision(self) -> DecisionOutput:
        decision = self.decision_engine.decide(
            emergency_stop_active=self.motor_safety.is_emergency_stopped,
            hardware_connected=self.is_motor_hardware_connected(),
            ultrasonic=self.ultrasonic.get_latest().to_dict(),
            traffic_light=self.traffic_light.get_status(),
            visibility=self.fog_detector.get_status(),
            lane=self.lane_detector.get_status(),
            detections=self.detector.get_latest_results().get("detections", []),
            autonomous_enabled=self._autonomous_enabled,
        )
        with self._lock:
            self._last_decision = decision
        if self.motor_safety.is_emergency_stopped:
            self.state_manager.transition(VehicleState.EMERGENCY_STOP, decision.explanation, force=True)
        elif self._autonomous_enabled:
            try:
                self.state_manager.transition(VehicleState(decision.state), decision.explanation)
            except ValueError:
                pass
        return decision

    # --- Public Operations for API ---
    def trigger_emergency_stop(
        self,
        reason: str = "Manual emergency stop triggered.",
        source: str = "api",
        simulation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        sim = self.is_simulation_mode() if simulation is None else simulation
        self._autonomous_enabled = False
        self.motor_safety.trigger_emergency_stop(reason)
        self.state_manager.transition(VehicleState.EMERGENCY_STOP, reason, force=True)
        ack = self.motor.stop(origin="ESTOP")
        self.repo.add_vehicle_command(
            command_id=ack.command_id,
            direction="STOP",
            left_pwm=0,
            right_pwm=0,
            origin="ESTOP",
            acknowledged=ack.acknowledged,
            status=ack.status,
            reason=reason,
            simulation=sim,
        )
        self.repo.log_event("SAFETY", "CRITICAL", reason, source=source, simulation=sim)
        return {"emergency_stop": True, "reason": reason, "ack": ack.to_dict()}

    def reset_emergency_stop(self, confirmation: str) -> Tuple[bool, str]:
        ok, msg = self.autonomy_safety.validate_resume_after_estop(confirmation)
        if not ok:
            return False, msg
        self.motor_safety.reset_emergency_stop()
        target = (
            VehicleState.STOPPED
            if self.is_motor_hardware_connected()
            else VehicleState.DISCONNECTED
        )
        self.state_manager.transition(target, msg, force=True)
        self.repo.log_event("SAFETY", "INFO", msg, source="api", simulation=self.is_simulation_mode())
        return True, msg

    def set_mode(self, mode: str) -> Tuple[bool, str]:
        norm = (mode or "").strip().upper()
        if norm == "MANUAL":
            self._autonomous_enabled = False
            if not self.motor_safety.is_emergency_stopped:
                target = VehicleState.MANUAL if self.is_motor_hardware_connected() else VehicleState.DISCONNECTED
                self.state_manager.transition(target, "Switched to MANUAL mode.")
            self.repo.log_event("AUTONOMY", "INFO", "Switched to MANUAL mode.", "api", self.is_simulation_mode())
            return True, "Mode set to MANUAL."
        if norm == "AUTONOMOUS":
            u_latest = self.ultrasonic.get_latest()
            ok, msg = self.autonomy_safety.can_enable_autonomous(
                emergency_stopped=self.motor_safety.is_emergency_stopped,
                hardware_connected=self.is_motor_hardware_connected(),
                simulation_mode=self.is_simulation_mode(),
                ultrasonic_valid=u_latest.valid,
            )
            if not ok:
                return False, msg
            self._autonomous_enabled = True
            self.state_manager.transition(VehicleState.AUTONOMOUS, msg)
            self.repo.log_event("AUTONOMY", "INFO", msg, "api", self.is_simulation_mode())
            return True, msg
        return False, f"Invalid mode '{mode}'. Allowed: MANUAL, AUTONOMOUS."

    def execute_vehicle_command(
        self,
        direction: str,
        left_pwm: Optional[int] = None,
        right_pwm: Optional[int] = None,
        speed_pct: Optional[float] = None,
        origin: str = "MANUAL",
    ) -> Tuple[bool, Dict[str, Any]]:
        cmd, ack = self.motor.execute(
            direction=direction,
            left_pwm=left_pwm,
            right_pwm=right_pwm,
            speed_pct=speed_pct,
            origin=origin,
        )
        self.repo.add_vehicle_command(
            command_id=cmd.command_id,
            direction=cmd.direction,
            left_pwm=cmd.left_pwm,
            right_pwm=cmd.right_pwm,
            origin=origin,
            acknowledged=ack.acknowledged,
            status=ack.status,
            reason=ack.message,
            simulation=ack.simulation,
        )
        return ack.acknowledged, {"command": cmd.to_dict(), "ack": ack.to_dict()}

    def connect_hardware(
        self,
        transport: str = "WIFI_HTTP",
        esp32_base_url: Optional[str] = None,
        serial_port: Optional[str] = None,
        baudrate: Optional[int] = None,
    ) -> Tuple[bool, str]:
        t = (transport or "WIFI_HTTP").strip().upper()
        if t == "SIMULATOR":
            self.active_transport = "SIMULATOR"
            self.simulator.enable()
            self.config.update({"simulation_mode": True})
            self.ultrasonic.ingest_reading(
                self.simulator.read_ultrasonic(), source="SIMULATOR", simulation=True
            )
            self.state_manager.transition(
                VehicleState.STOPPED, "Connected to SIMULATION MODE hardware simulator."
            )
            self.repo.add_hardware_session("SIMULATOR", "local://simulator", "SIMULATED", simulation=True)
            self.repo.log_event(
                "HARDWARE",
                "WARNING",
                "SIMULATION MODE enabled. Telemetry is NOT real hardware.",
                "api",
                simulation=True,
            )
            return True, "SIMULATION MODE enabled. Outputs are simulated and clearly labelled."

        # Leaving simulator mode disables it explicitly.
        self.simulator.disable()
        self.config.update({"simulation_mode": False})

        if t == "USB_SERIAL":
            self.active_transport = "USB_SERIAL"
            ok, msg = self.serial_client.connect(port=serial_port, baudrate=baudrate)
            self.repo.add_hardware_session(
                "SERIAL",
                serial_port or self.serial_client.port,
                "CONNECTED" if ok else "ERROR",
                details=msg,
                simulation=False,
            )
            self.repo.log_event("HARDWARE", "INFO" if ok else "ERROR", msg, "api", False)
            if ok:
                self.state_manager.transition(VehicleState.STOPPED, msg)
            return ok, msg

        self.active_transport = "WIFI_HTTP"
        if esp32_base_url is not None:
            self.esp32_client.configure(esp32_base_url)
            self.config.update({"esp32_base_url": esp32_base_url})
        ok, msg = self.esp32_client.connect()
        self.repo.add_hardware_session(
            "ESP32",
            self.esp32_client.base_url,
            "CONNECTED" if ok else "ERROR",
            details=msg,
            simulation=False,
        )
        self.repo.log_event("HARDWARE", "INFO" if ok else "ERROR", msg, "api", False)
        if ok:
            self.state_manager.transition(VehicleState.STOPPED, msg)
        else:
            self.state_manager.transition(VehicleState.DISCONNECTED, msg)
        return ok, msg

    def disconnect_hardware(self) -> Dict[str, Any]:
        ack = self.motor.stop(origin="DISCONNECT")
        self.motor_safety.disarm("Hardware disconnected.")
        self._autonomous_enabled = False
        self.esp32_client.disconnect()
        self.serial_client.disconnect()
        self.simulator.disable()
        self.ultrasonic.reset()
        self.state_manager.transition(VehicleState.DISCONNECTED, "Hardware disconnected.")
        self.repo.log_event("HARDWARE", "INFO", "Hardware disconnected; safe stop issued.", "api")
        return {"connected": False, "stop_ack": ack.to_dict()}

    def get_frame_bytes(self, mode: str = "raw") -> Optional[bytes]:
        m = (mode or "raw").strip().lower()
        with self._lock:
            if m == "annotated" and self._last_annotated_jpeg is not None:
                return self._last_annotated_jpeg
            if m == "enhanced" and self._last_enhanced_jpeg is not None:
                return self._last_enhanced_jpeg
            if m == "lane" and self._last_lane_overlay_jpeg is not None:
                return self._last_lane_overlay_jpeg
        return self.camera.get_latest_jpeg()

    def set_enhancement(self, method: str, gamma: float = 1.0, white_balance: bool = False) -> Dict[str, Any]:
        self._enhance_method = (method or "clahe").strip().lower()
        self._enhance_gamma = max(0.2, min(4.0, float(gamma)))
        self._enhance_wb = bool(white_balance)
        packet = self.camera.get_latest_packet()
        if packet is not None:
            enhanced, meta = self.enhancer.enhance(
                packet.frame,
                method=self._enhance_method,
                gamma=self._enhance_gamma,
                white_balance=self._enhance_wb,
            )
            if enhanced is not None:
                ok, buf = cv2.imencode(".jpg", enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                with self._lock:
                    self._last_enhanced_jpeg = buf.tobytes() if ok else None
                    self._last_enhance_meta = meta
        return {
            "method": self._enhance_method,
            "gamma": self._enhance_gamma,
            "white_balance": self._enhance_wb,
            "meta": self._last_enhance_meta,
        }

    def get_vehicle_status(self) -> Dict[str, Any]:
        decision = self._refresh_decision()
        return {
            "state": self.state_manager.get_status(),
            "autonomous_enabled": self._autonomous_enabled,
            "simulation_mode": self.is_simulation_mode(),
            "hardware_connected": self.is_motor_hardware_connected(),
            "motor": self.motor.get_status(),
            "safety": self.motor_safety.get_status(),
            "decision": decision.to_dict(),
            "disclaimer": self.autonomy_safety.PROTOTYPE_DISCLAIMER,
        }

    def get_hardware_status(self) -> Dict[str, Any]:
        return {
            "active_transport": self.active_transport,
            "simulation_mode": self.is_simulation_mode(),
            "connected": self.is_motor_hardware_connected(),
            "status_label": (
                "SIMULATION MODE"
                if self.is_simulation_mode()
                else ("CONNECTED" if self.is_motor_hardware_connected() else "HARDWARE NOT CONNECTED")
            ),
            "esp32_wifi": self.esp32_client.get_status(),
            "usb_serial": self.serial_client.get_status(),
            "simulator": self.simulator.get_status(),
            "camera_connected": self.camera.is_connected(),
            "ultrasonic_connected": self.ultrasonic.get_status()["connected"],
        }

    def get_system_metrics(self) -> Dict[str, Any]:
        return {
            "uptime_sec": round(time.time() - self.started_at, 1),
            "cpu_percent": psutil.cpu_percent(interval=None),
            "memory_percent": psutil.virtual_memory().percent,
            "camera_fps": self.camera.health.measured_fps(),
            "camera_latency_ms": self.camera.health.avg_latency_ms(),
            "detection_inference_ms": self.detector.get_latest_results().get("inference_ms"),
            "processing_fps_target": self.config.processing_fps,
            "simulation_mode": self.is_simulation_mode(),
        }
