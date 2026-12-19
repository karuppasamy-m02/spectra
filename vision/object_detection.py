"""Real-time object detection pipeline backed by Ultralytics YOLO.

Never generates fake bounding boxes when the model is unavailable.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision.camera import is_valid_frame

try:
    from ultralytics import YOLO  # type: ignore

    ULTRALYTICS_AVAILABLE = True
except ImportError:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False


class YOLOModelManager:
    """Handles lazy/safe loading of a pretrained YOLO model with CPU/GPU support."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self._loaded: bool = False
        self._status: str = "NOT_LOADED"
        self._error: str = ""
        self._class_names: Dict[int, str] = {}

    def load(self, model_path: Optional[str] = None, device: Optional[str] = None) -> Tuple[bool, str]:
        with self._lock:
            if model_path is not None:
                self.model_path = model_path.strip()
            if device is not None:
                self.device = device.strip()

            if not ULTRALYTICS_AVAILABLE:
                self._model = None
                self._loaded = False
                self._status = "UNAVAILABLE"
                self._error = "ultralytics package is not installed. Run: pip install ultralytics"
                return False, self._error

            path = Path(self.model_path)
            if not path.exists():
                self._model = None
                self._loaded = False
                self._status = "MODEL_NOT_FOUND"
                self._error = (
                    f"Model weights not found at '{self.model_path}'. "
                    "See models/README.md for the download procedure."
                )
                return False, self._error

            try:
                model = YOLO(str(path))
                self._model = model
                self._loaded = True
                self._status = "LOADED"
                self._error = ""
                names = getattr(model, "names", {})
                self._class_names = dict(names) if isinstance(names, dict) else {}
                return True, f"Loaded YOLO model '{self.model_path}' on device '{self.device}'."
            except Exception as exc:
                self._model = None
                self._loaded = False
                self._status = "LOAD_ERROR"
                self._error = f"Failed to load YOLO model: {exc}"
                return False, self._error

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded and self._model is not None

    @property
    def model(self):
        with self._lock:
            return self._model

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ultralytics_installed": ULTRALYTICS_AVAILABLE,
                "loaded": self._loaded,
                "status": self._status,
                "model_path": self.model_path,
                "device": self.device,
                "classes_count": len(self._class_names),
                "error": self._error,
            }


class DetectionTracker:
    """Simple centroid-based frame-to-frame tracker assigning transient track IDs."""

    def __init__(self, max_distance_px: float = 80.0) -> None:
        self.max_distance_px = float(max_distance_px)
        self._next_id: int = 1
        self._prev_tracks: Dict[int, Tuple[float, float, str]] = {}

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        new_tracks: Dict[int, Tuple[float, float, str]] = {}
        used_prev: set[int] = set()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            label = det["label"]

            best_id = None
            best_dist = self.max_distance_px
            for tid, (px, py, plabel) in self._prev_tracks.items():
                if tid in used_prev or plabel != label:
                    continue
                dist = float(np.hypot(cx - px, cy - py))
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            else:
                used_prev.add(best_id)

            det["track_id"] = best_id
            new_tracks[best_id] = (cx, cy, label)

        self._prev_tracks = new_tracks
        return detections


class DetectionHistory:
    """Bounded in-memory history of detection batches."""

    def __init__(self, maxlen: int = 200) -> None:
        self._items: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, result: Dict[str, Any]) -> None:
        with self._lock:
            self._items.append(result)

    def get_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._items)[-max(1, min(limit, 200)):]


class ObjectDetectionEngine:
    """Coordinates YOLO inference, tracking, overlay rendering, and history."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence: float = 0.35,
        imgsz: int = 640,
        device: str = "cpu",
    ) -> None:
        self.model_manager = YOLOModelManager(model_path=model_path, device=device)
        self.tracker = DetectionTracker()
        self.history = DetectionHistory()
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)
        self._lock = threading.Lock()
        self._last_result: Dict[str, Any] = {
            "timestamp": None,
            "frame_id": None,
            "model_loaded": False,
            "model_status": "NOT_LOADED",
            "detections": [],
            "counts": {},
            "inference_ms": None,
            "error": "Model not loaded.",
        }

    def configure(
        self,
        confidence: Optional[float] = None,
        imgsz: Optional[int] = None,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        if confidence is not None:
            self.confidence = max(0.05, min(0.99, float(confidence)))
        if imgsz is not None:
            self.imgsz = max(160, min(1280, int(imgsz)))
        if model_path is not None or device is not None:
            self.model_manager.load(model_path=model_path, device=device)
        return self.get_status()

    def load_model(self) -> Tuple[bool, str]:
        return self.model_manager.load()

    def detect(self, frame: np.ndarray, frame_id: Optional[int] = None) -> Dict[str, Any]:
        now = time.time()
        if not is_valid_frame(frame):
            res = {
                "timestamp": now,
                "frame_id": frame_id,
                "model_loaded": self.model_manager.is_loaded,
                "model_status": self.model_manager.get_status()["status"],
                "detections": [],
                "counts": {},
                "inference_ms": None,
                "error": "Invalid input frame.",
            }
            with self._lock:
                self._last_result = res
            return res

        if not self.model_manager.is_loaded:
            mstat = self.model_manager.get_status()
            res = {
                "timestamp": now,
                "frame_id": frame_id,
                "model_loaded": False,
                "model_status": mstat["status"],
                "detections": [],
                "counts": {},
                "inference_ms": None,
                "error": mstat["error"] or "YOLO model not loaded.",
            }
            with self._lock:
                self._last_result = res
            return res

        model = self.model_manager.model
        t0 = time.perf_counter()
        try:
            preds = model.predict(
                source=frame,
                conf=self.confidence,
                imgsz=self.imgsz,
                device=self.model_manager.device,
                verbose=False,
            )
            inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            detections: List[Dict[str, Any]] = []
            if preds:
                pred = preds[0]
                names = getattr(pred, "names", {})
                boxes = getattr(pred, "boxes", None)
                if boxes is not None:
                    for box in boxes:
                        xyxy = box.xyxy[0].tolist()
                        conf = float(box.conf[0].item())
                        cls_id = int(box.cls[0].item())
                        label = str(names.get(cls_id, cls_id))
                        detections.append(
                            {
                                "label": label,
                                "class_id": cls_id,
                                "confidence": round(conf, 4),
                                "bbox": [round(float(v), 1) for v in xyxy],
                                "timestamp": now,
                            }
                        )
            detections = self.tracker.update(detections)
            counts = dict(Counter(d["label"] for d in detections))
            res = {
                "timestamp": now,
                "frame_id": frame_id,
                "model_loaded": True,
                "model_status": "LOADED",
                "detections": detections,
                "counts": counts,
                "inference_ms": inference_ms,
                "error": "",
            }
            with self._lock:
                self._last_result = res
            self.history.add(res)
            return res
        except Exception as exc:
            res = {
                "timestamp": now,
                "frame_id": frame_id,
                "model_loaded": self.model_manager.is_loaded,
                "model_status": "INFERENCE_ERROR",
                "detections": [],
                "counts": {},
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": f"YOLO inference failed: {exc}",
            }
            with self._lock:
                self._last_result = res
            return res

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        canvas = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            label = det.get("label", "obj")
            conf = det.get("confidence", 0.0)
            tid = det.get("track_id")
            text = f"{label} {conf:.2f}" if tid is None else f"{label} #{tid} {conf:.2f}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 229, 0), 2)
            cv2.putText(
                canvas,
                text,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 229, 0),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def get_latest_results(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_result)

    def get_status(self) -> Dict[str, Any]:
        return {
            "model": self.model_manager.get_status(),
            "confidence_threshold": self.confidence,
            "imgsz": self.imgsz,
            "latest_counts": self._last_result.get("counts", {}),
            "latest_inference_ms": self._last_result.get("inference_ms"),
        }
