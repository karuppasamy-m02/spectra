"""Environmental fog detection and visibility degradation analysis."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List

import cv2
import numpy as np

from vision.camera import is_valid_frame


class VisibilityAnalyzer:
    """Computes image quality metrics used for fog/haze classification."""

    @staticmethod
    def compute_metrics(frame: np.ndarray) -> Dict[str, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        contrast_std = float(np.std(gray))

        # Local contrast via Laplacian variance (normalized to manageable scale)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        local_contrast = float(np.clip(lap_var / 500.0, 0.0, 1.0))

        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / max(1.0, float(edges.size))

        # Approximate dark channel mean (higher in hazy/foggy frames)
        if frame.ndim == 3:
            min_channel = np.min(frame, axis=2)
        else:
            min_channel = gray
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dark_channel = cv2.erode(min_channel, kernel)
        dark_channel_mean = float(np.mean(dark_channel)) / 255.0

        brightness_mean = float(np.mean(gray)) / 255.0

        return {
            "contrast_score": round(float(np.clip(contrast_std / 64.0, 0.0, 1.0)), 4),
            "contrast_std": round(contrast_std, 2),
            "local_contrast_score": round(local_contrast, 4),
            "laplacian_var": round(lap_var, 2),
            "edge_density": round(edge_density, 4),
            "dark_channel_mean": round(dark_channel_mean, 4),
            "brightness_mean": round(brightness_mean, 4),
        }


class FogDetectionEngine:
    """Classifies visibility as CLEAR, MODERATE_FOG, HEAVY_FOG, or UNKNOWN."""

    def __init__(self, history_size: int = 100) -> None:
        self._analyzer = VisibilityAnalyzer()
        self._history: Deque[Dict[str, Any]] = deque(maxlen=history_size)
        self._lock = threading.Lock()
        self._last_result: Dict[str, Any] = {
            "timestamp": None,
            "classification": "UNKNOWN",
            "metrics": {},
            "processing_ms": None,
            "safety_note": "Use the original unenhanced frame for safety-critical checks.",
            "reason": "No frame analysed yet.",
        }

    def analyze(self, frame: np.ndarray) -> Dict[str, Any]:
        now = time.time()
        if not is_valid_frame(frame):
            res = {
                "timestamp": now,
                "classification": "UNKNOWN",
                "metrics": {},
                "processing_ms": None,
                "safety_note": "Use the original unenhanced frame for safety-critical checks.",
                "reason": "Invalid input frame.",
            }
            with self._lock:
                self._last_result = res
            return res

        t0 = time.perf_counter()
        metrics = self._analyzer.compute_metrics(frame)
        processing_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        contrast = metrics["contrast_score"]
        dark_mean = metrics["dark_channel_mean"]
        local_c = metrics["local_contrast_score"]
        edge_d = metrics["edge_density"]
        brightness = metrics["brightness_mean"]

        if brightness < 0.05:
            classification = "UNKNOWN"
            reason = "Frame is too dark to estimate fog reliably."
        elif (contrast < 0.25 and dark_mean > 0.55) or (contrast < 0.18 and edge_d < 0.02):
            classification = "HEAVY_FOG"
            reason = "Very low contrast and elevated dark-channel brightness indicate heavy fog/haze."
        elif (contrast < 0.45 and dark_mean > 0.35) or (local_c < 0.18 and dark_mean > 0.40):
            classification = "MODERATE_FOG"
            reason = "Moderately reduced contrast and elevated haze index detected."
        else:
            classification = "CLEAR"
            reason = "Contrast and local edge clarity appear normal."

        res = {
            "timestamp": now,
            "classification": classification,
            "metrics": metrics,
            "processing_ms": processing_ms,
            "safety_note": (
                "Image enhancement must never be treated as proof that an obstacle is absent. "
                "Original frame is retained for safety checks."
            ),
            "reason": reason,
        }
        with self._lock:
            self._last_result = res
            self._history.append(res)
        return res

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_result)

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)[-max(1, min(limit, 100)):]
