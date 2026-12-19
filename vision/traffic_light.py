"""Traffic light recognition using ROI extraction, HSV colour analysis, and temporal confirmation."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision.camera import is_valid_frame

TRAFFIC_STATES = ("RED", "YELLOW", "GREEN", "UNKNOWN")


class TrafficLightRecognizer:
    """Dedicated traffic-light state classifier with multi-frame confirmation."""

    def __init__(
        self,
        confirmation_frames: int = 3,
        min_active_ratio: float = 0.04,
        min_pixel_count: int = 12,
    ) -> None:
        self.confirmation_frames = max(1, int(confirmation_frames))
        self.min_active_ratio = float(min_active_ratio)
        self.min_pixel_count = int(min_pixel_count)
        self._window: Deque[str] = deque(maxlen=self.confirmation_frames)
        self._history: Deque[Dict[str, Any]] = deque(maxlen=200)
        self._confirmed_state: str = "UNKNOWN"
        self._lock = threading.Lock()
        self._last_result: Dict[str, Any] = {
            "timestamp": None,
            "state": "UNKNOWN",
            "raw_state": "UNKNOWN",
            "confidence": 0.0,
            "candidates_count": 0,
            "confirmed_frames": 0,
            "decision_rule": "UNKNOWN: Do not assume green.",
            "reason": "No frame analysed yet.",
        }

    @staticmethod
    def _decision_rule(state: str) -> str:
        rules = {
            "RED": "RED: Stop immediately.",
            "YELLOW": "YELLOW: Stop safely if safe to do so.",
            "GREEN": "GREEN: Permit movement only if all other safety checks pass.",
            "UNKNOWN": "UNKNOWN: Do not assume green.",
        }
        return rules.get(state, rules["UNKNOWN"])

    def classify_roi(self, roi_bgr: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Classify a single cropped traffic-light ROI using HSV colour ratios."""
        if not is_valid_frame(roi_bgr):
            return "UNKNOWN", 0.0, {"RED": 0.0, "YELLOW": 0.0, "GREEN": 0.0}

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        total_px = max(1, hsv.shape[0] * hsv.shape[1])

        # Red wraps around hue 0/180 in OpenCV HSV
        red_mask_1 = cv2.inRange(hsv, (0, 90, 90), (10, 255, 255))
        red_mask_2 = cv2.inRange(hsv, (165, 90, 90), (180, 255, 255))
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

        yellow_mask = cv2.inRange(hsv, (18, 90, 100), (35, 255, 255))
        green_mask = cv2.inRange(hsv, (40, 80, 80), (92, 255, 255))

        counts = {
            "RED": int(cv2.countNonZero(red_mask)),
            "YELLOW": int(cv2.countNonZero(yellow_mask)),
            "GREEN": int(cv2.countNonZero(green_mask)),
        }
        ratios = {k: round(v / total_px, 4) for k, v in counts.items()}

        best_color = max(ratios, key=lambda k: ratios[k])
        best_ratio = ratios[best_color]
        best_count = counts[best_color]

        # Never treat a single pixel as sufficient evidence.
        if best_count < self.min_pixel_count or best_ratio < self.min_active_ratio:
            return "UNKNOWN", 0.0, ratios

        # Require clear margin over second highest colour to avoid glare ambiguity.
        sorted_ratios = sorted(ratios.values(), reverse=True)
        margin = sorted_ratios[0] - sorted_ratios[1]
        if margin < 0.015:
            return "UNKNOWN", round(best_ratio * 0.5, 3), ratios

        confidence = min(0.99, round(0.45 + min(best_ratio * 2.0, 0.54), 3))
        return best_color, confidence, ratios

    def analyze(
        self,
        frame: np.ndarray,
        detections: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Analyse candidate traffic-light ROIs from YOLO detections or return UNKNOWN."""
        now = time.time()
        if not is_valid_frame(frame):
            return self._record("UNKNOWN", "UNKNOWN", 0.0, 0, "Invalid frame.", now)

        h, w = frame.shape[:2]
        candidates = [
            d for d in (detections or [])
            if str(d.get("label", "")).lower() in {"traffic light", "traffic_light", "signal"}
        ]

        if not candidates:
            return self._record(
                raw_state="UNKNOWN",
                confidence=0.0,
                candidates_count=0,
                reason="No traffic-light candidate ROI detected in frame.",
                timestamp=now,
            )

        best_state = "UNKNOWN"
        best_conf = 0.0
        best_ratios: Dict[str, float] = {}

        for cand in candidates:
            x1, y1, x2, y2 = [int(round(v)) for v in cand.get("bbox", [0, 0, 0, 0])]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue
            roi = frame[y1:y2, x1:x2]
            state, conf, ratios = self.classify_roi(roi)
            if conf > best_conf:
                best_state = state
                best_conf = conf
                best_ratios = ratios

        reason = (
            f"Analysed {len(candidates)} ROI(s); ratios={best_ratios}"
            if best_ratios
            else "Candidate ROI(s) too small or ambiguous for reliable classification."
        )
        return self._record(
            raw_state=best_state,
            confidence=best_conf,
            candidates_count=len(candidates),
            reason=reason,
            timestamp=now,
        )

    def _record(
        self,
        raw_state: str,
        confidence: float,
        candidates_count: int,
        reason: str,
        timestamp: float,
        forced_state: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            self._window.append(raw_state)
            counts = Counter(self._window)
            most_common_state, most_common_count = counts.most_common(1)[0]
            if forced_state is not None:
                self._confirmed_state = forced_state
            elif most_common_count >= self.confirmation_frames:
                self._confirmed_state = most_common_state
            elif raw_state == "UNKNOWN":
                self._confirmed_state = "UNKNOWN"

            res = {
                "timestamp": timestamp,
                "state": self._confirmed_state,
                "raw_state": raw_state,
                "confidence": round(float(confidence), 3),
                "candidates_count": int(candidates_count),
                "confirmed_frames": int(most_common_count),
                "required_frames": self.confirmation_frames,
                "decision_rule": self._decision_rule(self._confirmed_state),
                "reason": reason,
            }
            self._last_result = res
            self._history.append(res)
            return res

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_result)

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)[-max(1, min(limit, 200)):]
