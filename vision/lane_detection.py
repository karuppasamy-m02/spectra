"""Modular classical lane detection pipeline (replaceable by segmentation models later)."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision.camera import is_valid_frame


class LaneDetectionEngine:
    """Detects left/right lane lines using Canny + ROI mask + HoughLinesP."""

    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        smoothing_window: int = 5,
        min_confidence_for_steering: float = 0.5,
    ) -> None:
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        self.min_confidence_for_steering = float(min_confidence_for_steering)
        self._left_hist: Deque[Tuple[float, float]] = deque(maxlen=max(1, smoothing_window))
        self._right_hist: Deque[Tuple[float, float]] = deque(maxlen=max(1, smoothing_window))
        self._lock = threading.Lock()
        self._last_result: Dict[str, Any] = {
            "timestamp": None,
            "detected": False,
            "left_lane_detected": False,
            "right_lane_detected": False,
            "lane_center_px": None,
            "frame_center_px": None,
            "lateral_offset_px": None,
            "lateral_offset_norm": None,
            "confidence": 0.0,
            "steering_allowed": False,
            "status": "NO_FRAME",
            "reason": "No frame analysed yet.",
        }

    def _roi_mask(self, edges: np.ndarray) -> np.ndarray:
        h, w = edges.shape[:2]
        mask = np.zeros_like(edges)
        polygon = np.array(
            [
                [
                    (int(w * 0.05), h),
                    (int(w * 0.40), int(h * 0.58)),
                    (int(w * 0.60), int(h * 0.58)),
                    (int(w * 0.95), h),
                ]
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(edges, mask)

    @staticmethod
    def _average_line(
        fits: List[Tuple[float, float]],
        y_bottom: int,
        y_top: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        if not fits:
            return None
        slope, intercept = np.mean(fits, axis=0)
        if abs(slope) < 0.25:
            return None
        x_bottom = int(round((y_bottom - intercept) / slope))
        x_top = int(round((y_top - intercept) / slope))
        return (x_bottom, y_bottom, x_top, y_top)

    def detect(self, frame: np.ndarray, draw_overlay: bool = False) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        now = time.time()
        if not is_valid_frame(frame):
            res = {
                "timestamp": now,
                "detected": False,
                "left_lane_detected": False,
                "right_lane_detected": False,
                "lane_center_px": None,
                "frame_center_px": None,
                "lateral_offset_px": None,
                "lateral_offset_norm": None,
                "confidence": 0.0,
                "steering_allowed": False,
                "status": "INVALID_FRAME",
                "reason": "Invalid input frame.",
            }
            with self._lock:
                self._last_result = res
            return res, None

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)
        masked = self._roi_mask(edges)

        lines = cv2.HoughLinesP(
            masked,
            rho=1,
            theta=np.pi / 180.0,
            threshold=30,
            minLineLength=max(20, int(h * 0.08)),
            maxLineGap=40,
        )

        left_fits: List[Tuple[float, float]] = []
        right_fits: List[Tuple[float, float]] = []
        mid_x = w / 2.0

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.35 or abs(slope) > 5.0:
                    continue
                intercept = y1 - slope * x1
                if slope < 0 and max(x1, x2) < mid_x * 1.15:
                    left_fits.append((slope, intercept))
                elif slope > 0 and min(x1, x2) > mid_x * 0.85:
                    right_fits.append((slope, intercept))

        with self._lock:
            if left_fits:
                self._left_hist.append(tuple(np.mean(left_fits, axis=0)))  # type: ignore[arg-type]
            if right_fits:
                self._right_hist.append(tuple(np.mean(right_fits, axis=0)))  # type: ignore[arg-type]
            left_pool = list(self._left_hist) if left_fits else []
            right_pool = list(self._right_hist) if right_fits else []

        y_bottom = h - 1
        y_top = int(h * 0.60)
        left_line = self._average_line(left_pool, y_bottom, y_top)
        right_line = self._average_line(right_pool, y_bottom, y_top)

        left_ok = left_line is not None
        right_ok = right_line is not None

        if left_ok and right_ok:
            lane_center = (left_line[0] + right_line[0]) / 2.0  # type: ignore[index]
            confidence = min(0.95, 0.55 + 0.05 * min(len(left_fits) + len(right_fits), 8))
            status = "BOTH_LANES"
            reason = "Left and right lane boundaries estimated."
        elif left_ok or right_ok:
            # Lower confidence when only one lane boundary is detected.
            ref = left_line if left_ok else right_line
            lane_center = float(ref[0]) + (w * 0.25 if left_ok else -w * 0.25)  # type: ignore[index]
            confidence = 0.35
            status = "SINGLE_LANE"
            reason = "Only one lane boundary detected; confidence reduced."
        else:
            lane_center = None
            confidence = 0.0
            status = "UNCERTAIN"
            reason = "No reliable lane boundaries detected. Do not force steering."

        offset_px: Optional[float] = None
        offset_norm: Optional[float] = None
        if lane_center is not None:
            offset_px = round(lane_center - mid_x, 2)
            offset_norm = round(offset_px / max(1.0, mid_x), 4)

        steering_allowed = bool(confidence >= self.min_confidence_for_steering and left_ok and right_ok)

        res = {
            "timestamp": now,
            "detected": left_ok or right_ok,
            "left_lane_detected": left_ok,
            "right_lane_detected": right_ok,
            "left_line": list(left_line) if left_line else None,
            "right_line": list(right_line) if right_line else None,
            "lane_center_px": round(lane_center, 2) if lane_center is not None else None,
            "frame_center_px": round(mid_x, 2),
            "lateral_offset_px": offset_px,
            "lateral_offset_norm": offset_norm,
            "confidence": round(confidence, 3),
            "steering_allowed": steering_allowed,
            "status": status,
            "reason": reason,
        }

        overlay: Optional[np.ndarray] = None
        if draw_overlay:
            overlay = frame.copy()
            if left_line:
                cv2.line(overlay, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (255, 229, 0), 4)
            if right_line:
                cv2.line(overlay, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (255, 229, 0), 4)
            if lane_center is not None:
                cv2.line(overlay, (int(mid_x), y_bottom), (int(mid_x), y_top), (140, 140, 140), 1)
                cv2.circle(overlay, (int(lane_center), y_bottom - 10), 7, (0, 255, 160), -1)

        with self._lock:
            self._last_result = res
        return res, overlay

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_result)
