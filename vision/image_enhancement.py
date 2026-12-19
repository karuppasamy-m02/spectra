"""Image enhancement and dehazing pipeline (CLAHE, gamma, white balance, DCP).

Optional learned dehazing models can be plugged in via the `dehaze_fn` callback.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from vision.camera import is_valid_frame


class ImageEnhancementEngine:
    """Applies configurable enhancement/dehazing to camera frames."""

    def __init__(
        self,
        learned_dehazer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self._learned_dehazer = learned_dehazer

    @staticmethod
    def apply_clahe(frame: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=max(0.5, float(clip_limit)), tileGridSize=(tile_grid, tile_grid))
        l_enh = clahe.apply(l_ch)
        merged = cv2.merge((l_enh, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def apply_gamma(frame: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        g = max(0.2, min(4.0, float(gamma)))
        if abs(g - 1.0) < 1e-3:
            return frame.copy()
        inv = 1.0 / g
        table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(frame, table)

    @staticmethod
    def apply_white_balance(frame: np.ndarray) -> np.ndarray:
        # Simple gray-world white balance
        result = frame.astype(np.float32)
        avg_b = float(np.mean(result[:, :, 0])) + 1e-5
        avg_g = float(np.mean(result[:, :, 1])) + 1e-5
        avg_r = float(np.mean(result[:, :, 2])) + 1e-5
        avg_gray = (avg_b + avg_g + avg_r) / 3.0
        result[:, :, 0] = np.clip(result[:, :, 0] * (avg_gray / avg_b), 0, 255)
        result[:, :, 1] = np.clip(result[:, :, 1] * (avg_gray / avg_g), 0, 255)
        result[:, :, 2] = np.clip(result[:, :, 2] * (avg_gray / avg_r), 0, 255)
        return result.astype(np.uint8)

    @staticmethod
    def apply_contrast_stretch(frame: np.ndarray) -> np.ndarray:
        out = np.empty_like(frame)
        for ch in range(frame.shape[2]):
            channel = frame[:, :, ch]
            lo, hi = np.percentile(channel, (2, 98))
            if hi - lo < 1.0:
                out[:, :, ch] = channel
            else:
                out[:, :, ch] = np.clip((channel.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def apply_dcp_dehaze(frame: np.ndarray, omega: float = 0.85, t0: float = 0.15) -> np.ndarray:
        """Lightweight Dark Channel Prior dehazing suitable for CPU execution."""
        img = frame.astype(np.float32) / 255.0
        min_ch = np.min(img, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dark = cv2.erode(min_ch, kernel)

        flat_dark = dark.ravel()
        top_k = max(1, int(len(flat_dark) * 0.001))
        indices = np.argpartition(flat_dark, -top_k)[-top_k:]
        flat_img = img.reshape(-1, 3)
        atmospheric = np.max(flat_img[indices], axis=0)
        atmospheric = np.maximum(atmospheric, 0.05)

        norm_img = img / atmospheric
        norm_dark = cv2.erode(np.min(norm_img, axis=2), kernel)
        transmission = 1.0 - omega * norm_dark
        transmission = np.clip(transmission, t0, 1.0)[:, :, np.newaxis]

        recovered = (img - atmospheric) / transmission + atmospheric
        return np.clip(recovered * 255.0, 0, 255).astype(np.uint8)

    def enhance(
        self,
        frame: np.ndarray,
        method: str = "clahe",
        gamma: float = 1.0,
        white_balance: bool = False,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        if not is_valid_frame(frame):
            return None, {"method": method, "processing_ms": None, "error": "Invalid input frame."}

        t0 = time.perf_counter()
        out = frame.copy()
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

        m = (method or "clahe").strip().lower()
        used = m
        if m == "clahe":
            out = self.apply_clahe(out)
        elif m == "dcp":
            out = self.apply_dcp_dehaze(out)
        elif m == "contrast":
            out = self.apply_contrast_stretch(out)
        elif m == "learned":
            if self._learned_dehazer is not None:
                out = self._learned_dehazer(out)
            else:
                out = self.apply_clahe(out)
                used = "clahe (learned model not configured)"
        elif m == "none":
            used = "none"
        else:
            out = self.apply_clahe(out)
            used = f"clahe (fallback from unknown method '{m}')"

        if white_balance:
            out = self.apply_white_balance(out)
        if abs(float(gamma) - 1.0) >= 1e-3:
            out = self.apply_gamma(out, gamma=gamma)

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return out, {
            "method": used,
            "gamma": float(gamma),
            "white_balance": bool(white_balance),
            "processing_ms": ms,
            "safety_note": "Enhanced image is for visualization/analysis; never proof that an obstacle is absent.",
            "error": "",
        }
