"""HTTP API client used by the Streamlit dashboard to talk to Flask backend."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import requests


class SpectraAPIClient:
    """Thin wrapper around the Flask REST API with strict timeouts and error reporting."""

    def __init__(self, base_url: Optional[str] = None, timeout_sec: float = 2.5) -> None:
        self.base_url = (
            base_url or os.getenv("SPECTRA_API_BASE_URL", "http://127.0.0.1:5000")
        ).rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.api_key = os.getenv("SPECTRA_API_KEY", "")

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Tuple[bool, Dict[str, Any]]:
        try:
            resp = requests.get(
                f"{self.base_url}{path}",
                params=params,
                headers=self._headers(),
                timeout=self.timeout_sec,
            )
            data = resp.json()
            return (200 <= resp.status_code < 300), data
        except Exception as exc:
            return False, {"ok": False, "error": f"Backend unreachable ({self.base_url}{path}): {exc}"}

    def post(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[bool, Dict[str, Any]]:
        try:
            resp = requests.post(
                f"{self.base_url}{path}",
                json=payload or {},
                headers=self._headers(),
                timeout=self.timeout_sec,
            )
            data = resp.json()
            return (200 <= resp.status_code < 300), data
        except Exception as exc:
            return False, {"ok": False, "error": f"Backend unreachable ({self.base_url}{path}): {exc}"}

    def get_bytes(self, path: str, params: Optional[Dict[str, Any]] = None) -> Tuple[bool, Optional[bytes], str]:
        try:
            resp = requests.get(
                f"{self.base_url}{path}",
                params=params,
                headers=self._headers(),
                timeout=self.timeout_sec,
            )
            if resp.status_code == 200:
                return True, resp.content, ""
            try:
                err = resp.json().get("error", f"HTTP {resp.status_code}")
            except Exception:
                err = f"HTTP {resp.status_code}"
            return False, None, err
        except Exception as exc:
            return False, None, str(exc)
