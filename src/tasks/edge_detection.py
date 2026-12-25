"""
Edge Detection task using classical OpenCV algorithms.

Supports Canny, Sobel and Laplacian edge detection methods
with optional overlay on the original frame.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.tasks.base_task import BaseTask

_ALGORITHMS = ["Canny", "Sobel", "Laplacian"]
_VALID_KERNELS = (1, 3, 5, 7)


class EdgeDetectionTask(BaseTask):
    """Classical OpenCV edge detection task."""

    def __init__(self) -> None:
        self._last_error: Optional[str] = None
        self._algorithm: str = "Canny"
        self._canny_low: int = 50
        self._canny_high: int = 150
        self._kernel_size: int = 3
        self._overlay: bool = False

    def validate_parameters(self) -> Dict[str, Any]:
        """Validate and normalize Canny thresholds and derivative kernel size."""
        low = max(0, min(255, int(round(self._canny_low))))
        high = max(0, min(255, int(round(self._canny_high))))
        adjusted = (low != self._canny_low) or (high != self._canny_high)

        if low > high:
            low, high = high, low
            adjusted = True
        if low == high:
            if high < 255:
                high = min(255, low + 1)
            else:
                low = max(0, high - 1)
            adjusted = True

        self._canny_low = low
        self._canny_high = high

        raw_k = int(self._kernel_size)
        if raw_k in _VALID_KERNELS:
            ksize = raw_k
        else:
            ksize = min(_VALID_KERNELS, key=lambda k: abs(k - raw_k))
            self._kernel_size = ksize
            adjusted = True

        return {
            "canny_low": low,
            "canny_high": high,
            "kernel_size": ksize,
            "thresholds_adjusted": adjusted,
        }

    def get_name(self) -> str:
        return "Edge Detection"

    def get_icon(self) -> str:
        return "📐"

    def get_description(self) -> str:
        return "Detect edges using Canny, Sobel, or Laplacian algorithms."

    def get_settings(self) -> None:
        self._algorithm = st.sidebar.selectbox(
            "Algorithm", _ALGORITHMS, key="ed_algo"
        )
        if self._algorithm == "Canny":
            low = st.sidebar.slider(
                "Canny low threshold", 0, 254, min(self._canny_low, 254), 5, key="ed_clow"
            )
            high = st.sidebar.slider(
                "Canny high threshold",
                min_value=low + 1,
                max_value=255,
                value=max(low + 1, self._canny_high),
                step=5,
                key="ed_chigh",
            )
            self._canny_low = low
            self._canny_high = high
        else:
            self._kernel_size = st.sidebar.select_slider(
                "Kernel size", list(_VALID_KERNELS), value=3, key="ed_ksize"
            )
        self._overlay = st.sidebar.checkbox(
            "Overlay on original", False, key="ed_overlay"
        )

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        annotated = self._ensure_bgr(frame)
        params = self.validate_parameters()
        meta: Dict[str, Any] = {"algorithm": self._algorithm, "device": "cpu"}

        try:
            gray = cv2.cvtColor(annotated, cv2.COLOR_BGR2GRAY)

            if self._algorithm == "Canny":
                edges = cv2.Canny(gray, params["canny_low"], params["canny_high"])
                meta["thresholds"] = f"{params['canny_low']}/{params['canny_high']}"
            elif self._algorithm == "Sobel":
                ksize = params["kernel_size"]
                sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
                sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
                mag = cv2.magnitude(sobel_x, sobel_y)
                if float(mag.max()) > 0.0:
                    edges = cv2.normalize(
                        mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                    )
                else:
                    edges = np.zeros(gray.shape, dtype=np.uint8)
                meta["kernel_size"] = ksize
            else:  # Laplacian
                ksize = params["kernel_size"]
                lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize))
                if float(lap.max()) > 0.0:
                    edges = cv2.normalize(
                        lap, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                    )
                else:
                    edges = np.zeros(gray.shape, dtype=np.uint8)
                meta["kernel_size"] = ksize

            if params["thresholds_adjusted"]:
                meta["thresholds_adjusted"] = "true"

            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            if self._overlay:
                annotated = cv2.addWeighted(annotated, 0.7, edges_bgr, 0.3, 0)
            else:
                annotated = edges_bgr

            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Edge detection failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
