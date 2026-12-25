"""
Optical Flow task using the Farneback dense optical flow algorithm.

Computes motion between consecutive frames and visualizes it either
as a colour-coded HSV map or as a vector arrow field.

Note: this task requires a sequence of frames to work well.
      On a single image it will show no motion.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import FARNEBACK_PARAMS
from src.tasks.base_task import BaseTask

_VIS_MODES = ["HSV colour map", "Arrow field"]
_NOISE_FLOOR_PX = 0.35


class OpticalFlowTask(BaseTask):
    """Farneback dense optical flow task."""

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_scale: Optional[float] = None
        self._last_error: Optional[str] = None
        self._vis_mode: str = _VIS_MODES[0]
        self._scale: float = 1.0

    def get_name(self) -> str:
        return "Optical Flow"

    def get_icon(self) -> str:
        return "🌊"

    def get_description(self) -> str:
        return "Visualise dense motion between frames (Farneback algorithm)."

    def get_settings(self) -> None:
        self._vis_mode = st.sidebar.selectbox(
            "Visualisation mode", _VIS_MODES, key="of_vis"
        )
        self._scale = st.sidebar.slider(
            "Frame scale", 0.25, 1.0, 1.0, 0.25, key="of_scale"
        )

    def reset(self) -> None:
        """Reset the previous frame buffer (call when switching sources)."""
        self._prev_gray = None
        self._prev_scale = None

    def close(self) -> None:
        """Release buffered optical flow state idempotently."""
        self.reset()

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"flow": "computed", "device": "cpu"}

        try:
            scale = max(0.1, min(1.0, float(self._scale)))
            # Optionally downscale for speed
            if scale < 1.0:
                h, w = annotated.shape[:2]
                small_w = max(2, int(w * scale))
                small_h = max(2, int(h * scale))
                small = cv2.resize(annotated, (small_w, small_h))
            else:
                small = annotated.copy()

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if (
                self._prev_gray is None
                or self._prev_gray.shape != gray.shape
                or self._prev_scale != scale
            ):
                self._prev_gray = gray
                self._prev_scale = scale
                meta["flow"] = "initialising"
                meta["status"] = "ok"
                self._clear_error()
                return annotated, meta

            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray, None, **FARNEBACK_PARAMS
            )
            self._prev_gray = gray
            self._prev_scale = scale

            if self._vis_mode == "HSV colour map":
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                meta["mean_motion"] = round(float(np.mean(mag)), 2)
                output = self._flow_to_hsv(flow, mag=mag, ang=ang)
            else:
                output = self._flow_to_arrows(small.copy(), flow)

            # Scale back up if needed
            if scale < 1.0:
                h, w = annotated.shape[:2]
                output = cv2.resize(output, (w, h))

            annotated = output
            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            self.reset()
            err = f"Optical flow failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _flow_to_hsv(
        flow: np.ndarray,
        mag: Optional[np.ndarray] = None,
        ang: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Convert flow field to a noise-stabilized HSV colour-coded BGR image."""
        if mag is None or ang is None:
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        if float(mag.max()) <= _NOISE_FLOOR_PX:
            return hsv

        clean_mag = np.where(mag >= _NOISE_FLOOR_PX, mag - _NOISE_FLOOR_PX, 0.0)
        ref_max = max(float(np.percentile(clean_mag, 99)), 4.0)
        val = np.clip((clean_mag / ref_max) * 255.0, 0.0, 255.0).astype(np.uint8)

        hsv[..., 0] = (ang * (90.0 / np.pi)).astype(np.uint8)
        hsv[..., 1] = np.where(clean_mag > 0.0, 255, 0).astype(np.uint8)
        hsv[..., 2] = val
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    @staticmethod
    def _flow_to_arrows(frame: np.ndarray, flow: np.ndarray, step: int = 16) -> np.ndarray:
        """Draw non-trivial motion arrows on *frame* sampled every *step* pixels."""
        h, w = frame.shape[:2]
        if h < 2 or w < 2:
            return frame
        start = min(step // 2, h - 1, w - 1)
        y_coords, x_coords = np.mgrid[start:h:step, start:w:step]
        fx = flow[y_coords, x_coords, 0]
        fy = flow[y_coords, x_coords, 1]

        active = (fx * fx + fy * fy) >= 1.0
        for (x, y, dx, dy) in zip(
            x_coords[active], y_coords[active], fx[active], fy[active]
        ):
            ex = max(0, min(w - 1, int(round(x + dx))))
            ey = max(0, min(h - 1, int(round(y + dy))))
            cv2.arrowedLine(
                frame, (int(x), int(y)), (ex, ey), (0, 255, 0), 1,
                tipLength=0.4, line_type=cv2.LINE_AA,
            )
        return frame
