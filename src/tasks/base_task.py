"""
Base abstract class for all Computer Vision tasks.

Every concrete task must extend BaseTask and implement the abstract methods
so that the task manager can treat all tasks uniformly.
"""

from abc import ABC, abstractmethod
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class BaseTask(ABC):
    """Abstract base class for a computer vision task."""

    # ------------------------------------------------------------------
    # Identity helpers
    # ------------------------------------------------------------------

    @abstractmethod
    def get_name(self) -> str:
        """Return a human-readable name for the task."""

    @abstractmethod
    def get_icon(self) -> str:
        """Return an emoji / icon string for the task."""

    @abstractmethod
    def get_description(self) -> str:
        """Return a short one-line description of the task."""

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    @abstractmethod
    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            Input BGR image (H × W × 3).

        Returns
        -------
        annotated_frame : np.ndarray
            Frame with visual overlays drawn on it.
        results : dict
            Task-specific metadata / statistics (e.g. number of detections).
        """

    # ------------------------------------------------------------------
    # Streamlit settings widget
    # ------------------------------------------------------------------

    def get_settings(self) -> None:
        """
        Render task-specific Streamlit widgets in the sidebar.

        The default implementation renders nothing; subclasses should
        override this method and use ``st.sidebar.*`` widgets to expose
        their tunable parameters.
        """

    # ------------------------------------------------------------------
    # Resource lifecycle & error state
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset any per-stream temporal state (safe no-op by default)."""

    def get_execution_device(self) -> str:
        """Return the runtime execution device actually used by this task."""
        return "cpu"

    def close(self) -> None:
        """Release owned runtime resources idempotently (safe no-op by default)."""

    def get_last_error(self) -> Optional[str]:
        """Return the most recent initialization or processing error, if any."""
        return getattr(self, "_last_error", None)

    def _set_error(self, message: str) -> None:
        """Record an explicit task error message."""
        self._last_error = message

    def _clear_error(self) -> None:
        """Clear any previously recorded error message."""
        self._last_error = None

    def _close_attr(self, attr_name: str) -> None:
        """Idempotently close and clear a resource attribute if present."""
        resource = getattr(self, attr_name, None)
        setattr(self, attr_name, None)
        if resource is not None:
            close_fn = getattr(resource, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Convenience helpers shared by many tasks
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
        """Return a 3-channel uint8 BGR copy of *frame*, converting if needed."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        if frame.ndim == 2:
            return np.stack([frame] * 3, axis=-1)
        if frame.ndim == 3 and frame.shape[2] == 4:
            import cv2

            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame.copy()

    @classmethod
    def _render_error_overlay(
        cls,
        frame: np.ndarray,
        message: str,
        origin: Tuple[int, int] = (10, 30),
    ) -> np.ndarray:
        """Render a readable wrapped error banner on *frame*."""
        short = str(message).strip().splitlines()[0] if message else "Unknown error"
        if len(short) > 72:
            short = short[:69] + "..."
        return cls._overlay_text(
            frame,
            [f"Error: {short}"],
            origin=origin,
            font_scale=0.55,
            thickness=2,
            color=(0, 0, 255),
            bg_color=(0, 0, 0),
        )

    @staticmethod
    def _clip_bbox(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        width: int,
        height: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Clamp bounding box coordinates to [0, width-1] x [0, height-1].

        Returns None for non-finite, non-overlapping, or zero-area boxes.
        """
        if width <= 0 or height <= 0:
            return None
        if not (
            math.isfinite(x1)
            and math.isfinite(y1)
            and math.isfinite(x2)
            and math.isfinite(y2)
        ):
            return None
        cx1 = max(0, min(width - 1, int(round(min(x1, x2)))))
        cy1 = max(0, min(height - 1, int(round(min(y1, y2)))))
        cx2 = max(0, min(width - 1, int(round(max(x1, x2)))))
        cy2 = max(0, min(height - 1, int(round(max(y1, y2)))))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        return cx1, cy1, cx2, cy2

    @staticmethod
    def _draw_clipped_label(
        frame: np.ndarray,
        text: str,
        x1: int,
        y1: int,
        bg_color: Tuple[int, int, int],
        y2: Optional[int] = None,
        font_scale: float = 0.55,
        thickness: int = 1,
    ) -> None:
        """Draw a text badge guaranteed to stay inside *frame* boundaries."""
        import cv2

        h, w = frame.shape[:2]
        if h <= 0 or w <= 0 or not text:
            return

        font = cv2.FONT_HERSHEY_SIMPLEX
        display_text = text
        (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)
        pad_x = 3
        pad_y = 3

        max_tw = max(4, w - 2 * pad_x)
        while tw > max_tw and len(display_text) > 1:
            display_text = display_text[:-1]
            (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)

        box_w = min(w, tw + 2 * pad_x)
        box_h = min(h, th + baseline + 2 * pad_y)

        tx1 = max(0, min(int(x1), max(0, w - box_w)))
        tx2 = min(w - 1, tx1 + box_w - 1)

        if int(y1) - box_h >= 0:
            ty1 = int(y1) - box_h
            ty2 = int(y1) - 1
        elif y2 is not None and int(y1) + box_h <= h - 1:
            ty1 = max(0, int(y1))
            ty2 = ty1 + box_h - 1
        else:
            ty1 = max(0, min(int(y1), max(0, h - box_h)))
            ty2 = min(h - 1, ty1 + box_h - 1)

        b, g, r = bg_color[:3]
        luminance = 0.114 * b + 0.587 * g + 0.299 * r
        fg_color = (0, 0, 0) if luminance > 160 else (255, 255, 255)

        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), bg_color, -1)
        text_y = max(th, min(h - 1, ty2 - baseline - pad_y + 1))
        cv2.putText(
            frame,
            display_text,
            (min(w - 1, tx1 + pad_x), text_y),
            font,
            font_scale,
            fg_color,
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _extract_valid_landmarks(
        landmark_list: Any,
        width: int,
        height: int,
        visibility_threshold: float = 0.5,
        presence_threshold: float = 0.5,
    ) -> Dict[int, Tuple[int, int]]:
        """
        Convert valid in-bounds normalized landmarks into pixel coordinates.

        Excludes non-finite coordinates, low-visibility/presence landmarks,
        and coordinates outside normalized [0.0, 1.0].
        """
        if landmark_list is None or width <= 0 or height <= 0:
            return {}
        raw_landmarks = getattr(landmark_list, "landmark", landmark_list)
        coords: Dict[int, Tuple[int, int]] = {}
        for idx, lm in enumerate(raw_landmarks):
            has_field = getattr(lm, "HasField", None)
            if callable(has_field):
                if (has_field("visibility") and lm.visibility < visibility_threshold) or (
                    has_field("presence") and lm.presence < presence_threshold
                ):
                    continue
            nx = getattr(lm, "x", None)
            ny = getattr(lm, "y", None)
            if nx is None or ny is None:
                continue
            if not (math.isfinite(nx) and math.isfinite(ny)):
                continue
            if nx < 0.0 or nx > 1.0 or ny < 0.0 or ny > 1.0:
                continue
            px = min(width - 1, max(0, math.floor(nx * width)))
            py = min(height - 1, max(0, math.floor(ny * height)))
            coords[idx] = (px, py)
        return coords

    @staticmethod
    def _draw_landmark_overlay(
        frame: np.ndarray,
        landmark_list: Any,
        connections: Optional[Any] = None,
        draw_landmarks: bool = True,
        draw_connections: bool = True,
        line_color: Tuple[int, int, int] = (0, 200, 120),
        point_color: Tuple[int, int, int] = (0, 0, 255),
        line_thickness: int = 1,
        radius: int = 3,
        connection_styles: Optional[Any] = None,
        landmark_styles: Optional[Any] = None,
    ) -> int:
        """
        Safely draw landmarks and connections strictly within *frame* bounds.

        Returns the count of in-bounds landmarks extracted from *landmark_list*.
        """
        import cv2

        h, w = frame.shape[:2]
        coords = BaseTask._extract_valid_landmarks(landmark_list, w, h)
        if not coords:
            return 0

        if draw_connections and connections:
            for conn in connections:
                a, b = conn
                if a in coords and b in coords:
                    spec = None
                    if isinstance(connection_styles, dict):
                        spec = connection_styles.get((a, b)) or connection_styles.get((b, a))
                    col = getattr(spec, "color", line_color) if spec is not None else line_color
                    thick = getattr(spec, "thickness", line_thickness) if spec is not None else line_thickness
                    cv2.line(frame, coords[a], coords[b], col, max(1, int(thick)), cv2.LINE_AA)

        if draw_landmarks:
            for idx, pt in coords.items():
                spec = (
                    landmark_styles.get(idx)
                    if isinstance(landmark_styles, dict)
                    else None
                )
                col = getattr(spec, "color", point_color) if spec is not None else point_color
                r = max(1, int(getattr(spec, "circle_radius", radius))) if spec is not None else radius
                cv2.circle(frame, pt, r + 1, (255, 255, 255), -1)
                cv2.circle(frame, pt, r, col, -1)

        return len(coords)

    @staticmethod
    def _overlay_text(
        frame: np.ndarray,
        lines: List[str],
        origin: Tuple[int, int] = (10, 30),
        font_scale: float = 0.6,
        thickness: int = 2,
        color: Tuple[int, int, int] = (0, 255, 0),
        bg_color: Tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """Draw a list of text lines on *frame* with a shadow background."""
        import cv2

        x, y = origin
        line_height = int(30 * font_scale)
        for i, line in enumerate(lines):
            cy = y + i * line_height
            cv2.putText(frame, line, (x + 1, cy + 1), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, bg_color, thickness + 1, cv2.LINE_AA)
            cv2.putText(frame, line, (x, cy), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, color, thickness, cv2.LINE_AA)
        return frame
