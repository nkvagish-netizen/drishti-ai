"""
Hand Tracking task using MediaPipe Hands.

Detects and tracks hand landmarks and draws connections between them.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.tasks.base_task import BaseTask


class HandTrackingTask(BaseTask):
    """MediaPipe Hands tracking task."""

    def __init__(self) -> None:
        self._hands = None
        self._mp_hands = None
        self._mp_drawing_styles = None
        self._lm_styles = None
        self._conn_styles = None
        self._last_error: Optional[str] = None
        self._max_hands: int = 2
        self._min_detection_confidence: float = 0.5
        self._show_landmarks: bool = True
        self._show_connections: bool = True

    def close(self) -> None:
        """Idempotently release the MediaPipe Hands graph."""
        self._close_attr("_hands")

    def _ensure_mp_helpers(self) -> None:
        """Cache MediaPipe hand connections and drawing styles lazily."""
        if self._mp_hands is not None and self._lm_styles is not None:
            return
        try:
            import mediapipe as mp

            self._mp_hands = mp.solutions.hands
            self._mp_drawing_styles = mp.solutions.drawing_styles
            self._lm_styles = self._mp_drawing_styles.get_default_hand_landmarks_style()
            self._conn_styles = self._mp_drawing_styles.get_default_hand_connections_style()
        except Exception:
            self._lm_styles = self._lm_styles or {}
            self._conn_styles = self._conn_styles or {}

    def _load_model(self):
        if self._hands is None:
            try:
                import mediapipe as mp
                self._mp_hands = mp.solutions.hands
                self._mp_drawing_styles = mp.solutions.drawing_styles
                self._lm_styles = self._mp_drawing_styles.get_default_hand_landmarks_style()
                self._conn_styles = self._mp_drawing_styles.get_default_hand_connections_style()
                self._hands = self._mp_hands.Hands(
                    max_num_hands=self._max_hands,
                    min_detection_confidence=self._min_detection_confidence,
                    min_tracking_confidence=0.5,
                )
                self._clear_error()
            except Exception as exc:
                self._set_error(f"Could not load MediaPipe Hands: {exc}")
        return self._hands

    def get_name(self) -> str:
        return "Hand Tracking"

    def get_icon(self) -> str:
        return "✋"

    def get_description(self) -> str:
        return "Track hand landmarks and connections using MediaPipe Hands."

    def get_settings(self) -> None:
        new_max = st.sidebar.slider(
            "Max number of hands", 1, 4, 2, 1, key="ht_max"
        )
        new_conf = st.sidebar.slider(
            "Min detection confidence", 0.0, 1.0, 0.5, 0.05, key="ht_conf"
        )
        # Reinitialize if params changed
        if new_max != self._max_hands or new_conf != self._min_detection_confidence:
            self._max_hands = new_max
            self._min_detection_confidence = new_conf
            self.close()

        self._show_landmarks = st.sidebar.checkbox(
            "Show landmark dots", True, key="ht_lm"
        )
        self._show_connections = st.sidebar.checkbox(
            "Show connections", True, key="ht_conn"
        )

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"hands": 0, "handedness": [], "device": "cpu"}

        if model is None:
            err = self.get_last_error() or "MediaPipe Hands failed to load."
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, meta

        try:
            self._ensure_mp_helpers()
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = model.process(rgb)

            multi_hands = getattr(results, "multi_hand_landmarks", None)
            if multi_hands:
                meta["hands"] = len(multi_hands)

                handedness = getattr(results, "multi_handedness", None)
                if handedness:
                    meta["handedness"] = [
                        h.classification[0].label
                        for h in handedness
                    ]

                hand_conns = (
                    self._mp_hands.HAND_CONNECTIONS if self._mp_hands is not None else None
                )
                for hand_lm in multi_hands:
                    if self._show_connections or self._show_landmarks:
                        self._draw_landmark_overlay(
                            annotated,
                            hand_lm,
                            connections=hand_conns,
                            draw_landmarks=self._show_landmarks,
                            draw_connections=self._show_connections,
                            line_color=(0, 220, 0),
                            point_color=(0, 0, 255),
                            line_thickness=2,
                            radius=3,
                            connection_styles=self._conn_styles,
                            landmark_styles=self._lm_styles,
                        )

            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Hand tracking failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
