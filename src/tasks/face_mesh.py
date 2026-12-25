"""
Face Mesh task using MediaPipe Face Mesh.

Draws 468 facial landmarks and optional mesh tessellation on detected faces.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.tasks.base_task import BaseTask


class FaceMeshTask(BaseTask):
    """MediaPipe Face Mesh with 468 landmarks."""

    def __init__(self) -> None:
        self._face_mesh = None
        self._mp_fm = None
        self._mp_drawing_styles = None
        self._contour_styles = None
        self._last_error: Optional[str] = None
        self._draw_mesh: bool = True
        self._draw_contours: bool = True
        self._mesh_color: Tuple[int, int, int] = (0, 200, 120)

    def close(self) -> None:
        """Idempotently release the MediaPipe FaceMesh graph."""
        self._close_attr("_face_mesh")

    def _ensure_mp_helpers(self) -> None:
        """Cache MediaPipe topology and default contour styles lazily."""
        if self._mp_fm is not None and self._contour_styles is not None:
            return
        try:
            import mediapipe as mp

            self._mp_fm = mp.solutions.face_mesh
            self._mp_drawing_styles = mp.solutions.drawing_styles
            self._contour_styles = self._mp_drawing_styles.get_default_face_mesh_contours_style()
        except Exception:
            self._contour_styles = self._contour_styles or {}

    def _load_model(self):
        if self._face_mesh is None:
            try:
                import mediapipe as mp
                self._mp_fm = mp.solutions.face_mesh
                self._mp_drawing_styles = mp.solutions.drawing_styles
                self._contour_styles = self._mp_drawing_styles.get_default_face_mesh_contours_style()
                self._face_mesh = self._mp_fm.FaceMesh(
                    max_num_faces=5,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._clear_error()
            except Exception as exc:
                self._set_error(f"Could not load MediaPipe face mesh: {exc}")
        return self._face_mesh

    def get_name(self) -> str:
        return "Face Mesh"

    def get_icon(self) -> str:
        return "🎭"

    def get_description(self) -> str:
        return "Draw 468 facial landmark points and mesh tessellation with MediaPipe."

    def get_settings(self) -> None:
        self._draw_mesh = st.sidebar.checkbox(
            "Draw mesh tessellation", True, key="fm_mesh"
        )
        self._draw_contours = st.sidebar.checkbox(
            "Draw contours", True, key="fm_contours"
        )
        color_choice = st.sidebar.selectbox(
            "Mesh color",
            ["Green", "Cyan", "Yellow", "White", "Blue"],
            key="fm_color",
        )
        color_map = {
            "Green": (0, 200, 120),
            "Cyan": (255, 255, 0),
            "Yellow": (0, 255, 255),
            "White": (255, 255, 255),
            "Blue": (255, 100, 0),
        }
        self._mesh_color = color_map.get(color_choice, (0, 200, 120))

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"faces": 0, "device": "cpu"}

        if model is None:
            err = self.get_last_error() or "MediaPipe face mesh failed to load."
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, meta

        try:
            self._ensure_mp_helpers()
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = model.process(rgb)

            multi_faces = getattr(results, "multi_face_landmarks", None)
            if multi_faces:
                meta["faces"] = len(multi_faces)
                tess_conns = (
                    self._mp_fm.FACEMESH_TESSELATION if self._mp_fm is not None else None
                )
                contour_conns = (
                    self._mp_fm.FACEMESH_CONTOURS if self._mp_fm is not None else None
                )

                for face_lm in multi_faces:
                    if self._draw_mesh:
                        self._draw_landmark_overlay(
                            annotated,
                            face_lm,
                            connections=tess_conns,
                            draw_landmarks=tess_conns is None,
                            draw_connections=True,
                            line_color=self._mesh_color,
                            line_thickness=1,
                            radius=2,
                        )
                    if self._draw_contours:
                        self._draw_landmark_overlay(
                            annotated,
                            face_lm,
                            connections=contour_conns,
                            draw_landmarks=contour_conns is None,
                            draw_connections=True,
                            line_color=(255, 255, 255),
                            line_thickness=1,
                            radius=2,
                            connection_styles=self._contour_styles,
                        )

            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Face mesh failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
