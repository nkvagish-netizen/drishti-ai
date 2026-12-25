"""
Face Detection task using MediaPipe Face Detection.

Detects faces in a frame and optionally draws bounding boxes
and landmark points.
"""

import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.tasks.base_task import BaseTask


class FaceDetectionTask(BaseTask):
    """MediaPipe-based face detection task."""

    def __init__(self) -> None:
        self._detector = None
        self._last_error: Optional[str] = None
        self._min_confidence: float = 0.5
        self._show_box: bool = True
        self._show_landmarks: bool = True

    def close(self) -> None:
        """Idempotently release the MediaPipe FaceDetection graph."""
        self._close_attr("_detector")

    def _load_detector(self):
        if self._detector is None:
            try:
                import mediapipe as mp
                self._mp_fd = mp.solutions.face_detection
                self._detector = self._mp_fd.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=self._min_confidence,
                )
                self._clear_error()
            except Exception as exc:
                self._set_error(f"Could not load MediaPipe face detection: {exc}")
        return self._detector

    def get_name(self) -> str:
        return "Face Detection"

    def get_icon(self) -> str:
        return "👤"

    def get_description(self) -> str:
        return "Detect faces and facial landmarks using MediaPipe."

    def get_settings(self) -> None:
        new_conf = st.sidebar.slider(
            "Min detection confidence", 0.0, 1.0, 0.5, 0.05, key="fd_conf"
        )
        # Reinitialize detector if confidence changed
        if new_conf != self._min_confidence:
            self._min_confidence = new_conf
            self.close()

        self._show_box = st.sidebar.checkbox("Show bounding box", True, key="fd_box")
        self._show_landmarks = st.sidebar.checkbox(
            "Show landmarks", True, key="fd_landmarks"
        )

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._detector or self._load_detector()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"faces": 0, "device": "cpu"}

        if model is None:
            err = self.get_last_error() or "MediaPipe face detection failed to load."
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, meta

        try:
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = model.process(rgb)

            detections = getattr(results, "detections", None)
            if detections:
                h, w = annotated.shape[:2]
                valid_faces = 0

                for det in detections:
                    loc = det.location_data
                    bbox = loc.relative_bounding_box
                    clipped = self._clip_bbox(
                        float(bbox.xmin) * w,
                        float(bbox.ymin) * h,
                        (float(bbox.xmin) + float(bbox.width)) * w,
                        (float(bbox.ymin) + float(bbox.height)) * h,
                        w,
                        h,
                    )
                    if clipped is None:
                        continue

                    valid_faces += 1
                    x1, y1, x2, y2 = clipped

                    if self._show_box:
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
                        score = float(det.score[0]) if getattr(det, "score", None) else 0.0
                        self._draw_clipped_label(
                            annotated,
                            f"Face {score:.2f}",
                            x1,
                            y1,
                            (0, 220, 0),
                            y2=y2,
                            font_scale=0.55,
                            thickness=1,
                        )

                    if self._show_landmarks:
                        for kp in getattr(loc, "relative_keypoints", ()) or ():
                            nx, ny = float(kp.x), float(kp.y)
                            if not (math.isfinite(nx) and math.isfinite(ny)):
                                continue
                            if nx < 0.0 or nx > 1.0 or ny < 0.0 or ny > 1.0:
                                continue
                            px = min(w - 1, max(0, math.floor(nx * w)))
                            py = min(h - 1, max(0, math.floor(ny * h)))
                            cv2.circle(annotated, (px, py), 4, (255, 0, 0), -1)

                meta["faces"] = valid_faces

            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Face detection failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
