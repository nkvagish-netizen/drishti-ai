"""
Pose Estimation task using YOLOv8-pose.

Detects human body keypoints and draws the skeleton on each detected person.
"""

import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import DEFAULT_CONFIDENCE, YOLO_POSE_MODEL
from src.tasks.base_task import BaseTask
from src.tasks.device_utils import (
    load_yolo_model,
    run_yolo_inference,
    select_torch_device,
)

# COCO 17 skeleton connectivity pairs (0-indexed)
_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),       # head
    (5, 6),                                 # shoulders
    (5, 7), (7, 9),                         # left arm
    (6, 8), (8, 10),                        # right arm
    (5, 11), (6, 12),                       # torso
    (11, 12),                               # hips
    (11, 13), (13, 15),                     # left leg
    (12, 14), (14, 16),                     # right leg
]


class PoseEstimationTask(BaseTask):
    """YOLOv8-pose skeleton detection task."""

    def __init__(self) -> None:
        self._model = None
        self._last_error: Optional[str] = None
        self._preferred_device: Optional[str] = None
        self._confidence: float = DEFAULT_CONFIDENCE
        self._keypoint_confidence: Optional[float] = None
        self._show_skeleton: bool = True
        self._show_keypoints: bool = True
        self._skeleton_color: Tuple[int, int, int] = (0, 255, 0)

    def get_execution_device(self) -> str:
        """Return the active inference device selected for this YOLO task."""
        return select_torch_device(self._preferred_device)

    def _load_model(self):
        if self._model is None:
            model, err = load_yolo_model(YOLO_POSE_MODEL)
            if err is not None:
                self._set_error(err)
            else:
                self._clear_error()
            self._model = model
        return self._model

    def get_name(self) -> str:
        return "Pose Estimation"

    def get_icon(self) -> str:
        return "🏃"

    def get_description(self) -> str:
        return "Detect human body keypoints and skeleton using YOLOv8-pose."

    def get_settings(self) -> None:
        self._confidence = st.sidebar.slider(
            "Confidence threshold", 0.0, 1.0, DEFAULT_CONFIDENCE, 0.05,
            key="pose_conf",
        )
        self._keypoint_confidence = st.sidebar.slider(
            "Keypoint confidence threshold", 0.0, 1.0, DEFAULT_CONFIDENCE, 0.05,
            key="pose_kp_conf",
        )
        self._show_skeleton = st.sidebar.checkbox(
            "Show skeleton lines", True, key="pose_skeleton"
        )
        self._show_keypoints = st.sidebar.checkbox(
            "Show keypoint dots", True, key="pose_kp"
        )
        color_choice = st.sidebar.selectbox(
            "Skeleton color",
            ["Green", "Cyan", "Yellow", "Red", "White"],
            key="pose_color",
        )
        color_map = {
            "Green": (0, 255, 0),
            "Cyan": (255, 255, 0),
            "Yellow": (0, 255, 255),
            "Red": (0, 0, 255),
            "White": (255, 255, 255),
        }
        self._skeleton_color = color_map.get(color_choice, (0, 255, 0))

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"persons": 0}

        if model is None:
            err = self.get_last_error() or "Pose estimation model failed to load."
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, meta

        try:
            results, actual_device = run_yolo_inference(
                model,
                annotated,
                preferred_device=self._preferred_device,
                conf=self._confidence,
            )
            meta["device"] = actual_device
            res = results[0]
            h, w = annotated.shape[:2]
            kp_thresh = (
                self._confidence
                if self._keypoint_confidence is None
                else float(self._keypoint_confidence)
            )
            visible_keypoints = 0

            if res.keypoints is not None:
                xy_obj = getattr(res.keypoints, "xy", None)
                xyn_obj = getattr(res.keypoints, "xyn", None)
                if xy_obj is not None:
                    kpts_all = xy_obj.cpu().numpy() if hasattr(xy_obj, "cpu") else np.asarray(xy_obj)
                    orig_shape = getattr(res, "orig_shape", None)
                    if orig_shape is not None and len(orig_shape) >= 2:
                        oh, ow = float(orig_shape[0]), float(orig_shape[1])
                        if oh > 0 and ow > 0 and (int(oh), int(ow)) != (h, w):
                            kpts_all = kpts_all.astype(np.float32, copy=True)
                            kpts_all[..., 0] *= w / ow
                            kpts_all[..., 1] *= h / oh
                elif xyn_obj is not None:
                    kpts_norm = xyn_obj.cpu().numpy() if hasattr(xyn_obj, "cpu") else np.asarray(xyn_obj)
                    kpts_all = kpts_norm.astype(np.float32, copy=True)
                    kpts_all[..., 0] *= w
                    kpts_all[..., 1] *= h
                else:
                    kpts_all = np.empty((0, 0, 2), dtype=np.float32)

                kpts_conf_obj = getattr(res.keypoints, "conf", None)
                if kpts_conf_obj is not None:
                    kpts_conf = (
                        kpts_conf_obj.cpu().numpy()
                        if hasattr(kpts_conf_obj, "cpu")
                        else np.asarray(kpts_conf_obj)
                    )
                else:
                    kpts_conf = None

                meta["persons"] = len(kpts_all)

                for person_idx, person_kpts in enumerate(kpts_all):
                    person_conf = (
                        kpts_conf[person_idx]
                        if kpts_conf is not None and person_idx < len(kpts_conf)
                        else None
                    )
                    valid_pts: Dict[int, Tuple[int, int]] = {}
                    for kp_idx, kp in enumerate(person_kpts):
                        if person_conf is not None and kp_idx < len(person_conf):
                            conf_val = float(person_conf[kp_idx])
                            if not math.isfinite(conf_val) or conf_val < kp_thresh:
                                continue

                        kx = float(kp[0])
                        ky = float(kp[1])
                        if not (math.isfinite(kx) and math.isfinite(ky)):
                            continue
                        # Reject undetected origin placeholders when confidence is absent.
                        if person_conf is None and kx <= 0.0 and ky <= 0.0:
                            continue
                        if kx < 0.0 or ky < 0.0 or kx >= float(w) or ky >= float(h):
                            continue

                        px = min(w - 1, max(0, int(round(kx))))
                        py = min(h - 1, max(0, int(round(ky))))
                        valid_pts[kp_idx] = (px, py)

                    visible_keypoints += len(valid_pts)

                    # Draw skeleton lines only when both endpoints are reliable and in bounds
                    if self._show_skeleton:
                        for (a, b) in _SKELETON:
                            if a in valid_pts and b in valid_pts:
                                cv2.line(
                                    annotated,
                                    valid_pts[a],
                                    valid_pts[b],
                                    self._skeleton_color,
                                    2,
                                    cv2.LINE_AA,
                                )

                    # Draw reliable keypoint dots
                    if self._show_keypoints:
                        for px, py in valid_pts.values():
                            cv2.circle(annotated, (px, py), 4, (0, 0, 255), -1)
                            cv2.circle(annotated, (px, py), 4, (255, 255, 255), 1)

            meta["keypoints"] = visible_keypoints
            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Pose estimation failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
