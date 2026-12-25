"""
Object Detection task using YOLOv8.

Detects objects in a frame and draws bounding boxes with class labels
and confidence scores.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import (
    COCO_CLASSES,
    DEFAULT_CONFIDENCE,
    SEGMENTATION_PALETTE,
    YOLO_DETECTION_MODEL,
)
from src.tasks.base_task import BaseTask
from src.tasks.device_utils import (
    load_yolo_model,
    run_yolo_inference,
    select_torch_device,
)


class ObjectDetectionTask(BaseTask):
    """YOLOv8-based object detection task."""

    def __init__(self) -> None:
        self._model = None
        self._last_error: Optional[str] = None
        self._preferred_device: Optional[str] = None
        self._confidence: float = DEFAULT_CONFIDENCE
        self._selected_classes: Optional[List[int]] = None
        self._show_labels: bool = True
        self._show_boxes: bool = True

    def get_execution_device(self) -> str:
        """Return the active inference device selected for this YOLO task."""
        return select_torch_device(self._preferred_device)

    def _load_model(self):
        """Lazy-load the YOLO model on first use."""
        if self._model is None:
            model, err = load_yolo_model(YOLO_DETECTION_MODEL)
            if err is not None:
                self._set_error(err)
            else:
                self._clear_error()
            self._model = model
        return self._model

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def get_name(self) -> str:
        return "Object Detection"

    def get_icon(self) -> str:
        return "🔍"

    def get_description(self) -> str:
        return "Detect and locate objects using YOLOv8 with bounding boxes."

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def get_settings(self) -> None:
        self._confidence = st.sidebar.slider(
            "Confidence threshold", 0.0, 1.0, DEFAULT_CONFIDENCE, 0.05,
            key="od_conf",
        )
        self._show_labels = st.sidebar.checkbox("Show labels", True, key="od_labels")
        self._show_boxes = st.sidebar.checkbox("Show bounding boxes", True, key="od_boxes")

        class_names = COCO_CLASSES
        selected = st.sidebar.multiselect(
            "Filter classes (empty = all)",
            options=class_names,
            default=[],
            key="od_classes",
        )
        self._selected_classes = (
            [class_names.index(c) for c in selected if c in class_names]
            if selected
            else None
        )

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        results_meta: Dict[str, Any] = {"detections": 0, "classes": []}

        if model is None:
            err = self.get_last_error() or "Object detection model failed to load."
            results_meta["error"] = err
            results_meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, results_meta

        try:
            results, actual_device = run_yolo_inference(
                model,
                annotated,
                preferred_device=self._preferred_device,
                conf=self._confidence,
                classes=self._selected_classes,
            )
            results_meta["device"] = actual_device
            boxes = results[0].boxes
            names = results[0].names or {}
            h, w = annotated.shape[:2]

            detected_classes = []
            if boxes is not None:
                for box in boxes:
                    coords = box.xyxy[0]
                    clipped = self._clip_bbox(
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                        w,
                        h,
                    )
                    if clipped is None:
                        continue

                    x1, y1, x2, y2 = clipped
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = names.get(cls_id, str(cls_id))
                    detected_classes.append(label)
                    color = SEGMENTATION_PALETTE[cls_id % len(SEGMENTATION_PALETTE)]

                    if self._show_boxes:
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                    if self._show_labels:
                        text = f"{label} {conf:.2f}"
                        self._draw_clipped_label(
                            annotated, text, x1, y1, color, y2=y2,
                            font_scale=0.55, thickness=1,
                        )

            results_meta["detections"] = len(detected_classes)
            results_meta["classes"] = list(dict.fromkeys(detected_classes))
            results_meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Object detection failed: {exc}"
            self._set_error(err)
            results_meta["error"] = err
            results_meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, results_meta
