"""
Instance Segmentation task using YOLOv8-seg.

Detects objects and draws per-instance color masks with optional contours.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import DEFAULT_CONFIDENCE, SEGMENTATION_PALETTE, YOLO_SEGMENTATION_MODEL
from src.tasks.base_task import BaseTask
from src.tasks.device_utils import (
    extract_aligned_binary_masks,
    load_yolo_model,
    run_yolo_inference,
    select_torch_device,
)


class InstanceSegmentationTask(BaseTask):
    """YOLOv8-seg instance segmentation task."""

    def __init__(self) -> None:
        self._model = None
        self._last_error: Optional[str] = None
        self._preferred_device: Optional[str] = None
        self._confidence: float = DEFAULT_CONFIDENCE
        self._mask_opacity: float = 0.45
        self._show_contours: bool = True
        self._show_labels: bool = True

    def get_execution_device(self) -> str:
        """Return the active inference device selected for this YOLO task."""
        return select_torch_device(self._preferred_device)

    def _load_model(self):
        if self._model is None:
            model, err = load_yolo_model(YOLO_SEGMENTATION_MODEL)
            if err is not None:
                self._set_error(err)
            else:
                self._clear_error()
            self._model = model
        return self._model

    def get_name(self) -> str:
        return "Instance Segmentation"

    def get_icon(self) -> str:
        return "🎭"

    def get_description(self) -> str:
        return "Segment each object instance with a unique color mask (YOLOv8-seg)."

    def get_settings(self) -> None:
        self._confidence = st.sidebar.slider(
            "Confidence threshold", 0.0, 1.0, DEFAULT_CONFIDENCE, 0.05,
            key="seg_conf",
        )
        self._mask_opacity = st.sidebar.slider(
            "Mask opacity", 0.0, 1.0, 0.45, 0.05, key="seg_opacity"
        )
        self._show_contours = st.sidebar.checkbox(
            "Show contours", True, key="seg_contours"
        )
        self._show_labels = st.sidebar.checkbox(
            "Show labels", True, key="seg_labels"
        )

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"instances": 0, "classes": []}

        if model is None:
            err = self.get_last_error() or "Instance segmentation model failed to load."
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
                retina_masks=True,
            )
            meta["device"] = actual_device
            res = results[0]
            names = res.names or {}
            h, w = annotated.shape[:2]

            detected_classes = []
            binary_masks = extract_aligned_binary_masks(
                res.masks, (h, w), threshold=0.5
            )

            if binary_masks is not None and len(binary_masks) > 0:
                boxes = res.boxes
                n_masks = len(binary_masks)
                instances = []

                for i in range(n_masks):
                    mask_u8 = binary_masks[i]
                    if not mask_u8.any():
                        continue

                    cls_id = (
                        int(boxes.cls[i])
                        if boxes is not None and getattr(boxes, "cls", None) is not None and i < len(boxes.cls)
                        else 0
                    )
                    conf = (
                        float(boxes.conf[i])
                        if boxes is not None and getattr(boxes, "conf", None) is not None and i < len(boxes.conf)
                        else 1.0
                    )
                    bbox_clipped = None
                    if boxes is not None and getattr(boxes, "xyxy", None) is not None and i < len(boxes.xyxy):
                        xy = boxes.xyxy[i]
                        bbox_clipped = self._clip_bbox(
                            float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3]), w, h
                        )
                    if bbox_clipped is not None:
                        area = (bbox_clipped[2] - bbox_clipped[0]) * (bbox_clipped[3] - bbox_clipped[1])
                    else:
                        area = int(np.count_nonzero(mask_u8))

                    mask_bool = mask_u8.view(bool)
                    instances.append((conf, -area, i, cls_id, mask_u8, mask_bool, bbox_clipped))

                if instances:
                    # Paint lower-confidence / larger-area instances first so the
                    # highest-confidence foreground instances claim overlaps.
                    instances.sort(key=lambda item: (item[0], item[1]))
                    overlay = annotated.copy()
                    rendered_records = []

                    for conf, _, orig_idx, cls_id, mask_u8, mask_bool, bbox_clipped in instances:
                        color = SEGMENTATION_PALETTE[orig_idx % len(SEGMENTATION_PALETTE)]
                        label = names.get(cls_id, str(cls_id))
                        detected_classes.append(label)
                        overlay[mask_bool] = color
                        rendered_records.append((label, conf, color, mask_u8, mask_bool, bbox_clipped))

                    if self._mask_opacity > 0.0:
                        cv2.addWeighted(
                            overlay,
                            self._mask_opacity,
                            annotated,
                            1.0 - self._mask_opacity,
                            0,
                            dst=annotated,
                        )

                    for label, conf, color, mask_u8, mask_bool, bbox_clipped in rendered_records:
                        if self._show_contours:
                            contours, _ = cv2.findContours(
                                mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            if contours:
                                cv2.drawContours(annotated, contours, -1, color, 2)

                        if self._show_labels:
                            if bbox_clipped is not None:
                                lx1, ly1, _, ly2 = bbox_clipped
                            else:
                                ys, xs = np.nonzero(mask_bool)
                                lx1, ly1, ly2 = int(xs.min()), int(ys.min()), int(ys.max())
                            self._draw_clipped_label(
                                annotated,
                                f"{label} {conf:.2f}",
                                lx1,
                                ly1,
                                color,
                                y2=ly2,
                                font_scale=0.5,
                                thickness=1,
                            )

            meta["instances"] = len(detected_classes)
            meta["classes"] = list(dict.fromkeys(detected_classes))
            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Instance segmentation failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
