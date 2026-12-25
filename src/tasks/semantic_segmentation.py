"""
Semantic Segmentation task using YOLOv8-seg.

Applies a per-class colormap to produce a semantic segmentation overlay
where all instances of the same class share the same color.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import DEFAULT_CONFIDENCE, YOLO_SEGMENTATION_MODEL
from src.tasks.base_task import BaseTask
from src.tasks.device_utils import (
    extract_aligned_binary_masks,
    load_yolo_model,
    run_yolo_inference,
    select_torch_device,
)

_COLORMAPS = {
    "Viridis (default)": cv2.COLORMAP_VIRIDIS,
    "Jet": cv2.COLORMAP_JET,
    "HSV": cv2.COLORMAP_HSV,
    "Hot": cv2.COLORMAP_HOT,
    "Cool": cv2.COLORMAP_COOL,
    "Rainbow": cv2.COLORMAP_RAINBOW,
    "Ocean": cv2.COLORMAP_OCEAN,
}


class SemanticSegmentationTask(BaseTask):
    """YOLOv8-seg semantic segmentation (per-class colormap) task."""

    def __init__(self) -> None:
        self._model = None
        self._last_error: Optional[str] = None
        self._preferred_device: Optional[str] = None
        self._confidence: float = DEFAULT_CONFIDENCE
        self._opacity: float = 0.5
        self._colormap_name: str = "Viridis (default)"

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
        return "Semantic Segmentation"

    def get_icon(self) -> str:
        return "🧬"

    def get_description(self) -> str:
        return "Color-code regions by class using a configurable colormap."

    def get_settings(self) -> None:
        self._confidence = st.sidebar.slider(
            "Confidence threshold", 0.0, 1.0, DEFAULT_CONFIDENCE, 0.05,
            key="sem_conf",
        )
        self._opacity = st.sidebar.slider(
            "Overlay opacity", 0.0, 1.0, 0.5, 0.05, key="sem_opacity"
        )
        self._colormap_name = st.sidebar.selectbox(
            "Colormap", list(_COLORMAPS.keys()), key="sem_colormap"
        )

    @staticmethod
    def _class_to_colormap_index(cls_id: int) -> int:
        """
        Map zero-based COCO class IDs deterministically into 1..255.

        Reserves 0 strictly for background so class 0 ('person') never collides
        with background, and uses a coprime stride (37 mod 255) to spread
        adjacent COCO classes apart across OpenCV colormaps without collisions.
        """
        return 1 + ((int(cls_id) * 37 + 17) % 255)

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"classes_found": []}

        if model is None:
            err = self.get_last_error() or "Semantic segmentation model failed to load."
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

            # 0 is strictly reserved for unsegmented background; predicted classes use 1..255.
            class_map = np.zeros((h, w), dtype=np.uint8)
            classes_found = set()

            binary_masks = extract_aligned_binary_masks(
                res.masks, (h, w), threshold=0.5
            )
            if binary_masks is not None and len(binary_masks) > 0:
                boxes = res.boxes
                segments = []
                for i, mask_u8 in enumerate(binary_masks):
                    mask_bool = mask_u8.astype(bool)
                    if not mask_bool.any():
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
                    segments.append((conf, cls_id, mask_bool))

                # Apply lowest-confidence segments first so higher-confidence
                # class predictions win overlapping pixels deterministically.
                segments.sort(key=lambda item: item[0])
                for _, cls_id, mask_bool in segments:
                    class_map[mask_bool] = self._class_to_colormap_index(cls_id)
                    if cls_id in names:
                        classes_found.add(names[cls_id])
                    else:
                        classes_found.add(f"class_{cls_id}")

            fg_mask = class_map > 0
            if fg_mask.any() and self._opacity > 0.0:
                colormap = _COLORMAPS.get(self._colormap_name, cv2.COLORMAP_VIRIDIS)
                colored = cv2.applyColorMap(class_map, colormap)
                blended = cv2.addWeighted(
                    colored, self._opacity, annotated, 1.0 - self._opacity, 0
                )
                annotated[fg_mask] = blended[fg_mask]

            meta["classes_found"] = sorted(classes_found)
            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Semantic segmentation failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
