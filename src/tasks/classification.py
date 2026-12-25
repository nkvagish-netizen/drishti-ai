"""
Image Classification task using YOLOv8-cls.

Runs image classification and displays the top-5 predictions
with a visual probability bar overlay.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import YOLO_CLASSIFICATION_MODEL
from src.tasks.base_task import BaseTask
from src.tasks.device_utils import (
    load_yolo_model,
    run_yolo_inference,
    select_torch_device,
)


class ClassificationTask(BaseTask):
    """YOLOv8-cls image classification task."""

    def __init__(self) -> None:
        self._model = None
        self._last_error: Optional[str] = None
        self._preferred_device: Optional[str] = None
        self._top_k: int = 5

    def get_execution_device(self) -> str:
        """Return the active inference device selected for this YOLO task."""
        return select_torch_device(self._preferred_device)

    def _load_model(self):
        if self._model is None:
            model, err = load_yolo_model(YOLO_CLASSIFICATION_MODEL)
            if err is not None:
                self._set_error(err)
            else:
                self._clear_error()
            self._model = model
        return self._model

    def get_name(self) -> str:
        return "Image Classification"

    def get_icon(self) -> str:
        return "🏷️"

    def get_description(self) -> str:
        return "Classify the entire frame into ImageNet categories (YOLOv8-cls)."

    def get_settings(self) -> None:
        self._top_k = st.sidebar.slider(
            "Top-K predictions", 1, 10, 5, 1, key="cls_topk"
        )

    @staticmethod
    def _format_class_name(raw_name: str) -> str:
        """Convert ImageNet underscore labels into readable display names."""
        return str(raw_name).replace("_", " ").strip()

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._load_model()
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"top_class": None, "predictions": []}

        if model is None:
            err = self.get_last_error() or "Classification model failed to load."
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, meta

        try:
            results, actual_device = run_yolo_inference(
                model,
                annotated,
                preferred_device=self._preferred_device,
            )
            meta["device"] = actual_device
            res = results[0]

            if res.probs is not None:
                probs_raw = res.probs.data
                probs = (
                    probs_raw.cpu().numpy()
                    if hasattr(probs_raw, "cpu")
                    else np.asarray(probs_raw)
                )
                names = res.names or {}
                top_k = max(1, min(int(self._top_k), len(probs)))
                top_indices = probs.argsort()[::-1][:top_k]

                preds = [
                    (self._format_class_name(names.get(int(i), str(i))), float(probs[i]))
                    for i in top_indices
                ]
                meta["top_class"] = preds[0][0] if preds else None
                if preds:
                    meta["top_confidence"] = f"{preds[0][1]:.1%}"
                meta["predictions"] = [f"{lbl} ({prob:.1%})" for lbl, prob in preds]

                # Adaptive overlay sizing so bars and labels stay inside small images
                h, w = annotated.shape[:2]
                margin = max(4, min(10, w // 25, h // 25))
                avail_w = max(16, w - 2 * margin)
                avail_h = max(16, h - 2 * margin)

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = max(0.32, min(0.55, min(w / 440.0, h / 260.0)))
                (_, th), baseline = cv2.getTextSize("Ag", font, font_scale, 1)
                bar_h = max(14, th + baseline + 6)
                gap = max(2, min(6, bar_h // 4))
                max_rows = max(1, (avail_h + gap) // (bar_h + gap))

                bar_w = min(300, avail_w)
                x_start = margin
                y_start = margin

                for rank, (label, prob) in enumerate(preds[:max_rows]):
                    y = y_start + rank * (bar_h + gap)
                    y2 = min(h - 1, y + bar_h - 1)
                    if y >= h - 2 or y2 <= y:
                        break
                    x2 = min(w - 1, x_start + bar_w - 1)
                    prob_clamped = max(0.0, min(1.0, prob))
                    filled = min(x2, x_start + max(0, int(round(prob_clamped * (x2 - x_start)))))

                    cv2.rectangle(annotated, (x_start, y), (x2, y2), (45, 45, 45), -1)
                    if filled > x_start:
                        cv2.rectangle(annotated, (x_start, y), (filled, y2), (0, 200, 100), -1)

                    max_text_w = max(8, (x2 - x_start) - 6)
                    short_lbl = label[:28]
                    text = f"{short_lbl}: {prob_clamped:.1%}"
                    (tw, _), _ = cv2.getTextSize(text, font, font_scale, 1)
                    while tw > max_text_w and len(short_lbl) > 2:
                        short_lbl = short_lbl[:-1]
                        text = f"{short_lbl}.. {prob_clamped:.1%}"
                        (tw, _), _ = cv2.getTextSize(text, font, font_scale, 1)
                    if tw > max_text_w:
                        text = f"{prob_clamped:.0%}"
                        (tw, _), _ = cv2.getTextSize(text, font, font_scale, 1)

                    if tw <= max_text_w + 4:
                        text_y = min(y2 - 2, max(y + th, y + (bar_h + th) // 2 - 1))
                        cv2.putText(
                            annotated,
                            text,
                            (min(w - 1, x_start + 4), text_y),
                            font,
                            font_scale,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Image classification failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
