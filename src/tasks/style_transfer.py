"""
Neural Style Transfer task using OpenCV DNN.

Loads pre-trained local Torch7 style models (.t7) from 'models/' and applies
artistic style to each frame using the fast feed-forward network from Johnson
et al. (2016). Model weights are never downloaded automatically during inference.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import STYLE_MODELS
from src.tasks.base_task import BaseTask

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


class StyleTransferTask(BaseTask):
    """Neural Style Transfer using pre-trained OpenCV DNN models."""

    def __init__(self) -> None:
        self._net = None
        self._net_cache: Dict[str, Any] = {}
        self._current_style: Optional[str] = None
        self._last_error: Optional[str] = None
        self._selected_style: str = list(STYLE_MODELS.keys())[0]

    def close(self) -> None:
        """Release cached OpenCV DNN network references idempotently."""
        self._net = None
        self._current_style = None
        self._net_cache.clear()

    def _model_path_for(self, style_name: str) -> Path:
        """Return the expected local .t7 weight path for *style_name*."""
        filename = f"{style_name.lower().replace(' ', '_')}.t7"
        return Path(_MODELS_DIR) / filename

    def _load_model(self, style_name: str):
        """Load and cache a local style model without downloading during inference."""
        if (
            self._net is not None
            and self._current_style == style_name
        ):
            return self._net

        cached = self._net_cache.get(style_name)
        if cached is not None:
            self._net = cached
            self._current_style = style_name
            self._clear_error()
            return self._net

        url = STYLE_MODELS.get(style_name)
        if not url:
            self._net = None
            self._current_style = None
            self._set_error(f"Unknown style '{style_name}'.")
            return None

        model_path = self._model_path_for(style_name)
        if not model_path.exists():
            self._net = None
            self._current_style = None
            self._set_error(
                f"Local style model '{style_name}' not found at '{model_path}'. "
                f"Download skipped during inference; place '{model_path.name}' from {url} in '{model_path.parent}'."
            )
            return None

        try:
            net = cv2.dnn.readNetFromTorch(str(model_path))
            try:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            except Exception:
                pass
            self._net_cache[style_name] = net
            self._net = net
            self._current_style = style_name
            self._clear_error()
        except Exception as exc:
            self._net = None
            self._current_style = None
            self._set_error(f"Could not load style model '{style_name}': {exc}")

        return self._net

    def get_name(self) -> str:
        return "Style Transfer"

    def get_icon(self) -> str:
        return "🎨"

    def get_description(self) -> str:
        return "Apply artistic neural style transfer (fast feed-forward, OpenCV DNN)."

    def get_settings(self) -> None:
        self._selected_style = st.sidebar.selectbox(
            "Style",
            list(STYLE_MODELS.keys()),
            format_func=lambda s: (
                f"{s} (local ready)"
                if self._model_path_for(s).exists()
                else f"{s} (missing local .t7)"
            ),
            key="st_style",
        )
        expected_path = self._model_path_for(self._selected_style)
        if not expected_path.exists():
            url = STYLE_MODELS.get(self._selected_style, "")
            st.sidebar.warning(
                f"Local weight '{expected_path.name}' not found in `models/`. "
                f"Place it at `{expected_path}` to use this style"
                + (f" (source: {url})." if url else ".")
            )

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        net = self._load_model(self._selected_style)
        annotated = self._ensure_bgr(frame)
        meta: Dict[str, Any] = {"style": self._selected_style, "device": "cpu"}

        if net is None:
            err = self.get_last_error() or "Style model not available."
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)
            return annotated, meta

        try:
            h, w = annotated.shape[:2]
            # Resize for faster inference (style models work at any size)
            target_w = max(1, min(w, 512))
            target_h = max(1, int(round(h * target_w / max(1, w))))

            blob = cv2.dnn.blobFromImage(
                annotated,
                scalefactor=1.0,
                size=(target_w, target_h),
                mean=(103.939, 116.779, 123.680),
                swapRB=False,
                crop=False,
            )
            net.setInput(blob)
            output = net.forward()

            # output shape: (1, 3, H, W)
            output = output.squeeze().transpose(1, 2, 0).astype(np.float32, copy=False)
            output += np.array([103.939, 116.779, 123.680], dtype=np.float32)
            output = np.clip(output, 0, 255).astype(np.uint8)

            # Resize back only when dimensions differ from input
            if output.shape[:2] != (h, w):
                annotated = cv2.resize(output, (w, h))
            else:
                annotated = output
            meta["status"] = "ok"
            self._clear_error()

        except Exception as exc:
            err = f"Style transfer failed: {exc}"
            self._set_error(err)
            meta["error"] = err
            meta["status"] = "error"
            self._render_error_overlay(annotated, err)

        return annotated, meta
