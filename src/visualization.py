"""
Visualization helpers for Computer Vision Studio.

Provides utility functions for displaying frames, metadata overlays,
and result grids in the Streamlit UI.
"""

import base64
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR NumPy array to RGB for Streamlit / PIL display."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def encode_frame_data_uri(frame: np.ndarray, quality: int = 82) -> Optional[str]:
    """Encode a BGR frame into an inline ``data:image/jpeg;base64,...`` URI."""
    if (
        frame is None
        or not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or frame.size == 0
    ):
        return None
    ok, encoded = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not ok:
        return None
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def display_frame(
    frame: np.ndarray,
    caption: str = "",
    use_column_width: bool = True,
    fast_jpeg: bool = False,
    inline_base64: bool = False,
    target: Optional[Any] = None,
) -> None:
    """
    Display a BGR frame in Streamlit.

    Parameters
    ----------
    frame : np.ndarray
        BGR image to display.
    caption : str
        Optional caption shown below the image.
    use_column_width : bool
        Stretch image to fill the column width.
    fast_jpeg : bool
        When True, encode BGR frames directly to JPEG to avoid
        BGR->RGB conversion and CPU-heavy PNG serialization in live streams.
    inline_base64 : bool
        When True alongside ``fast_jpeg``, embed the JPEG frame as an inline
        data URI so live reruns never suffer `/media/*.jpg` eviction races.
    target : DeltaGenerator or None
        Optional Streamlit placeholder (e.g. ``frame_placeholder``) to update
        directly without recreating nested container blocks.
    """
    widget = target if target is not None else st
    width_mode = "stretch" if use_column_width else "content"

    if (
        fast_jpeg
        and isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.dtype == np.uint8
    ):
        if inline_base64:
            data_uri = encode_frame_data_uri(frame)
            if data_uri is not None:
                widget.image(
                    data_uri,
                    caption=caption or None,
                    width=width_mode,
                )
                return

        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if ok:
            widget.image(
                encoded.tobytes(),
                caption=caption or None,
                width=width_mode,
                output_format="JPEG",
            )
            return

    rgb = bgr_to_rgb(frame)
    widget.image(rgb, caption=caption or None, width=width_mode)


def display_combined_grid(
    results: List[Tuple[str, np.ndarray, Dict[str, Any]]],
    num_cols: int = 2,
    fast_jpeg: bool = False,
    inline_base64: bool = False,
) -> None:
    """
    Display multiple task results in a responsive grid.

    Parameters
    ----------
    results : list of (label, frame, metadata)
        Output from ``task_manager.run_combined_tasks``.
    num_cols : int
        Number of columns in the grid (default 2).
    fast_jpeg : bool
        Use fast JPEG encoding for live frames.
    """
    cols = st.columns(num_cols)
    for i, (label, frame, meta) in enumerate(results):
        col = cols[i % num_cols]
        with col:
            status_val = str(meta.get("status", "ok")).lower() if isinstance(meta, dict) else "ok"
            badge_color = "#EF4444" if status_val == "error" or meta.get("error") else "#10B981"
            badge_text = "Error" if status_val == "error" or meta.get("error") else "Ready"
            st.markdown(
                f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:0.3rem;'>"
                f"<span style='font-weight:600;font-size:0.9rem;color:#F1F5F9;'>{label}</span>"
                f"<span style='font-size:0.72rem;font-weight:600;color:{badge_color};"
                f"border:1px solid {badge_color}55;border-radius:4px;padding:1px 6px;'>{badge_text}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            display_frame(
                frame,
                fast_jpeg=fast_jpeg,
                inline_base64=inline_base64,
            )
            _render_meta_pills(meta)


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """Draw an FPS counter in the top-right corner."""
    text = f"FPS: {fps:.1f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    h, w = frame.shape[:2]
    x = max(4, w - tw - 12)
    y = 22
    cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + 4), (0, 0, 0), -1)
    cv2.putText(
        frame, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2, cv2.LINE_AA,
    )
    return frame


def render_result_info(
    meta: Dict[str, Any],
    target: Optional[Any] = None,
) -> None:
    """
    Render a compact result info bar below the main frame.

    Displays key metrics from the task metadata dict. Updates *target* directly
    when provided so callers avoid recreating wrapper containers.
    """
    if not meta:
        return

    _render_meta_pills(meta, target=target)


def format_result_info_caption(meta: Dict[str, Any]) -> str:
    """Format task metadata into a compact Markdown caption string."""
    skip_keys = {"status"}
    items = []

    for key, value in meta.items():
        if key in skip_keys:
            continue
        if isinstance(value, (int, float)):
            items.append(f"**{key.replace('_', ' ').title()}:** {value}")
        elif isinstance(value, list) and value:
            items.append(
                f"**{key.replace('_', ' ').title()}:** {', '.join(str(v) for v in value[:5])}"
            )
        elif isinstance(value, str) and value:
            items.append(f"**{key.replace('_', ' ').title()}:** {value}")

    return " · ".join(items)


def _render_meta_pills(
    meta: Dict[str, Any],
    target: Optional[Any] = None,
) -> None:
    """Render metadata as small Streamlit metric / info badges."""
    text = format_result_info_caption(meta)
    if text:
        widget = target if target is not None else st
        widget.caption(text)


def resize_frame(frame: np.ndarray, max_width: int = 1280) -> np.ndarray:
    """Down-scale *frame* to fit within *max_width* while preserving aspect."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    new_w = max_width
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
