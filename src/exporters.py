"""
Export utilities for DRISHTI AI.

Provides lossless PNG image encoding, safe JSON inference metadata
serialization (without fabricating unsupported metrics), and bounded MP4
video recording during uploaded-video processing.
"""

from datetime import datetime, timezone
import json
import os
import tempfile
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


def _json_default(value: Any) -> Any:
    """Convert NumPy scalars, arrays, and Path-like objects for JSON export."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def encode_annotated_image_png(frame: Optional[np.ndarray]) -> Optional[bytes]:
    """Encode a BGR frame to PNG bytes for lossless user download."""
    if (
        frame is None
        or not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
    ):
        return None
    ok, encoded = cv2.imencode(".png", frame)
    return encoded.tobytes() if ok else None


def build_combined_grid_image(
    results: Sequence[Tuple[str, np.ndarray, Dict[str, Any]]],
    num_cols: int = 2,
) -> Optional[np.ndarray]:
    """Stitch multiple Combined Grid frames into a single labeled BGR canvas."""
    if not results:
        return None
    valid = [
        (label, frame)
        for label, frame, _ in results
        if isinstance(frame, np.ndarray) and frame.size > 0 and frame.ndim == 3
    ]
    if not valid:
        return None

    cell_h = max(f.shape[0] for _, f in valid)
    cell_w = max(f.shape[1] for _, f in valid)
    header_h = 28
    pad = 8
    cols = max(1, min(num_cols, len(valid)))
    rows = (len(valid) + cols - 1) // cols

    canvas_h = rows * (cell_h + header_h + pad) + pad
    canvas_w = cols * (cell_w + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), (15, 20, 30), dtype=np.uint8)

    for idx, (label, frame) in enumerate(valid):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + header_h + pad)

        cv2.putText(
            canvas,
            label.encode("ascii", "ignore").decode("ascii").strip() or f"Task {idx + 1}",
            (x0 + 4, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (226, 237, 247),
            1,
            cv2.LINE_AA,
        )
        fh, fw = frame.shape[:2]
        if (fw, fh) != (cell_w, cell_h):
            resized = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        else:
            resized = frame
        canvas[y0 + header_h : y0 + header_h + cell_h, x0 : x0 + cell_w] = resized

    return canvas


def build_inference_metadata_json(
    task_name: str,
    device: str,
    input_source: str,
    metadata: Any,
    mode: str = "single",
    fps: Optional[float] = None,
    timestamp: Optional[str] = None,
) -> str:
    """
    Serialize authentic inference metadata to formatted JSON.

    Only records metrics actually returned by the CV pipeline.
    """
    payload: Dict[str, Any] = {
        "platform": "DRISHTI AI",
        "timestamp_utc": timestamp
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "task_name": task_name,
        "processing_device": device or "unknown",
        "input_source": input_source,
        "inference_metadata": metadata,
    }
    if fps is not None and fps > 0:
        payload["measured_fps"] = round(float(fps), 2)
    return json.dumps(payload, indent=2, default=_json_default)


class VideoExportRecorder:
    """
    Bounded temporary video recorder for exporting processed Video Upload runs.

    Writes frames to a temporary ``.mp4`` (``mp4v``, with ``.avi``/``MJPG`` fallback)
    and guarantees safe release and temporary-file cleanup on reset/close.
    """

    def __init__(self, fps: float = 20.0, max_frames: int = 1800) -> None:
        self.fps = max(1.0, float(fps))
        self.max_frames = max(1, int(max_frames))
        self._writer: Optional[Any] = None
        self._path: Optional[str] = None
        self._ext: str = ".mp4"
        self._mime: str = "video/mp4"
        self._frame_size: Optional[Tuple[int, int]] = None
        self._finalized_bytes: Optional[bytes] = None
        self.frame_count: int = 0
        self.truncated: bool = False
        self.last_error: Optional[str] = None

    @property
    def extension(self) -> str:
        return self._ext

    @property
    def mime_type(self) -> str:
        return self._mime

    def _open_writer(self, width: int, height: int) -> bool:
        for ext, fourcc_str, mime in (
            (".mp4", "mp4v", "video/mp4"),
            (".avi", "MJPG", "video/x-msvideo"),
        ):
            tmp_path = None
            try:
                fd, tmp_path = tempfile.mkstemp(prefix="drishti_export_", suffix=ext)
                os.close(fd)
                fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                writer = cv2.VideoWriter(tmp_path, fourcc, self.fps, (width, height))
                if writer is not None and writer.isOpened():
                    self._writer = writer
                    self._path = tmp_path
                    self._ext = ext
                    self._mime = mime
                    self._frame_size = (width, height)
                    self.last_error = None
                    return True
                if writer is not None:
                    writer.release()
            except Exception as exc:
                self.last_error = str(exc)
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        self.last_error = self.last_error or "Could not initialize VideoWriter."
        return False

    def write_frame(self, frame: Optional[np.ndarray]) -> bool:
        """Append an annotated BGR frame to the export video."""
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
        ):
            return False
        if self._writer is None and self._path is not None:
            # Discard superseded clip before opening a fresh segment after finalization.
            self.close()
        if self.frame_count >= self.max_frames:
            self.truncated = True
            return False

        h, w = frame.shape[:2]
        if self._writer is None:
            if not self._open_writer(w, h):
                return False

        target_w, target_h = self._frame_size or (w, h)
        out_frame = (
            cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            if (w, h) != (target_w, target_h)
            else frame
        )
        if out_frame.dtype != np.uint8:
            out_frame = np.clip(out_frame, 0, 255).astype(np.uint8)
        self._writer.write(out_frame)
        self.frame_count += 1
        return True

    def finalize_bytes(self) -> Optional[bytes]:
        """Release the writer handle cleanly and return recorded video bytes."""
        if self._writer is None and self._finalized_bytes is not None:
            return self._finalized_bytes
        if self.frame_count == 0 or not self._path:
            return None
        if self._writer is not None:
            try:
                self._writer.release()
            finally:
                self._writer = None
        if not os.path.exists(self._path):
            return None
        with open(self._path, "rb") as fh:
            self._finalized_bytes = fh.read()
        return self._finalized_bytes

    def close(self) -> None:
        """Release the VideoWriter and delete any temporary file idempotently."""
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
        path = self._path
        self._path = None
        self._frame_size = None
        self._finalized_bytes = None
        self.frame_count = 0
        self.truncated = False
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass
