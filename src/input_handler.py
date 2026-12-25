"""
Input Handler module.

Manages the four input sources for Computer Vision Studio:
  - Live Webcam (threaded latest-frame capture via cv2.VideoCapture)
  - Webcam snapshot (single frame via st.camera_input, processed once per capture)
  - Video upload (validated frame-by-frame playback with safe temp cleanup)
  - Image upload (single frame processing with EXIF orientation & caching)
"""

import hashlib
import os
import sys
import tempfile
import threading
from typing import Any, Callable, MutableMapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from config import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    SUPPORTED_IMAGE_TYPES,
    SUPPORTED_VIDEO_TYPES,
    WEBCAM_INDEX,
)

# ---------------------------------------------------------------------------
# Session-state key constants
# ---------------------------------------------------------------------------
WEBCAM_WORKER_KEY = "_cv_studio_webcam_worker"
WEBCAM_PLAY_KEY = "_cv_studio_webcam_playing"
WEBCAM_INDEX_KEY = "_cv_studio_webcam_active_index"
WEBCAM_LAST_FRAME_ID_KEY = "_cv_studio_webcam_last_fid"
WEBCAM_LAST_FRAME_KEY = "_cv_studio_webcam_last_frame"
WEBCAM_ERROR_KEY = "_cv_studio_webcam_error"

SNAPSHOT_ID_KEY = "_cv_snapshot_id"
SNAPSHOT_FRAME_KEY = "_cv_snapshot_frame"
SNAPSHOT_CACHE_KEY = "_cv_snapshot_result_cache"
SNAPSHOT_ERROR_KEY = "_cv_snapshot_error"

IMG_SIG_KEY = "_cv_img_sig"
IMG_FRAME_KEY = "_cv_img_frame"
IMG_ERROR_KEY = "_cv_img_error"

VID_CAP_KEY = "_cv_studio_cap"
VID_FILE_KEY = "_cv_studio_vid_name"
VID_SIG_KEY = "_cv_studio_vid_sig"
VID_TMP_KEY = "_cv_studio_vid_tmp_path"
VID_PLAY_KEY = "_cv_studio_playing"
VID_FRAMES_READ_KEY = "_cv_studio_vid_frames_read"
VID_ENDED_KEY = "_cv_studio_vid_ended"
VID_ERROR_KEY = "_cv_studio_vid_error"
VID_LAST_FRAME_KEY = "_cv_studio_vid_last_frame"


def _get_state(state: Optional[MutableMapping[str, Any]] = None) -> MutableMapping[str, Any]:
    return state if state is not None else st.session_state


def _uploaded_signature(file_obj: Any, include_digest: bool = False) -> Tuple[Any, ...]:
    """Build a stable identity tuple for a Streamlit UploadedFile or file-like object."""
    name = getattr(file_obj, "name", None)
    size = getattr(file_obj, "size", None)
    file_id = getattr(file_obj, "file_id", None)
    if file_id is not None:
        return (file_id, name, size)
    if include_digest:
        try:
            raw = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            digest = hashlib.sha1(raw).hexdigest()[:16] if raw else ""
            return (name, len(raw) if raw is not None else size, digest)
        except Exception:
            pass
    return (name, size)


def decode_image_file(file_obj: Any) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Decode an uploaded image or snapshot into an EXIF-oriented BGR NumPy array.

    Returns
    -------
    (frame, error_message) : (np.ndarray or None, str or None)
    """
    if file_obj is None:
        return None, None
    try:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        with Image.open(file_obj) as pil_raw:
            pil_img = ImageOps.exif_transpose(pil_raw).convert("RGB")
            rgb = np.asarray(pil_img, dtype=np.uint8)
        if rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
            return None, "Decoded image has invalid dimensions."
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None
    except Exception as exc:
        return None, f"Could not decode image: {exc}"


def _safe_release_capture(cap: Any) -> None:
    """Release an OpenCV VideoCapture object without raising."""
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


def _safe_unlink(path: Optional[str]) -> None:
    """Delete a temporary file path if it exists, ignoring OS removal errors."""
    if path:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def open_camera_capture(
    camera_index: int = WEBCAM_INDEX,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    fallback_indices: Optional[Sequence[int]] = None,
) -> Tuple[Optional[Any], int, Optional[str]]:
    """
    Open an OpenCV VideoCapture cleanly, verifying ``isOpened()``.

    On Windows, tries DirectShow (``cv2.CAP_DSHOW``) before the default backend
    to avoid slow MSMF negotiation stalls. Releases any handle that fails to open.
    """
    candidates = [camera_index]
    if fallback_indices:
        for idx in fallback_indices:
            if idx not in candidates:
                candidates.append(idx)

    backends: Sequence[Optional[int]]
    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        backends = (cv2.CAP_DSHOW, None)
    else:
        backends = (None,)

    for idx in candidates:
        for backend in backends:
            cap = None
            try:
                cap = (
                    cv2.VideoCapture(idx, backend)
                    if backend is not None
                    else cv2.VideoCapture(idx)
                )
                if cap is not None and cap.isOpened():
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    except Exception:
                        pass
                    return cap, idx, None
                _safe_release_capture(cap)
            except Exception:
                _safe_release_capture(cap)

    tried = ", ".join(str(i) for i in candidates)
    return (
        None,
        camera_index,
        f"❌ Could not open webcam (tried camera index: {tried}). "
        "Verify the camera is connected, permitted, and not in use by another app.",
    )


class WebcamCaptureWorker:
    """
    Lightweight background thread that keeps only the latest camera frame.

    Avoids unbounded queues and blocking Streamlit reruns on slow camera I/O,
    and guarantees ``VideoCapture.release()`` in a ``finally`` block on exit.
    """

    def __init__(
        self,
        camera_index: int = WEBCAM_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        fallback_indices: Optional[Sequence[int]] = None,
        max_consecutive_failures: int = 15,
    ) -> None:
        self.camera_index = camera_index
        self.active_index: int = camera_index
        self.width = width
        self.height = height
        self.fallback_indices = fallback_indices
        self.max_consecutive_failures = max(1, max_consecutive_failures)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[Any] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._last_error: Optional[str] = None
        self._running: bool = False

    def is_running(self) -> bool:
        """Return True while the capture worker thread is active."""
        return bool(
            self._running
            and not self._stop_event.is_set()
            and self._thread is not None
            and self._thread.is_alive()
        )

    def start(self) -> Tuple[bool, Optional[str]]:
        """Start the capture worker idempotently without creating duplicates."""
        if self.is_running() and self._cap is not None:
            return True, None

        self.stop()

        cap, actual_idx, err = open_camera_capture(
            camera_index=self.camera_index,
            width=self.width,
            height=self.height,
            fallback_indices=self.fallback_indices,
        )
        if cap is None:
            self._last_error = err
            return False, err

        self._cap = cap
        self.active_index = actual_idx
        self._stop_event.clear()
        self._frame_event.clear()
        with self._lock:
            self._latest_frame = None
            self._frame_id = 0
            self._last_error = None
        self._running = True

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"drishti-webcam-{actual_idx}",
            daemon=True,
        )
        self._thread.start()
        return True, None

    def _capture_loop(self) -> None:
        failures = 0
        try:
            while not self._stop_event.is_set():
                cap = self._cap
                if cap is None or not cap.isOpened():
                    with self._lock:
                        self._last_error = (
                            "❌ Webcam disconnected or unavailable."
                        )
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    failures += 1
                    if failures >= self.max_consecutive_failures:
                        with self._lock:
                            self._last_error = (
                                "⚠️ Webcam stopped producing frames after repeated read errors."
                            )
                        break
                    self._stop_event.wait(0.02)
                    continue

                failures = 0
                with self._lock:
                    self._latest_frame = frame
                    self._frame_id += 1
                    self._last_error = None
                    self._frame_event.set()
        except Exception as exc:
            with self._lock:
                self._last_error = f"❌ Webcam capture error: {exc}"
        finally:
            self._running = False
            cap = self._cap
            self._cap = None
            _safe_release_capture(cap)
            self._frame_event.set()

    def read_latest(
        self,
        wait_timeout: float = 0.05,
        last_frame_id: int = -1,
    ) -> Tuple[Optional[np.ndarray], int, Optional[str]]:
        """
        Return ``(frame_copy, frame_id, error)`` for the latest captured frame.

        Waits briefly (up to *wait_timeout* seconds) when *last_frame_id*
        matches the current frame so consumers avoid spinning or reprocessing
        identical frames.
        """
        if self._running:
            with self._lock:
                needs_wait = (
                    self._frame_id == 0
                    if last_frame_id < 0
                    else self._frame_id == last_frame_id
                )
            if needs_wait:
                self._frame_event.wait(timeout=wait_timeout)

        with self._lock:
            frame = (
                self._latest_frame.copy()
                if self._latest_frame is not None
                else None
            )
            fid = self._frame_id
            err = self._last_error
            if fid != last_frame_id:
                self._frame_event.clear()

        return frame, fid, err

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the capture worker and release the camera idempotently."""
        self._stop_event.set()
        self._frame_event.set()

        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

        cap = self._cap
        self._cap = None
        _safe_release_capture(cap)

        with self._lock:
            self._latest_frame = None
        self._running = False
        self._thread = None


# ---------------------------------------------------------------------------
# Resource cleanup helpers (testable with explicit session state dicts)
# ---------------------------------------------------------------------------


def release_live_webcam(
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Stop any active live webcam worker and clear webcam session state."""
    s = _get_state(state)
    worker = s.get(WEBCAM_WORKER_KEY)
    if worker is not None:
        try:
            worker.stop()
        except Exception:
            pass
    s[WEBCAM_WORKER_KEY] = None
    s[WEBCAM_PLAY_KEY] = False
    s.pop(WEBCAM_INDEX_KEY, None)
    s.pop(WEBCAM_LAST_FRAME_ID_KEY, None)
    s.pop(WEBCAM_LAST_FRAME_KEY, None)
    s.pop(WEBCAM_ERROR_KEY, None)


def release_video_capture(
    state: Optional[MutableMapping[str, Any]] = None,
    keep_last_frame: bool = False,
) -> None:
    """Release uploaded video VideoCapture FIRST, then delete its temp file."""
    s = _get_state(state)
    cap = s.pop(VID_CAP_KEY, None)
    _safe_release_capture(cap)

    tmp_path = s.pop(VID_TMP_KEY, None)
    _safe_unlink(tmp_path)

    s.pop(VID_FILE_KEY, None)
    s.pop(VID_SIG_KEY, None)
    s.pop(VID_FRAMES_READ_KEY, None)
    s[VID_PLAY_KEY] = False
    if not keep_last_frame:
        s.pop(VID_LAST_FRAME_KEY, None)
        s.pop(VID_ENDED_KEY, None)
        s.pop(VID_ERROR_KEY, None)
        s.pop("_cv_last_vid_annotated", None)


def clear_snapshot_cache(
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Clear cached webcam snapshot state."""
    s = _get_state(state)
    for k in (
        SNAPSHOT_ID_KEY,
        SNAPSHOT_FRAME_KEY,
        SNAPSHOT_CACHE_KEY,
        SNAPSHOT_ERROR_KEY,
    ):
        s.pop(k, None)


def clear_uploaded_image_cache(
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Clear cached uploaded image state."""
    s = _get_state(state)
    for k in (IMG_SIG_KEY, IMG_FRAME_KEY, IMG_ERROR_KEY):
        s.pop(k, None)


def cleanup_input_resources(
    active_source: str,
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Release input resources belonging to inactive input sources."""
    s = _get_state(state)
    if active_source != "🎥 Live Webcam":
        release_live_webcam(s)
    if active_source != "🎬 Video Upload":
        release_video_capture(s)
    if active_source != "📹 Webcam":
        clear_snapshot_cache(s)
    if active_source != "🖼️ Image Upload":
        clear_uploaded_image_cache(s)


# ---------------------------------------------------------------------------
# Live Webcam Input
# ---------------------------------------------------------------------------


def get_live_webcam_frame(
    msg_placeholder,
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Stream live latest frames from a system webcam via ``WebcamCaptureWorker``.

    Parameters
    ----------
    msg_placeholder : streamlit.delta_generator.DeltaGenerator
        A Streamlit placeholder used for status / error messages.

    Returns
    -------
    (frame, is_active) : (np.ndarray or None, bool)
        ``frame`` is the latest BGR frame (or last cached frame while camera
        warms up); ``is_active`` is True while the webcam worker is active.
    """
    s = st.session_state
    st.sidebar.markdown("**🎬 Webcam Controls**")
    selected_idx = int(
        st.sidebar.number_input(
            "Camera index",
            min_value=0,
            max_value=10,
            value=WEBCAM_INDEX,
            step=1,
            key="webcam_index",
        )
    )

    existing_worker: Optional[WebcamCaptureWorker] = s.get(WEBCAM_WORKER_KEY)
    prev_idx = s.get(WEBCAM_INDEX_KEY)
    if (
        existing_worker is not None
        and prev_idx is not None
        and prev_idx != selected_idx
    ):
        release_live_webcam(s)
        existing_worker = None

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("▶ Start", key="webcam_start"):
            if existing_worker is not None and existing_worker.is_running():
                s[WEBCAM_PLAY_KEY] = True
            else:
                release_live_webcam(s)
                fallbacks = (0, 1, 2) if selected_idx == WEBCAM_INDEX else None
                worker = WebcamCaptureWorker(
                    camera_index=selected_idx,
                    width=FRAME_WIDTH,
                    height=FRAME_HEIGHT,
                    fallback_indices=fallbacks,
                )
                ok, err = worker.start()
                if ok:
                    s[WEBCAM_WORKER_KEY] = worker
                    s[WEBCAM_PLAY_KEY] = True
                    s[WEBCAM_INDEX_KEY] = selected_idx
                    s[WEBCAM_LAST_FRAME_ID_KEY] = -1
                    s.pop(WEBCAM_ERROR_KEY, None)
                    if worker.active_index != selected_idx:
                        msg_placeholder.info(
                            f"ℹ️ Camera {selected_idx} unavailable; using camera index {worker.active_index}."
                        )
                else:
                    worker.stop()
                    s[WEBCAM_WORKER_KEY] = None
                    s[WEBCAM_PLAY_KEY] = False
                    s[WEBCAM_ERROR_KEY] = err or "❌ Could not open webcam."
                    st.sidebar.error(s[WEBCAM_ERROR_KEY])
    with col2:
        if st.button("⏹ Stop", key="webcam_stop"):
            release_live_webcam(s)

    if WEBCAM_PLAY_KEY not in s:
        s[WEBCAM_PLAY_KEY] = False

    if not s[WEBCAM_PLAY_KEY]:
        if s.get(WEBCAM_ERROR_KEY) and msg_placeholder is not None:
            msg_placeholder.error(s[WEBCAM_ERROR_KEY])
        return None, False

    worker = s.get(WEBCAM_WORKER_KEY)
    if worker is None:
        release_live_webcam(s)
        if msg_placeholder is not None:
            msg_placeholder.error(
                "❌ Webcam not available. "
                "Check that your camera is connected and not in use by another app."
            )
        return None, False

    last_fid = s.get(WEBCAM_LAST_FRAME_ID_KEY, -1)
    frame, fid, err = worker.read_latest(wait_timeout=0.05, last_frame_id=last_fid)

    if err and not worker.is_running():
        release_live_webcam(s)
        s[WEBCAM_ERROR_KEY] = err
        if msg_placeholder is not None:
            msg_placeholder.error(err)
        return None, False

    if frame is None:
        # Transient warm-up / missed read: keep worker alive, avoid freezing loop.
        cached = s.get(WEBCAM_LAST_FRAME_KEY)
        if cached is not None:
            return cached, True
        if err and msg_placeholder is not None:
            msg_placeholder.warning(err)
        return None, True

    s[WEBCAM_LAST_FRAME_ID_KEY] = fid
    s[WEBCAM_LAST_FRAME_KEY] = frame
    return frame, True


# ---------------------------------------------------------------------------
# Snapshot Webcam Input (st.camera_input)
# ---------------------------------------------------------------------------


def get_webcam_snapshot(
    state: Optional[MutableMapping[str, Any]] = None,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[Any, ...]], Optional[str]]:
    """
    Capture and decode a snapshot via ``st.camera_input``, caching decoded bytes
    by snapshot identity so reruns do not repeatedly re-decode the same image.
    """
    s = _get_state(state)
    img_file = st.camera_input("📷 Capture from webcam", label_visibility="collapsed")
    if img_file is None:
        clear_snapshot_cache(s)
        return None, None, None

    snap_id = _uploaded_signature(img_file, include_digest=True)
    if s.get(SNAPSHOT_ID_KEY) == snap_id and s.get(SNAPSHOT_FRAME_KEY) is not None:
        return s[SNAPSHOT_FRAME_KEY], snap_id, s.get(SNAPSHOT_ERROR_KEY)

    frame, err = decode_image_file(img_file)
    s[SNAPSHOT_ID_KEY] = snap_id
    s[SNAPSHOT_FRAME_KEY] = frame
    s[SNAPSHOT_ERROR_KEY] = err
    s.pop(SNAPSHOT_CACHE_KEY, None)
    return frame, snap_id, err


def get_webcam_frame() -> Optional[np.ndarray]:
    """
    Capture a single frame from the webcam using st.camera_input.

    Returns
    -------
    frame : np.ndarray or None
        BGR frame captured from the webcam, or None if unavailable.
    """
    frame, _, err = get_webcam_snapshot()
    if err:
        st.error(err)
    return frame


def process_snapshot_if_new(
    snapshot_id: Any,
    pipeline_signature: Any,
    processor: Callable[[], Any],
    state: Optional[MutableMapping[str, Any]] = None,
) -> Tuple[Any, bool]:
    """
    Run *processor* only when *snapshot_id* or *pipeline_signature* is new.

    Returns
    -------
    (result, executed_now) : (Any, bool)
    """
    s = _get_state(state)
    cache = s.get(SNAPSHOT_CACHE_KEY)
    key = (snapshot_id, pipeline_signature)
    if cache is not None and cache.get("key") == key:
        return cache["result"], False

    result = processor()
    s[SNAPSHOT_CACHE_KEY] = {"key": key, "result": result}
    return result, True


# ---------------------------------------------------------------------------
# Uploaded Image Input
# ---------------------------------------------------------------------------


def get_uploaded_image() -> Optional[np.ndarray]:
    """
    Let the user upload an image file and return it as a cached BGR frame.
    """
    uploaded = st.sidebar.file_uploader(
        "Upload an image",
        type=SUPPORTED_IMAGE_TYPES,
        key="img_uploader",
    )
    if uploaded is None:
        clear_uploaded_image_cache()
        return None

    sig = _uploaded_signature(uploaded, include_digest=False)
    s = st.session_state
    if s.get(IMG_SIG_KEY) == sig and s.get(IMG_FRAME_KEY) is not None:
        return s[IMG_FRAME_KEY]

    frame, err = decode_image_file(uploaded)
    s[IMG_SIG_KEY] = sig
    s[IMG_FRAME_KEY] = frame
    s[IMG_ERROR_KEY] = err
    if err:
        st.sidebar.error(f"❌ {err}")
    return frame


# ---------------------------------------------------------------------------
# Uploaded Video Input
# ---------------------------------------------------------------------------


def _open_uploaded_video(
    uploaded: Any,
    state: MutableMapping[str, Any],
) -> Tuple[Optional[Any], Optional[str]]:
    """
    Write *uploaded* video bytes to a temp file and open an OpenCV VideoCapture.

    Cleans up the temp file immediately if validation or ``VideoCapture.isOpened()``
    fails.
    """
    ext = os.path.splitext(getattr(uploaded, "name", "") or "")[1].lower()
    if not ext or ext.lstrip(".") not in SUPPORTED_VIDEO_TYPES:
        return None, (
            f"❌ Unsupported video format '{ext or 'unknown'}'. "
            f"Supported: {', '.join(SUPPORTED_VIDEO_TYPES)}."
        )

    try:
        if hasattr(uploaded, "seek"):
            uploaded.seek(0)
        raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
    except Exception as exc:
        return None, f"❌ Failed to read uploaded video: {exc}"

    if not raw:
        return None, "❌ Uploaded video file is empty."

    tmp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if cap is None or not cap.isOpened():
            _safe_release_capture(cap)
            _safe_unlink(tmp_path)
            return (
                None,
                "❌ Could not open uploaded video. The file may be corrupt or use an unsupported codec.",
            )

        state[VID_CAP_KEY] = cap
        state[VID_TMP_KEY] = tmp_path
        state[VID_FILE_KEY] = getattr(uploaded, "name", None)
        state[VID_FRAMES_READ_KEY] = 0
        state.pop(VID_ENDED_KEY, None)
        state.pop(VID_ERROR_KEY, None)
        return cap, None
    except Exception as exc:
        _safe_release_capture(cap)
        _safe_unlink(tmp_path)
        return None, f"❌ Failed to initialize video reader: {exc}"


def read_next_video_frame(
    uploaded: Any,
    state: MutableMapping[str, Any],
    play_clicked: bool = False,
    pause_clicked: bool = False,
    restart_clicked: bool = False,
) -> Tuple[Optional[np.ndarray], bool, Optional[str], str]:
    """
    Core testable state machine for uploaded video playback & temp-file cleanup.

    Returns
    -------
    (frame, has_more, message, status)
        ``status`` is one of: ``"no_file"``, ``"error"``, ``"paused"``,
        ``"playing"``, ``"finished"``.
    """
    if uploaded is None:
        release_video_capture(state)
        return None, False, None, "no_file"

    sig = _uploaded_signature(uploaded, include_digest=False)
    if state.get(VID_SIG_KEY) != sig:
        release_video_capture(state)
        state[VID_SIG_KEY] = sig
        _, err = _open_uploaded_video(uploaded, state)
        state[VID_PLAY_KEY] = False
        if err:
            state[VID_ERROR_KEY] = err
            return None, False, err, "error"

    if play_clicked:
        if state.get(VID_CAP_KEY) is None:
            _, err = _open_uploaded_video(uploaded, state)
            if err:
                state[VID_ERROR_KEY] = err
                state[VID_PLAY_KEY] = False
                return None, False, err, "error"
        state[VID_PLAY_KEY] = True
        state.pop(VID_ENDED_KEY, None)

    if pause_clicked:
        state[VID_PLAY_KEY] = False

    if restart_clicked:
        cap = state.get(VID_CAP_KEY)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            state[VID_FRAMES_READ_KEY] = 0
        else:
            release_video_capture(state)
            state[VID_SIG_KEY] = sig
            _, err = _open_uploaded_video(uploaded, state)
            if err:
                state[VID_ERROR_KEY] = err
                state[VID_PLAY_KEY] = False
                return None, False, err, "error"
        state[VID_PLAY_KEY] = True
        state.pop(VID_ENDED_KEY, None)

    if state.get(VID_ERROR_KEY):
        return None, False, state[VID_ERROR_KEY], "error"

    if VID_PLAY_KEY not in state:
        state[VID_PLAY_KEY] = False

    if not state[VID_PLAY_KEY]:
        if state.get(VID_ENDED_KEY):
            return None, False, "✅ Video playback finished.", "finished"
        return None, True, "⏸ Video paused. Press **▶ Play** to start.", "paused"

    cap = state.get(VID_CAP_KEY)
    if cap is None or not cap.isOpened():
        err = "❌ Video capture is closed or unreadable."
        release_video_capture(state, keep_last_frame=True)
        state[VID_ERROR_KEY] = err
        return None, False, err, "error"

    ret, frame = cap.read()
    if not ret or frame is None:
        frames_read = state.get(VID_FRAMES_READ_KEY, 0)
        release_video_capture(state, keep_last_frame=True)
        if frames_read == 0:
            err = "⚠️ Uploaded video produced no readable frames."
            state[VID_ERROR_KEY] = err
            return None, False, err, "error"
        state[VID_ENDED_KEY] = True
        return None, False, "✅ Video playback finished.", "finished"

    state[VID_FRAMES_READ_KEY] = state.get(VID_FRAMES_READ_KEY, 0) + 1
    state[VID_LAST_FRAME_KEY] = frame
    return frame, True, None, "playing"


def get_video_frame(
    video_placeholder,
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Stream frames from an uploaded video file using session state.

    Validates video readability, releases OpenCV capture resources on EOF or
    file changes, and deletes temporary video files once no longer needed.
    """
    uploaded = st.sidebar.file_uploader(
        "Upload a video",
        type=SUPPORTED_VIDEO_TYPES,
        key="vid_uploader",
    )

    play_clicked = False
    pause_clicked = False
    restart_clicked = False
    if uploaded is not None:
        col1, col2, col3 = st.sidebar.columns(3)
        with col1:
            play_clicked = st.button("▶ Play", key="vid_play")
        with col2:
            pause_clicked = st.button("⏸ Pause", key="vid_pause")
        with col3:
            restart_clicked = st.button("⏹ Restart", key="vid_restart")

    frame, has_more, msg, status = read_next_video_frame(
        uploaded=uploaded,
        state=st.session_state,
        play_clicked=play_clicked,
        pause_clicked=pause_clicked,
        restart_clicked=restart_clicked,
    )

    if msg and video_placeholder is not None:
        if status == "error":
            video_placeholder.error(msg)
        elif status == "finished":
            video_placeholder.success(msg)
        else:
            video_placeholder.info(msg)

    return frame, has_more
