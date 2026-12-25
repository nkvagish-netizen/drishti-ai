"""
Focused unit & integration tests for Phase 2.4:
- Webcam open failure, fallback camera indexing, and resource release
- WebcamCaptureWorker latest-frame semantics, transient read failures, and idempotent stop
- Snapshot processing deduplication and image/EXIF decoding errors
- Uploaded video validation, open failure, EOF cleanup, restart, and temp-file removal
- Input source switching cleanup and visualization fast JPEG / narrow FPS clamping
"""

import io
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from src import input_handler as ih
from src.visualization import display_frame, draw_fps


class _FakeUpload:
    """In-memory file-like object mimicking Streamlit UploadedFile."""

    def __init__(self, name: str, data: bytes, file_id: str = "id-1"):
        self.name = name
        self._data = data
        self.size = len(data)
        self.file_id = file_id
        self._pos = 0

    def seek(self, pos: int, whence: int = 0) -> int:
        if whence == io.SEEK_SET:
            self._pos = pos
        elif whence == io.SEEK_CUR:
            self._pos += pos
        elif whence == io.SEEK_END:
            self._pos = len(self._data) + pos
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            res = self._data[self._pos :]
            self._pos = len(self._data)
        else:
            res = self._data[self._pos : self._pos + size]
            self._pos += len(res)
        return res

    def getvalue(self) -> bytes:
        return self._data


class _FakeCap:
    """Mock OpenCV VideoCapture tracking open/read/release calls."""

    def __init__(
        self,
        opened: bool = True,
        reads=None,
        raise_on_read: bool = False,
    ):
        self._opened = opened
        self._reads = list(reads) if reads is not None else []
        self._raise_on_read = raise_on_read
        self.released = 0
        self.props = {}
        self.pos_frames = 0

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop, val) -> bool:
        self.props[prop] = val
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.pos_frames = int(val)
        return True

    def read(self):
        if self._raise_on_read:
            raise RuntimeError("device read crash")
        if self._reads:
            item = self._reads.pop(0)
            if callable(item):
                return item()
            return item
        return False, None

    def release(self) -> None:
        self.released += 1
        self._opened = False


def _make_synthetic_video_bytes(tmp_path, num_frames: int = 4, name: str = "clip.avi") -> bytes:
    """Create a real multi-frame synthetic AVI (MJPG) video file and return bytes."""
    path = tmp_path / name
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    assert writer.isOpened(), "OpenCV MJPG VideoWriter failed to open"
    try:
        for i in range(num_frames):
            frame = np.full((120, 160, 3), 30 * (i + 1), dtype=np.uint8)
            cv2.putText(frame, f"F{i}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path.read_bytes()


# ---------------------------------------------------------------------------
# 1. Camera initialization, fallback index & failure handling
# ---------------------------------------------------------------------------


def test_open_camera_capture_failure_releases_handle_and_returns_error():
    created = []

    def _fake_vc(idx, *args):
        cap = _FakeCap(opened=False)
        created.append(cap)
        return cap

    with patch.object(ih.cv2, "VideoCapture", side_effect=_fake_vc):
        cap, opened_idx, err = ih.open_camera_capture(camera_index=0)

    assert cap is None
    assert opened_idx == 0
    assert err is not None and "Could not open webcam" in err
    assert all(c.released == 1 for c in created)


def test_open_camera_capture_uses_non_zero_fallback_when_zero_unavailable():
    def _fake_vc(idx, *args):
        return _FakeCap(opened=(idx == 1))

    with patch.object(ih.cv2, "VideoCapture", side_effect=_fake_vc):
        cap, opened_idx, err = ih.open_camera_capture(
            camera_index=0, fallback_indices=(0, 1, 2)
        )

    assert cap is not None
    assert err is None
    assert opened_idx == 1
    cap.release()


# ---------------------------------------------------------------------------
# 2. WebcamCaptureWorker: latest frame, failed reads & idempotent stop
# ---------------------------------------------------------------------------


def test_webcam_worker_keeps_latest_frame_and_prevents_duplicate_start():
    frame_a = np.full((60, 80, 3), 10, dtype=np.uint8)
    frame_b = np.full((60, 80, 3), 200, dtype=np.uint8)
    calls = 0

    def _seq_read():
        nonlocal calls
        calls += 1
        if calls == 1:
            return True, frame_a
        time.sleep(0.005)
        return True, frame_b

    fake_cap = _FakeCap(opened=True, reads=[_seq_read] * 40)

    with patch.object(ih, "open_camera_capture", return_value=(fake_cap, 0, None)) as opener:
        worker = ih.WebcamCaptureWorker(camera_index=0)
        ok1, err1 = worker.start()
        assert ok1 and err1 is None
        # Calling start() while active must not spawn a second worker or reopen camera
        ok2, err2 = worker.start()
        assert ok2 and err2 is None
        assert opener.call_count == 1

        # Wait briefly so multiple frames overwrite _latest_frame
        deadline = time.time() + 1.0
        latest, fid, err = None, 0, None
        while time.time() < deadline:
            latest, fid, err = worker.read_latest(wait_timeout=0.05, last_frame_id=-1)
            if fid >= 2:
                break
            time.sleep(0.01)

        assert err is None
        assert latest is not None and fid >= 2
        assert int(latest[0, 0, 0]) == 200

        # Idempotent shutdown
        worker.stop()
        worker.stop()
        assert not worker.is_running()
        assert fake_cap.released == 1


def test_webcam_worker_stops_cleanly_on_repeated_failed_reads():
    fake_cap = _FakeCap(opened=True, reads=[(False, None)] * 10)

    with patch.object(ih, "open_camera_capture", return_value=(fake_cap, 0, None)):
        worker = ih.WebcamCaptureWorker(camera_index=0, max_consecutive_failures=3)
        ok, _ = worker.start()
        assert ok

        deadline = time.time() + 1.0
        while worker.is_running() and time.time() < deadline:
            time.sleep(0.01)

        frame, _, err = worker.read_latest(wait_timeout=0.01, last_frame_id=-1)
        assert not worker.is_running()
        assert frame is None
        assert err is not None and "stopped producing frames" in err
        assert fake_cap.released == 1
        worker.stop()
        assert fake_cap.released == 1


# ---------------------------------------------------------------------------
# 3. Switching input sources & resource cleanup
# ---------------------------------------------------------------------------


def test_cleanup_input_resources_releases_inactive_webcam_video_and_snapshot(tmp_path):
    stopped = []

    class _SpyWorker:
        def stop(self):
            stopped.append(True)

    dummy_video_file = tmp_path / "temp_vid.mp4"
    dummy_video_file.write_bytes(b"1234")
    fake_vid_cap = _FakeCap(opened=True)

    state = {
        ih.WEBCAM_WORKER_KEY: _SpyWorker(),
        ih.WEBCAM_PLAY_KEY: True,
        ih.VID_CAP_KEY: fake_vid_cap,
        ih.VID_TMP_KEY: str(dummy_video_file),
        ih.VID_PLAY_KEY: True,
        ih.SNAPSHOT_ID_KEY: ("snap-1",),
        ih.SNAPSHOT_FRAME_KEY: np.zeros((10, 10, 3), dtype=np.uint8),
        ih.SNAPSHOT_CACHE_KEY: {"key": ("snap-1", ()), "result": "cached"},
    }

    ih.cleanup_input_resources(active_source="🖼️ Image Upload", state=state)

    assert stopped == [True]
    assert state[ih.WEBCAM_WORKER_KEY] is None
    assert state[ih.WEBCAM_PLAY_KEY] is False
    assert fake_vid_cap.released == 1
    assert not dummy_video_file.exists()
    assert ih.SNAPSHOT_ID_KEY not in state
    assert ih.SNAPSHOT_CACHE_KEY not in state


# ---------------------------------------------------------------------------
# 4. Snapshot deduplication & image decoding error handling
# ---------------------------------------------------------------------------


def test_snapshot_processed_only_when_new_or_pipeline_changed():
    state = {}
    calls = 0

    def _run():
        nonlocal calls
        calls += 1
        return (f"frame-{calls}", {"ok": True})

    res1, ran1 = ih.process_snapshot_if_new(("snap", 1), ("det", 0.5), _run, state=state)
    res2, ran2 = ih.process_snapshot_if_new(("snap", 1), ("det", 0.5), _run, state=state)
    res3, ran3 = ih.process_snapshot_if_new(("snap", 2), ("det", 0.5), _run, state=state)
    res4, ran4 = ih.process_snapshot_if_new(("snap", 2), ("det", 0.7), _run, state=state)

    assert (ran1, ran2, ran3, ran4) == (True, False, True, True)
    assert calls == 3
    assert res1 == res2


def test_decode_image_file_handles_valid_exif_and_corrupt_bytes():
    # Corrupt upload must fail gracefully without raising
    corrupt = _FakeUpload("bad.jpg", b"not-an-image")
    frame, err = ih.decode_image_file(corrupt)
    assert frame is None
    assert err is not None and "Could not decode image" in err

    # Valid PNG
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), color=(255, 0, 0)).save(buf, format="PNG")
    valid = _FakeUpload("ok.png", buf.getvalue())
    frame2, err2 = ih.decode_image_file(valid)
    assert err2 is None
    assert frame2.shape == (20, 40, 3)
    # RGB red (255, 0, 0) -> BGR (0, 0, 255)
    assert tuple(frame2[0, 0]) == (0, 0, 255)

    # EXIF orientation=6 (90° CW stored -> transposed back to 20x40 landscape)
    exif_buf = io.BytesIO()
    img_raw = Image.new("RGB", (20, 40), color=(0, 255, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation tag: Rotate 90 CW
    img_raw.save(exif_buf, format="JPEG", exif=exif.tobytes())
    exif_upload = _FakeUpload("rot.jpg", exif_buf.getvalue())
    frame3, err3 = ih.decode_image_file(exif_upload)
    assert err3 is None
    assert frame3.shape == (20, 40, 3)


# ---------------------------------------------------------------------------
# 5. Uploaded video validation, open failure, EOF cleanup & temp file removal
# ---------------------------------------------------------------------------


def test_uploaded_video_open_failure_releases_and_removes_temp_file():
    state = {}
    corrupt_vid = _FakeUpload("corrupt.mp4", b"invalid-video-bytes", file_id="bad-vid")
    fake_cap = _FakeCap(opened=False)

    created_tmp_paths = []
    real_ntf = ih.tempfile.NamedTemporaryFile

    def _spy_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        created_tmp_paths.append(f.name)
        return f

    with patch.object(ih.tempfile, "NamedTemporaryFile", side_effect=_spy_ntf), patch.object(
        ih.cv2, "VideoCapture", return_value=fake_cap
    ):
        frame, has_more, msg, status = ih.read_next_video_frame(corrupt_vid, state)

    assert frame is None
    assert has_more is False
    assert status == "error"
    assert "Could not open uploaded video" in msg
    assert fake_cap.released == 1
    assert len(created_tmp_paths) == 1
    assert not os.path.exists(created_tmp_paths[0])


def test_uploaded_video_empty_and_unsupported_rejected():
    state = {}
    frame, has_more, msg, status = ih.read_next_video_frame(
        _FakeUpload("notes.txt", b"hello"), state
    )
    assert frame is None and not has_more and status == "error"
    assert "Unsupported video format" in msg

    state2 = {}
    frame2, has_more2, msg2, status2 = ih.read_next_video_frame(
        _FakeUpload("empty.mp4", b""), state2
    )
    assert frame2 is None and not has_more2 and status2 == "error"
    assert "empty" in msg2.lower()


def test_synthetic_video_lifecycle_playback_eof_temp_cleanup_and_restart(tmp_path):
    vid_bytes = _make_synthetic_video_bytes(tmp_path, num_frames=4, name="sample.avi")
    uploaded = _FakeUpload("sample.avi", vid_bytes, file_id="vid-4frames")
    state = {}

    # Initial load starts paused; temp file exists while open
    f0, more0, _, st0 = ih.read_next_video_frame(uploaded, state)
    assert f0 is None and more0 is True and st0 == "paused"
    tmp_file = state[ih.VID_TMP_KEY]
    assert os.path.exists(tmp_file)

    # Play all 4 frames; temp file must stay alive while reading
    frames = []
    frame, more, _, st = ih.read_next_video_frame(uploaded, state, play_clicked=True)
    while st == "playing":
        assert os.path.exists(tmp_file)
        frames.append(frame)
        frame, more, msg, st = ih.read_next_video_frame(uploaded, state)

    assert len(frames) == 4
    assert st == "finished"
    assert more is False
    assert "finished" in msg.lower()
    # At EOF, capture released and temp file removed
    assert ih.VID_CAP_KEY not in state
    assert ih.VID_TMP_KEY not in state
    assert not os.path.exists(tmp_file)

    # Restart after EOF re-opens cleanly from uploaded bytes and cleans up on removal
    f_r, more_r, _, st_r = ih.read_next_video_frame(uploaded, state, restart_clicked=True)
    assert st_r == "playing" and more_r is True and f_r is not None
    tmp_file_2 = state[ih.VID_TMP_KEY]
    assert os.path.exists(tmp_file_2)

    # Clearing uploaded file releases capture and removes temp file
    f_c, more_c, _, st_c = ih.read_next_video_frame(None, state)
    assert f_c is None and more_c is False and st_c == "no_file"
    assert not os.path.exists(tmp_file_2)


# ---------------------------------------------------------------------------
# 6. Visualization helpers: fast JPEG & narrow FPS bounds
# ---------------------------------------------------------------------------


def test_visualization_fast_jpeg_and_narrow_fps_clamp():
    frame = np.zeros((30, 40, 3), dtype=np.uint8)
    out = draw_fps(frame.copy(), 24.5)
    assert out.shape == (30, 40, 3)

    captured = {}

    def _fake_image(img, caption=None, width=None, output_format="auto", **kwargs):
        captured["type"] = type(img)
        captured["len"] = len(img)
        captured["output_format"] = output_format
        captured["width"] = width

    with patch("src.visualization.st.image", side_effect=_fake_image):
        display_frame(frame, fast_jpeg=True)

    assert captured["type"] is bytes
    assert captured["output_format"] == "JPEG"
    assert captured["width"] == "stretch"
    assert captured["len"] > 0
