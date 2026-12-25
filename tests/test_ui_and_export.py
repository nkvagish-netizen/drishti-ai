"""
Focused Phase 2.6 tests for DRISHTI AI UI/UX architecture, taxonomy, exports,
and Streamlit application smoke workflows.
"""

import json
import os
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from config import APP_DESCRIPTION, APP_NAME, TASK_CATEGORIES
from src.exporters import (
    VideoExportRecorder,
    build_combined_grid_image,
    build_inference_metadata_json,
    encode_annotated_image_png,
)
from src.task_manager import get_task_list
from src.ui import (
    find_category_for_task,
    get_system_status,
    get_task_category_map,
)


def _sample_bgr(h: int = 80, w: int = 120, color=(20, 80, 140)) -> np.ndarray:
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.rectangle(img, (10, 10), (w - 10, h - 10), (240, 240, 240), 2)
    return img


def test_brand_identity_and_task_categories_cover_all_11_tasks():
    assert APP_NAME == "DRISHTI AI"
    assert APP_DESCRIPTION == "Intelligent Computer Vision Studio"

    tasks = get_task_list()
    assert len(tasks) == 11

    grouped = get_task_category_map(tasks)
    assert list(grouped.keys()) == [
        "Detection and Segmentation",
        "Human Understanding",
        "Image Intelligence",
    ]
    assert [t.get_name() for t in grouped["Detection and Segmentation"]] == [
        "Object Detection",
        "Instance Segmentation",
        "Semantic Segmentation",
    ]
    assert [t.get_name() for t in grouped["Human Understanding"]] == [
        "Pose Estimation",
        "Face Detection",
        "Face Mesh",
        "Hand Tracking",
    ]
    assert [t.get_name() for t in grouped["Image Intelligence"]] == [
        "Image Classification",
        "Edge Detection",
        "Optical Flow",
        "Style Transfer",
    ]
    assert find_category_for_task("Optical Flow") == "Image Intelligence"
    assert find_category_for_task("Pose Estimation") == "Human Understanding"


def test_get_system_status_reports_authentic_cpu_fallback_when_cuda_disabled():
    with patch("src.ui.select_torch_device", return_value="cpu"), patch(
        "torch.cuda.is_available", return_value=False
    ):
        status = get_system_status("Image File Upload")

    assert status["cuda_available"] is False
    assert status["selected_device"] == "cpu"
    assert status["active_source"] == "Image File Upload"
    assert "CPU" in status["gpu_name"]


def test_encode_annotated_image_png_and_combined_grid_canvas():
    f1 = _sample_bgr(80, 120, (10, 30, 60))
    f2 = _sample_bgr(100, 140, (60, 30, 10))

    png = encode_annotated_image_png(f1)
    assert isinstance(png, bytes)
    decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == f1.shape

    assert encode_annotated_image_png(None) is None
    assert encode_annotated_image_png(np.empty((0, 0, 3), dtype=np.uint8)) is None

    grid = build_combined_grid_image(
        [
            ("Object Detection", f1, {"detections": 1}),
            ("Edge Detection", f2, {"algorithm": "Canny"}),
        ],
        num_cols=2,
    )
    assert grid is not None
    assert grid.ndim == 3 and grid.shape[2] == 3
    assert grid.shape[0] > 100 and grid.shape[1] >= 280


def test_build_inference_metadata_json_serializes_numpy_without_fabrication():
    raw_meta = {
        "detections": np.int64(2),
        "confidence": np.float32(0.875),
        "classes": ["person"],
        "status": "ok",
    }
    raw_json = build_inference_metadata_json(
        task_name="Object Detection",
        device="cuda:0",
        input_source="Image File Upload",
        metadata=raw_meta,
        mode="single",
        fps=24.567,
        timestamp="2026-12-25T00:00:00+00:00",
    )
    parsed = json.loads(raw_json)
    assert parsed["platform"] == "DRISHTI AI"
    assert parsed["task_name"] == "Object Detection"
    assert parsed["processing_device"] == "cuda:0"
    assert parsed["input_source"] == "Image File Upload"
    assert parsed["measured_fps"] == 24.57
    assert parsed["inference_metadata"]["detections"] == 2
    assert parsed["inference_metadata"]["classes"] == ["person"]


def test_video_export_recorder_writes_readable_video_and_cleans_up():
    rec = VideoExportRecorder(fps=12.0, max_frames=3)
    f = _sample_bgr(96, 128, (30, 60, 90))

    assert rec.write_frame(f) is True
    assert rec.write_frame(_sample_bgr(120, 160)) is True  # mismatched frame auto-resizes
    assert rec.write_frame(f) is True
    assert rec.write_frame(f) is False  # respects bounded max_frames
    assert rec.truncated is True
    assert rec.frame_count == 3

    video_bytes = rec.finalize_bytes()
    assert isinstance(video_bytes, bytes) and len(video_bytes) > 100
    assert rec.finalize_bytes() == video_bytes  # idempotent cached return
    tmp_path = rec._path
    assert tmp_path and os.path.exists(tmp_path)

    # Writing a new frame after finalization replaces and unlinks old temp file cleanly
    assert rec.write_frame(f) is True
    assert rec._path != tmp_path
    assert not os.path.exists(tmp_path)
    new_path = rec._path

    rec.close()
    rec.close()  # idempotent
    assert not os.path.exists(tmp_path)
    assert not os.path.exists(new_path)


def test_streamlit_apptest_overview_workspace_and_combined_empty_state():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception

    # Default view renders DRISHTI AI Overview Dashboard with 11 task cards + 2 CTAs
    btn_keys = [b.key for b in at.button]
    assert "dash_enter_single" in btn_keys
    assert "dash_enter_combined" in btn_keys
    assert "dash_open_Object Detection" in btn_keys
    assert "dash_open_Style Transfer" in btn_keys

    # Clicking "Open Edge Detection" enters Workspace in Single-Task mode cleanly
    open_edge = next(b for b in at.button if b.key == "dash_open_Edge Detection")
    open_edge.click().run()
    assert not at.exception
    assert at.session_state["drishti_view"] == "Workspace"
    assert at.session_state["drishti_exec_mode"] == "Single Task"
    assert at.session_state["drishti_task_radio"] == "Edge Detection"

    # Switching to Combined Mode with 0 selected tasks renders graceful empty state
    at.radio(key="drishti_exec_mode").set_value("Combined Mode").run()
    assert not at.exception
    assert at.session_state["drishti_exec_mode"] == "Combined Mode"

    # Selecting 2 tasks in Combined Grid Mode + injected frame renders Grid + Export Results
    sample = _sample_bgr(80, 120, (30, 50, 70))
    at.checkbox(key="cb_🔍 Object Detection").set_value(True)
    at.checkbox(key="cb_📐 Edge Detection").set_value(True)
    with patch("src.input_handler.get_live_webcam_frame", return_value=(sample, False)):
        at.run()
    assert not at.exception
    # Verify Combined Grid processed the frame and rendered the Export Results expander!
    assert "_cv_stream_token" in at.session_state
    assert "Export Results" in [e.label for e in at.expander]

    # Switching to Single Task + Image Upload runs inference cleanly without exception
    at.radio(key="drishti_exec_mode").set_value("Single Task").run()
    at.radio(key="input_source").set_value("🖼️ Image Upload").run()
    assert not at.exception
    with patch("src.input_handler.get_uploaded_image", return_value=sample):
        at.run()
    assert not at.exception
    assert at.session_state["_cv_stream_token"] == ("🖼️ Image Upload", None)

    # Back to Overview releases standby cleanly and renders brand dashboard again
    at.radio(key="drishti_view").set_value("Overview").run()
    assert not at.exception
    assert "dash_enter_single" in [b.key for b in at.button]


def test_overview_navigation_releases_video_recorder_webcam_and_mediapipe_resources(tmp_path):
    from streamlit.testing.v1 import AppTest

    from src.input_handler import (
        VID_CAP_KEY,
        VID_PLAY_KEY,
        VID_TMP_KEY,
        WEBCAM_PLAY_KEY,
        WEBCAM_WORKER_KEY,
    )

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    at.button(key="dash_open_Face Detection").click().run()

    # Seed active video capture + temp video file, export recorder, webcam worker, and MediaPipe task
    tmp_vid = tmp_path / "dummy.mp4"
    tmp_vid.write_bytes(b"0000")

    cap_releases = []

    class _DummyCap:
        def release(self):
            cap_releases.append(True)

    webcam_stops = []

    class _DummyWorker:
        def stop(self):
            webcam_stops.append(True)

    mp_closes = []

    class _DummyDetector:
        def close(self):
            mp_closes.append(True)

    registry = at.session_state["_cv_studio_tasks"]
    fd_task = registry["Face Detection"]
    fd_task._detector = _DummyDetector()

    recorder = VideoExportRecorder(fps=10.0)
    assert recorder.write_frame(_sample_bgr(64, 64)) is True
    rec_path = recorder._path
    assert rec_path and os.path.exists(rec_path)

    at.session_state[VID_CAP_KEY] = _DummyCap()
    at.session_state[VID_TMP_KEY] = str(tmp_vid)
    at.session_state[VID_PLAY_KEY] = False
    at.session_state["_cv_vid_export_recorder"] = recorder
    at.session_state[WEBCAM_WORKER_KEY] = _DummyWorker()
    at.session_state[WEBCAM_PLAY_KEY] = False

    # Switching from Workspace to Overview must release and unlink everything cleanly
    at.radio(key="drishti_view").set_value("Overview").run()
    assert not at.exception
    assert cap_releases == [True]
    assert webcam_stops == [True]
    assert mp_closes == [True]
    assert fd_task._detector is None
    assert not tmp_vid.exists()
    assert not os.path.exists(rec_path)
    assert "_cv_vid_export_recorder" not in at.session_state

    # Staying on Overview across subsequent runs must be idempotent (no double close)
    at.run()
    assert not at.exception
    assert mp_closes == [True]


def test_style_transfer_missing_weight_warning_and_video_eof_cuda_device_label():
    from streamlit.testing.v1 import AppTest

    from src.input_handler import VID_ENDED_KEY, VID_PLAY_KEY
    from src.tasks.object_detection import ObjectDetectionTask

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    at.button(key="dash_open_Style Transfer").click().run()

    # Select an unbundled style ('Candy') without creating models/candy.t7
    at.sidebar.selectbox(key="st_style").set_value("Candy").run()
    assert not at.exception
    warnings = [w.value for w in at.sidebar.warning]
    assert any("candy.t7" in w and "models/" in w for w in warnings)

    # Verify Video Upload EOF status bar retains actual inference device ('CUDA:0')
    sample = _sample_bgr(80, 120, (20, 40, 60))
    at.sidebar.selectbox(key="drishti_category").set_value("Detection and Segmentation").run()
    at.radio(key="drishti_task_radio").set_value("Object Detection").run()
    at.radio(key="input_source").set_value("🎬 Video Upload").run()

    with (
        patch("src.input_handler.get_video_frame", return_value=(sample, True)),
        patch(
            "src.input_handler.read_next_video_frame",
            side_effect=lambda uploaded, state, **kw: (
                state.__setitem__(VID_ENDED_KEY, True),
                state.__setitem__(VID_PLAY_KEY, False),
                (None, False, "✅ Video playback finished.", "finished"),
            )[-1],
        ),
        patch.object(
            ObjectDetectionTask,
            "process",
            return_value=(sample, {"detections": 0, "classes": [], "device": "cuda:0", "status": "ok"}),
        ),
    ):
        at.run()

    assert not at.exception
    html_bodies = " ".join(
        getattr(el, "body", "")
        for blk in at.main.children.values()
        for el in ([blk] + list(getattr(blk, "children", {}).values()))
    )
    assert "Playback Finished" in html_bodies
    assert "Device: CUDA:0" in html_bodies
