"""
Regression tests for live webcam rendering, inline preview delivery,
MediaPipe overlay retention, empty/failed frame handling, webcam stop cleanup,
and accurate CPU vs CUDA device reporting.
"""

import base64
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.input_handler import (
    WEBCAM_LAST_FRAME_ID_KEY,
    WEBCAM_LAST_FRAME_KEY,
    WEBCAM_PLAY_KEY,
    WEBCAM_WORKER_KEY,
    release_live_webcam,
)
from src.tasks.classification import ClassificationTask
from src.tasks.edge_detection import EdgeDetectionTask
from src.tasks.face_detection import FaceDetectionTask
from src.tasks.face_mesh import FaceMeshTask
from src.tasks.hand_tracking import HandTrackingTask
from src.tasks.instance_segmentation import InstanceSegmentationTask
from src.tasks.object_detection import ObjectDetectionTask
from src.tasks.optical_flow import OpticalFlowTask
from src.tasks.pose_estimation import PoseEstimationTask
from src.tasks.semantic_segmentation import SemanticSegmentationTask
from src.tasks.style_transfer import StyleTransferTask
from src.visualization import display_frame, encode_frame_data_uri


def _collect_image_protos(block):
    """Recursively collect Streamlit Image protobufs rendered inside AppTest."""
    found = []
    if type(block).__name__ == "Image":
        found.append(block.proto)
    children = getattr(block, "children", None)
    if isinstance(children, dict):
        for child in children.values():
            found.extend(_collect_image_protos(child))
    return found


def _decode_data_uri(uri: str) -> np.ndarray:
    prefix = "data:image/jpeg;base64,"
    assert uri.startswith(prefix), f"Expected inline JPEG data URI, got {uri[:40]!r}"
    raw = base64.b64decode(uri[len(prefix) :])
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


def _solid_frame(h: int = 120, w: int = 160, color=(25, 25, 25)) -> np.ndarray:
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :] = color
    return img


# ---------------------------------------------------------------------------
# 1 & 2. Live frame & processed MediaPipe output reach Streamlit preview
# ---------------------------------------------------------------------------


def test_display_frame_inline_base64_produces_decodable_jpeg_uri():
    frame = _solid_frame(90, 120, (10, 40, 80))
    cv2.rectangle(frame, (20, 20), (80, 70), (0, 220, 0), -1)

    uri = encode_frame_data_uri(frame)
    assert uri is not None
    decoded = _decode_data_uri(uri)
    assert decoded.shape == frame.shape

    seen = {}

    class _Target:
        def image(self, img, caption=None, width=None):
            seen["img"] = img
            seen["width"] = width

    display_frame(frame, fast_jpeg=True, inline_base64=True, target=_Target())
    assert seen["img"].startswith("data:image/jpeg;base64,")
    assert seen["width"] == "stretch"


def test_live_webcam_frame_and_mediapipe_output_reach_streamlit_preview():
    from streamlit.testing.v1 import AppTest

    frame = _solid_frame(120, 160, (15, 20, 25))
    fake_det = SimpleNamespace(
        score=[0.95],
        location_data=SimpleNamespace(
            relative_bounding_box=SimpleNamespace(xmin=0.2, ymin=0.2, width=0.5, height=0.5),
            relative_keypoints=[SimpleNamespace(x=0.4, y=0.4)],
        ),
    )

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    at.button(key="dash_open_Face Detection").click().run()

    # Patch FaceDetectionTask._load_detector to avoid real TFLite load in headless test
    # and supply a live webcam frame with live_active=False (bounded single pass).
    with patch.object(
        FaceDetectionTask,
        "_load_detector",
        return_value=SimpleNamespace(process=lambda rgb: SimpleNamespace(detections=[fake_det])),
    ), patch("src.input_handler.get_live_webcam_frame", return_value=(frame, False)):
        at.run()

    assert not at.exception
    imgs = _collect_image_protos(at.main)
    assert len(imgs) == 1
    assert len(imgs[0].imgs) == 1
    decoded = _decode_data_uri(imgs[0].imgs[0].url)
    assert decoded.shape == frame.shape
    # Face box/landmark pixels changed significantly vs plain background frame
    diff = np.abs(decoded.astype(int) - frame.astype(int)).mean()
    assert diff > 2.0

    # Metadata caption and CPU device badge must be rendered
    captions = [c.value for c in at.caption]
    assert any("**Faces:** 1" in c for c in captions)
    html_bodies = " ".join(
        getattr(el, "body", "")
        for blk in at.main.children.values()
        for el in ([blk] + list(getattr(blk, "children", {}).values()))
    )
    assert "Device: CPU" in html_bodies


# ---------------------------------------------------------------------------
# 3, 4 & 5. Face Detection, Face Mesh & Hand Tracking retain annotations
# ---------------------------------------------------------------------------


def test_face_detection_annotation_retained_in_output_and_encoded_preview():
    frame = _solid_frame(120, 160, (10, 10, 10))
    fake_det = SimpleNamespace(
        score=[0.91],
        location_data=SimpleNamespace(
            relative_bounding_box=SimpleNamespace(xmin=0.25, ymin=0.25, width=0.5, height=0.5),
            relative_keypoints=[SimpleNamespace(x=0.45, y=0.45), SimpleNamespace(x=0.55, y=0.45)],
        ),
    )
    task = FaceDetectionTask()
    task._detector = SimpleNamespace(process=lambda rgb: SimpleNamespace(detections=[fake_det]))

    out, meta = task.process(frame)
    assert meta == {"faces": 1, "device": "cpu", "status": "ok"}
    # Original input must not be mutated; output must contain green bbox + landmarks
    assert np.all(frame == 10)
    assert np.abs(out.astype(int) - frame.astype(int)).sum() > 5000

    preview = _decode_data_uri(encode_frame_data_uri(out))
    assert np.abs(preview.astype(int) - frame.astype(int)).sum() > 4000


def test_face_mesh_annotation_retained_and_respects_toggles():
    frame = _solid_frame(120, 160, (10, 10, 10))
    lm_list = SimpleNamespace(
        landmark=[
            SimpleNamespace(x=0.25, y=0.25),
            SimpleNamespace(x=0.75, y=0.25),
            SimpleNamespace(x=0.5, y=0.75),
        ]
    )
    task = FaceMeshTask()
    task._face_mesh = SimpleNamespace(process=lambda rgb: SimpleNamespace(multi_face_landmarks=[lm_list]))
    task._mp_fm = SimpleNamespace(
        FACEMESH_TESSELATION=[(0, 1), (1, 2)],
        FACEMESH_CONTOURS=[(0, 2)],
    )
    task._contour_styles = {}

    out, meta = task.process(frame)
    assert meta == {"faces": 1, "device": "cpu", "status": "ok"}
    assert np.abs(out.astype(int) - frame.astype(int)).sum() > 2000

    preview = _decode_data_uri(encode_frame_data_uri(out))
    assert np.abs(preview.astype(int) - frame.astype(int)).sum() > 1500

    # Respects disabling mesh & contours
    task._draw_mesh = False
    task._draw_contours = False
    out_off, meta_off = task.process(frame)
    assert meta_off["faces"] == 1
    assert np.array_equal(out_off, frame)


def test_hand_tracking_annotation_retained_and_respects_toggles():
    frame = _solid_frame(120, 160, (10, 10, 10))
    lm_list = SimpleNamespace(
        landmark=[
            SimpleNamespace(x=0.3, y=0.7),
            SimpleNamespace(x=0.5, y=0.4),
            SimpleNamespace(x=0.7, y=0.3),
        ]
    )
    task = HandTrackingTask()
    task._hands = SimpleNamespace(
        process=lambda rgb: SimpleNamespace(
            multi_hand_landmarks=[lm_list],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Left")])],
        )
    )
    task._mp_hands = SimpleNamespace(HAND_CONNECTIONS=[(0, 1), (1, 2)])
    task._lm_styles = {}
    task._conn_styles = {}

    out, meta = task.process(frame)
    assert meta == {"hands": 1, "handedness": ["Left"], "device": "cpu", "status": "ok"}
    assert np.abs(out.astype(int) - frame.astype(int)).sum() > 2000

    preview = _decode_data_uri(encode_frame_data_uri(out))
    assert np.abs(preview.astype(int) - frame.astype(int)).sum() > 1500

    # Respects landmarks/connections disabled
    task._show_landmarks = False
    task._show_connections = False
    out_off, _ = task.process(frame)
    assert np.array_equal(out_off, frame)


# ---------------------------------------------------------------------------
# 6 & 7. Empty / failed frames & webcam stop resource release
# ---------------------------------------------------------------------------


def test_empty_failed_frames_and_webcam_stop_release_resources():
    assert encode_frame_data_uri(None) is None
    assert encode_frame_data_uri(np.empty((0, 0, 3), dtype=np.uint8)) is None

    fd = FaceDetectionTask()
    fd._detector = SimpleNamespace(process=lambda rgb: SimpleNamespace(detections=None))
    for bad in (None, np.empty((0, 0, 3), dtype=np.uint8)):
        out, meta = fd.process(bad)
        assert out.shape == (480, 640, 3)
        assert meta["status"] == "ok" and meta["faces"] == 0 and meta["device"] == "cpu"

    stopped = []

    class _Worker:
        def stop(self):
            stopped.append(True)

    state = {
        WEBCAM_WORKER_KEY: _Worker(),
        WEBCAM_PLAY_KEY: True,
        WEBCAM_LAST_FRAME_KEY: _solid_frame(),
    }
    release_live_webcam(state)
    assert stopped == [True]
    assert state[WEBCAM_WORKER_KEY] is None
    assert state[WEBCAM_PLAY_KEY] is False
    assert WEBCAM_LAST_FRAME_KEY not in state

    # Stopping in Streamlit returns UI cleanly to Standby without broken image components
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    at.button(key="dash_open_Hand Tracking").click().run()
    assert not at.exception
    assert len(_collect_image_protos(at.main)) == 0


# ---------------------------------------------------------------------------
# Step 6 Verification: CPU vs CUDA Device Reporting
# ---------------------------------------------------------------------------


def test_cpu_tasks_do_not_inherit_global_cuda_device():
    frame = _solid_frame(80, 100, (30, 30, 30))

    with patch("src.tasks.device_utils.select_torch_device", return_value="cuda"):
        for cpu_cls in (
            FaceDetectionTask,
            FaceMeshTask,
            HandTrackingTask,
            EdgeDetectionTask,
            OpticalFlowTask,
            StyleTransferTask,
        ):
            t = cpu_cls()
            assert t.get_execution_device() == "cpu"

        for yolo_cls in (
            ObjectDetectionTask,
            InstanceSegmentationTask,
            SemanticSegmentationTask,
            PoseEstimationTask,
            ClassificationTask,
        ):
            yt = yolo_cls()
            assert yt.get_execution_device() == "cuda"

    # Actual metadata reports device='cpu' for MediaPipe and OpenCV tasks
    ed = EdgeDetectionTask()
    _, ed_meta = ed.process(frame)
    assert ed_meta["device"] == "cpu"

    of = OpticalFlowTask()
    _, of_meta1 = of.process(frame)
    _, of_meta2 = of.process(frame)
    assert of_meta1["device"] == "cpu" and of_meta2["device"] == "cpu"

    st_t = StyleTransferTask()
    st_t._selected_style = "Candy"  # missing local weight -> error path still reports cpu
    _, st_meta = st_t.process(frame)
    assert st_meta["device"] == "cpu"


# ---------------------------------------------------------------------------
# Flicker Root-Cause Regression Tests: Persistent In-Place Streaming
# ---------------------------------------------------------------------------


def test_persistent_streaming_skips_duplicate_and_none_without_rerun_or_clears():
    from streamlit.testing.v1 import AppTest

    frames = [
        _solid_frame(120, 160, (12, 22, 32)),
        _solid_frame(120, 160, (32, 42, 52)),
        _solid_frame(120, 160, (52, 62, 72)),
    ]
    # Poll sequence:
    # 0 (initial get_live_webcam_frame): fid=1, frames[0]
    # 1 (transient None -> keep frame 1 visible, do NOT reprocess)
    # 2 (duplicate fid=1 -> skip reprocess/re-encode)
    # 3 (fid=2, frames[1])
    # 4 (fid=3, frames[2])
    schedule = [
        (frames[0], 1, None),
        (None, 1, None),
        (frames[0], 1, None),
        (frames[1], 2, None),
        (frames[2], 3, None),
    ]

    class _FakeWorker:
        def __init__(self):
            self.idx = 0
            self.running = True

        def is_running(self):
            return self.running

        def read_latest(self, wait_timeout=0.05, last_frame_id=-1):
            item = schedule[min(self.idx, len(schedule) - 1)]
            self.idx += 1
            return item

        def stop(self):
            self.running = False

    fake_det = SimpleNamespace(
        score=[0.95],
        location_data=SimpleNamespace(
            relative_bounding_box=SimpleNamespace(xmin=0.25, ymin=0.25, width=0.5, height=0.5),
            relative_keypoints=[SimpleNamespace(x=0.5, y=0.5)],
        ),
    )

    process_calls = []

    def _fake_process(rgb):
        process_calls.append(int(rgb.mean()))
        return SimpleNamespace(detections=[fake_det])

    encoded_calls = []
    from src import visualization as vis_mod

    orig_display = vis_mod.display_frame
    display_targets = []

    def _spy_display(frame, *args, **kwargs):
        encoded_calls.append(int(frame.mean()))
        display_targets.append(kwargs.get("target"))
        return orig_display(frame, *args, **kwargs)

    worker = _FakeWorker()
    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    at.button(key="dash_open_Face Detection").click().run()

    # Pre-seed active worker and bound stream iterations to 3 unique processed frames
    at.session_state[WEBCAM_WORKER_KEY] = worker
    at.session_state[WEBCAM_PLAY_KEY] = True
    at.session_state[WEBCAM_LAST_FRAME_ID_KEY] = -1
    at.session_state["_drishti_max_stream_frames"] = 3

    with (
        patch.object(
            FaceDetectionTask,
            "_load_detector",
            return_value=SimpleNamespace(process=_fake_process),
        ),
        patch("src.visualization.display_frame", side_effect=_spy_display),
    ):
        at.run()

    assert not at.exception
    # Inference and display executed ONLY for the 3 unique frame IDs (never on None/duplicate)
    assert len(process_calls) == 3
    assert len(encoded_calls) == 3
    # Every displayed update targeted the exact same persistent placeholder instance (no remount)
    assert all(tgt is not None and tgt is display_targets[0] for tgt in display_targets)

    # Final persisted UI tree has one active Image proto holding the last frame (frames[2])
    imgs = _collect_image_protos(at.main)
    assert len(imgs) == 1
    decoded = _decode_data_uri(imgs[0].imgs[0].url)
    assert decoded.shape == frames[2].shape
    # Mean pixel intensity matches final frame + overlay rather than earlier frames or blank black
    assert abs(float(decoded.mean()) - float(frames[2].mean())) < 20.0


def test_combined_grid_streaming_updates_persistent_cell_slots_in_place():
    from streamlit.testing.v1 import AppTest

    frames = [
        _solid_frame(100, 140, (20, 30, 40)),
        _solid_frame(100, 140, (40, 50, 60)),
    ]
    schedule = [
        (frames[0], 1, None),
        (frames[1], 2, None),
    ]

    class _GridWorker:
        def __init__(self):
            self.idx = 0

        def is_running(self):
            return True

        def read_latest(self, wait_timeout=0.05, last_frame_id=-1):
            item = schedule[min(self.idx, len(schedule) - 1)]
            self.idx += 1
            return item

        def stop(self):
            pass

    from src import visualization as vis_mod

    orig_display = vis_mod.display_frame
    per_frame_targets = []

    def _spy_display(frame, *args, **kwargs):
        per_frame_targets.append(kwargs.get("target"))
        return orig_display(frame, *args, **kwargs)

    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    at.button(key="dash_enter_combined").click().run()
    for cb in at.checkbox:
        if cb.label in ("Edge Detection", "Optical Flow"):
            cb.check()
    at.run()
    at.session_state[WEBCAM_WORKER_KEY] = _GridWorker()
    at.session_state[WEBCAM_PLAY_KEY] = True
    at.session_state[WEBCAM_LAST_FRAME_ID_KEY] = -1
    at.session_state["_drishti_max_stream_frames"] = 2

    with patch("src.visualization.display_frame", side_effect=_spy_display):
        at.run()

    assert not at.exception
    # 2 tasks x 2 frames = 4 display updates reusing the exact same 2 cell image targets
    assert len(per_frame_targets) == 4
    assert per_frame_targets[0] is not None
    assert per_frame_targets[1] is not None
    assert per_frame_targets[0] is per_frame_targets[2]
    assert per_frame_targets[1] is per_frame_targets[3]

    imgs = _collect_image_protos(at.main)
    assert len(imgs) == 2
