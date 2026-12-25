"""
Focused Phase 2.5 tests for CV algorithm accuracy, boundary safety, caching,
and performance optimizations across all 11 tasks.

Uses synthetic images, mocked model outputs, and local offline weights only.
"""

from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.tasks.classification import ClassificationTask
from src.tasks.device_utils import extract_aligned_binary_masks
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


def _solid_frame(h: int = 100, w: int = 120, color=(40, 40, 40)) -> np.ndarray:
    frame = np.empty((h, w, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


# ---------------------------------------------------------------------------
# A. Semantic Segmentation
# ---------------------------------------------------------------------------


def test_semantic_segmentation_class0_distinct_from_background_and_overlap_by_conf():
    frame = _solid_frame(80, 100, color=(15, 25, 35))

    # Mask 0: COCO class 0 ("person") with high conf on left half
    m0 = np.zeros((80, 100), dtype=np.float32)
    m0[10:70, 10:50] = 0.9

    # Mask 1: COCO class 2 ("car") overlapping x=30..50, lower confidence than class 0
    m1 = np.zeros((80, 100), dtype=np.float32)
    m1[10:70, 30:80] = 0.9

    fake_res = SimpleNamespace(
        names={0: "person", 2: "car"},
        masks=SimpleNamespace(data=np.stack([m0, m1])),
        boxes=SimpleNamespace(cls=np.array([0, 2]), conf=np.array([0.92, 0.45])),
    )

    task = SemanticSegmentationTask()
    task._model = object()
    task._opacity = 0.8

    with patch("src.tasks.semantic_segmentation.run_yolo_inference", return_value=([fake_res], "cpu")):
        out, meta = task.process(frame)

    assert meta["status"] == "ok"
    assert meta["classes_found"] == ["car", "person"]

    # Unsegmented background corner must remain untouched
    assert np.array_equal(out[0, 0], frame[0, 0])

    # Class 0 ("person") region must differ visibly from background
    assert not np.array_equal(out[40, 20], frame[40, 20])
    # Higher-confidence class 0 must win over lower-confidence class 2 in overlap (x=40)
    assert np.array_equal(out[40, 40], out[40, 20])
    # Non-overlapping class 2 region (x=65) must have a different color than class 0
    assert not np.array_equal(out[40, 65], out[40, 20])


# ---------------------------------------------------------------------------
# B. Pose Estimation
# ---------------------------------------------------------------------------


def test_pose_confidence_filtering_scaling_and_boundary_guards():
    frame = _solid_frame(100, 100, color=(0, 0, 0))
    # Keypoints in a 50x50 orig_shape so task must scale x2 -> 100x100
    kpts_xy = np.zeros((1, 17, 2), dtype=np.float32)
    kpts_conf = np.zeros((1, 17), dtype=np.float32)

    # Reliable shoulders (indices 5 and 6) -> (10, 20) & (30, 20) -> scaled to (20, 40) & (60, 40)
    kpts_xy[0, 5] = [10.0, 20.0]
    kpts_conf[0, 5] = 0.90
    kpts_xy[0, 6] = [30.0, 20.0]
    kpts_conf[0, 6] = 0.85

    # Unreliable elbow (index 7) well below threshold -> must NOT draw kp or limb (5, 7)
    kpts_xy[0, 7] = [10.0, 40.0]
    kpts_conf[0, 7] = 0.15

    # Out-of-bounds wrist (index 8) -> must NOT raise or draw
    kpts_xy[0, 8] = [80.0, 80.0]  # 160x160 after x2 scale -> out of 100x100
    kpts_conf[0, 8] = 0.95

    fake_res = SimpleNamespace(
        orig_shape=(50, 50),
        keypoints=SimpleNamespace(xy=kpts_xy, conf=kpts_conf),
    )

    task = PoseEstimationTask()
    task._model = object()
    task._confidence = 0.5

    with patch("src.tasks.pose_estimation.run_yolo_inference", return_value=([fake_res], "cpu")):
        out, meta = task.process(frame)

    assert meta["status"] == "ok"
    assert meta["persons"] == 1
    assert meta["keypoints"] == 2
    # Scaled shoulder-to-shoulder midpoint (40, 40) should be drawn in skeleton green
    assert out[40, 40, 1] > 100
    # Unreliable keypoint (20, 80) and its arm connection (20, 60) must stay black
    assert np.array_equal(out[80, 20], np.array([0, 0, 0]))
    assert np.array_equal(out[60, 20], np.array([0, 0, 0]))


# ---------------------------------------------------------------------------
# C. Instance Segmentation
# ---------------------------------------------------------------------------


def test_instance_segmentation_thresholding_overlap_labels_and_contour_skip():
    frame = _solid_frame(120, 160, color=(20, 20, 20))

    # Below-threshold probability mask (<0.5) must NOT draw mask or contour
    weak_mask = np.zeros((60, 80), dtype=np.float32)
    weak_mask[10:30, 10:30] = 0.35

    # Strong mask (>0.5)
    strong_mask = np.zeros((60, 80), dtype=np.float32)
    strong_mask[20:50, 40:70] = 0.92

    fake_res = SimpleNamespace(
        names={2: "car", 0: "person"},
        masks=SimpleNamespace(data=np.stack([weak_mask, strong_mask])),
        boxes=SimpleNamespace(
            cls=np.array([2, 0]),
            conf=np.array([0.88, 0.95]),
            xyxy=np.array([[20, 20, 60, 60], [80, 40, 140, 100]], dtype=np.float32),
        ),
    )

    task = InstanceSegmentationTask()
    task._model = object()
    task._show_contours = False  # Verify contour computation skipped cleanly

    with (
        patch("src.tasks.instance_segmentation.run_yolo_inference", return_value=([fake_res], "cpu")),
        patch("cv2.findContours", side_effect=AssertionError("findContours should be skipped")),
    ):
        out, meta = task.process(frame)

    assert meta["status"] == "ok"
    assert meta["instances"] == 1
    assert meta["classes"] == ["person"]
    # Sub-0.5 weak region at (y=40, x=40) stays untouched
    assert np.array_equal(out[40, 40], frame[40, 40])
    # Strong mask at (y=70, x=110) is blended
    assert not np.array_equal(out[70, 110], frame[70, 110])

    # Also verify extract_aligned_binary_masks handles empty cleanly
    empty = extract_aligned_binary_masks(np.empty((0, 10, 10), dtype=np.float32), (120, 160))
    assert empty.shape == (0, 120, 160)


# ---------------------------------------------------------------------------
# D. Object Detection boundary clipping
# ---------------------------------------------------------------------------


def test_object_detection_clips_boxes_and_labels_at_frame_edges():
    frame = _solid_frame(100, 120, color=(0, 0, 0))

    # Box 0 touches top-right edge (y1=-10, x2=150) — label must still draw inside bounds
    # Box 1 is completely off-screen -> must be skipped
    fake_boxes = [
        SimpleNamespace(
            xyxy=np.array([[75.0, -10.0, 150.0, 45.0]], dtype=np.float32),
            cls=np.array([0]),
            conf=np.array([0.87]),
        ),
        SimpleNamespace(
            xyxy=np.array([[130.0, 110.0, 180.0, 140.0]], dtype=np.float32),
            cls=np.array([1]),
            conf=np.array([0.99]),
        ),
    ]
    fake_res = SimpleNamespace(names={0: "person", 1: "bicycle"}, boxes=fake_boxes)

    task = ObjectDetectionTask()
    task._model = object()

    with patch("src.tasks.object_detection.run_yolo_inference", return_value=([fake_res], "cpu")):
        out, meta = task.process(frame)

    assert meta["status"] == "ok"
    assert meta["detections"] == 1
    assert meta["classes"] == ["person"]
    # Clipped box & top-edge inside-box label must draw pixels near top row without crashing
    assert out[:30, 50:].sum() > 0


# ---------------------------------------------------------------------------
# E. Classification small image presentation & readable metadata
# ---------------------------------------------------------------------------


def test_classification_small_image_and_formatted_metadata():
    small = _solid_frame(72, 96, color=(10, 20, 30))
    probs = np.array([0.05, 0.91, 0.02, 0.01, 0.01], dtype=np.float32)
    fake_res = SimpleNamespace(
        probs=SimpleNamespace(data=probs),
        names={0: "tench", 1: "golden_retriever", 2: "goldfish", 3: "kite", 4: "pug"},
    )

    task = ClassificationTask()
    task._model = object()
    task._top_k = 8  # Exceeds rows that fit in 72px height

    with patch("src.tasks.classification.run_yolo_inference", return_value=([fake_res], "cpu")):
        out, meta = task.process(small)

    assert out.shape == small.shape
    assert meta["status"] == "ok"
    assert meta["top_class"] == "golden retriever"
    assert meta["top_confidence"] == "91.0%"
    assert meta["predictions"][0] == "golden retriever (91.0%)"
    assert not np.array_equal(out, small)


# ---------------------------------------------------------------------------
# F. Edge Detection threshold validation & gradient normalization
# ---------------------------------------------------------------------------


def test_edge_detection_threshold_validation_and_gradient_normalization():
    task = EdgeDetectionTask()
    task._canny_low = 220
    task._canny_high = 30
    task._kernel_size = 4
    params = task.validate_parameters()
    assert params["canny_low"] == 30
    assert params["canny_high"] == 220
    assert params["kernel_size"] in (3, 5)
    assert params["thresholds_adjusted"] is True

    # Subtle ramp where clip(0..255) vs normalize differs cleanly & sharp step doesn't blow out everything
    frame = _solid_frame(80, 100, color=(10, 10, 10))
    frame[:, 50:] = (25, 25, 25)  # Weak edge step of +15 (Sobel magnitude ~60 < 255)

    task._algorithm = "Sobel"
    task._kernel_size = 3
    out_sobel, meta_s = task.process(frame)
    assert meta_s["status"] == "ok"
    # Normalized gradient stretches the peak step edge cleanly to 255
    assert out_sobel.max() == 255
    assert out_sobel[:, :45].max() == 0

    task._algorithm = "Laplacian"
    out_lap, meta_l = task.process(frame)
    assert meta_l["status"] == "ok"
    assert out_lap.max() == 255


# ---------------------------------------------------------------------------
# G. Optical Flow reset & noise-stabilized HSV visualization
# ---------------------------------------------------------------------------


def test_optical_flow_reset_and_static_noise_suppression():
    task = OpticalFlowTask()
    f1 = _solid_frame(80, 100, color=(120, 120, 120))
    out1, meta1 = task.process(f1)
    assert meta1["flow"] == "initialising"
    assert meta1["status"] == "ok"
    assert np.array_equal(out1, f1)

    # Identical / sub-pixel static frame must stay dark instead of magnifying noise
    f2 = f1.copy()
    out2, meta2 = task.process(f2)
    assert meta2["status"] == "ok"
    assert out2.max() == 0

    # Changing scale or calling reset() re-initializes cleanly without stale previous frame
    task._scale = 0.5
    _, meta3 = task.process(f2)
    assert meta3["flow"] == "initialising"

    task.reset()
    assert task._prev_gray is None
    assert task._prev_scale is None


# ---------------------------------------------------------------------------
# H. MediaPipe landmark & bbox boundary handling
# ---------------------------------------------------------------------------


def test_mediapipe_landmark_boundaries_and_face_bbox_clipping():
    frame = _solid_frame(100, 120, color=(0, 0, 0))

    # Face bbox partially outside top-left: xmin=-0.1, width=0.3 => right edge MUST be 0.2 * 120 = 24
    fake_det = SimpleNamespace(
        score=[0.93],
        location_data=SimpleNamespace(
            relative_bounding_box=SimpleNamespace(xmin=-0.1, ymin=-0.1, width=0.3, height=0.4),
            relative_keypoints=[
                SimpleNamespace(x=0.1, y=0.2),      # in-bounds (12, 20)
                SimpleNamespace(x=-0.25, y=0.5),    # out-of-bounds left
                SimpleNamespace(x=1.4, y=0.5),      # out-of-bounds right
                SimpleNamespace(x=float("nan"), y=0.5),
            ],
        ),
    )
    fd = FaceDetectionTask()
    fd._detector = SimpleNamespace(process=lambda rgb: SimpleNamespace(detections=[fake_det]))
    out_fd, meta_fd = fd.process(frame)
    assert meta_fd["status"] == "ok"
    assert meta_fd["faces"] == 1
    # Corrected right bbox edge at x=24 must be drawn (below the label at y=25),
    # while x=36 (old buggy x1+bw=36) stays dark! Meanwhile label badge fits inside top rows.
    assert out_fd[25, 24, 1] > 100
    assert out_fd[25, 36].sum() == 0
    assert out_fd[:20, 10:60].sum() > 0

    # FaceMesh & HandTracking ignore out-of-bounds and NaN landmarks cleanly
    bad_lm_list = SimpleNamespace(
        landmark=[
            SimpleNamespace(x=0.5, y=0.5),
            SimpleNamespace(x=-0.2, y=0.5),
            SimpleNamespace(x=1.5, y=0.5),
            SimpleNamespace(x=0.5, y=float("nan")),
        ]
    )

    fm = FaceMeshTask()
    fm._face_mesh = SimpleNamespace(process=lambda rgb: SimpleNamespace(multi_face_landmarks=[bad_lm_list]))
    fm._mp_fm = SimpleNamespace(FACEMESH_TESSELATION=[(0, 1), (0, 2)], FACEMESH_CONTOURS=[])
    fm._contour_styles = {}
    out_fm, meta_fm = fm.process(frame)
    assert meta_fm["status"] == "ok"
    assert meta_fm["faces"] == 1

    ht = HandTrackingTask()
    ht._hands = SimpleNamespace(
        process=lambda rgb: SimpleNamespace(
            multi_hand_landmarks=[bad_lm_list],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Right")])],
        )
    )
    ht._mp_hands = SimpleNamespace(HAND_CONNECTIONS=[(0, 1), (0, 2)])
    ht._lm_styles = {}
    ht._conn_styles = {}
    out_ht, meta_ht = ht.process(frame)
    assert meta_ht["status"] == "ok"
    assert meta_ht["hands"] == 1
    assert meta_ht["handedness"] == ["Right"]
    # Border columns at x=0 and x=119 must remain black when endpoint (1)/(2) was out of bounds
    assert out_ht[:, 0].sum() == 0
    assert out_ht[:, 119].sum() == 0

    # Cleanup remains idempotent
    fd.close()
    fm.close()
    ht.close()


# ---------------------------------------------------------------------------
# I. Style Transfer no-download inference, caching, and error reporting
# ---------------------------------------------------------------------------


def test_style_transfer_no_download_during_inference_and_caches_local_model():
    task = StyleTransferTask()
    frame = _solid_frame(120, 160, color=(90, 110, 130))

    # Missing style must NOT call requests.get during inference and must fail fast
    task._selected_style = "Candy"
    with patch("requests.get", side_effect=AssertionError("Network download forbidden during inference")):
        out_missing, meta_missing = task.process(frame)
    assert meta_missing["status"] == "error"
    assert "candy.t7" in meta_missing["error"].lower()
    assert not np.array_equal(out_missing, frame)

    # Local Mosaic model loads once and caches across repeated inference & switch back
    task._selected_style = "Mosaic"
    dummy_out = np.zeros((1, 3, 120, 160), dtype=np.float32)

    class _DummyNet:
        def setPreferableBackend(self, _):
            pass

        def setPreferableTarget(self, _):
            pass

        def setInput(self, _):
            pass

        def forward(self):
            return dummy_out

    with patch("cv2.dnn.readNetFromTorch", return_value=_DummyNet()) as mock_read:
        out1, meta1 = task.process(frame)
        assert meta1["status"] == "ok"
        assert mock_read.call_count == 1

        # Calling Candy fails cleanly, switching back to Mosaic MUST reuse _net_cache
        task._selected_style = "Candy"
        task.process(frame)
        task._selected_style = "Mosaic"
        out2, meta2 = task.process(frame)
        assert meta2["status"] == "ok"
        assert mock_read.call_count == 1

    assert out1.shape == frame.shape
    assert out2.shape == frame.shape
    task.close()
    assert task._net is None
    assert task._net_cache == {}
