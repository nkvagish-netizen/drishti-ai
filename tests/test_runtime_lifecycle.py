"""
Focused unit tests for Phase 2.3:
- Deterministic CUDA/CPU device selection and actual post-inference reporting
- Explicit model initialization and runtime failure handling
- Idempotent MediaPipe / task resource cleanup (including selective cleanup)
- Combined Mode task failure isolation
"""

import builtins
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.task_manager import (
    cleanup_inactive_tasks,
    reset_tasks,
    run_combined_tasks,
    run_single_task,
)
from src.tasks.base_task import BaseTask
from src.tasks.classification import ClassificationTask
from src.tasks.device_utils import (
    get_actual_yolo_device,
    run_yolo_inference,
    select_torch_device,
)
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


def _sample_frame(h: int = 120, w: int = 160) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[20:80, 30:110] = (100, 150, 200)
    return frame


# ---------------------------------------------------------------------------
# 1. Device selection & actual device verification (mocked)
# ---------------------------------------------------------------------------


def test_select_torch_device_prefers_cuda_without_hardcoded_index():
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    )
    with patch.dict("sys.modules", {"torch": fake_torch}):
        assert select_torch_device("auto") == "cuda"
        assert select_torch_device("cuda") == "cuda"
        assert select_torch_device("cpu") == "cpu"


def test_select_torch_device_falls_back_to_cpu_when_cuda_unavailable():
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    )
    with patch.dict("sys.modules", {"torch": fake_torch}):
        assert select_torch_device("auto") == "cpu"
        assert select_torch_device("cuda") == "cpu"
        assert select_torch_device("cuda:0") == "cpu"


def test_get_actual_yolo_device_reports_real_predictor_device_not_cuda_flag():
    class _Param:
        def __init__(self, dev):
            self.device = dev

    class _Inner:
        def __init__(self, dev):
            self._dev = dev

        def parameters(self):
            return iter([_Param(self._dev)])

    # Even if CUDA is available globally, a predictor whose params live on CPU
    # must be reported as "cpu".
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    )
    model_on_cpu = SimpleNamespace(
        device="cpu",
        predictor=SimpleNamespace(
            device="cuda:0",
            model=SimpleNamespace(device="cpu", model=_Inner("cpu")),
        ),
    )
    with patch.dict("sys.modules", {"torch": fake_torch}):
        assert get_actual_yolo_device(model_on_cpu) == "cpu"

    model_on_cuda = SimpleNamespace(
        device="cpu",
        predictor=SimpleNamespace(
            device="cuda:0",
            model=SimpleNamespace(device="cuda:0", model=_Inner("cuda:0")),
        ),
    )
    assert get_actual_yolo_device(model_on_cuda) == "cuda:0"


def test_run_yolo_inference_passes_selected_device_and_returns_actual_device():
    calls = []

    class _FakeYOLO:
        def __init__(self):
            self.device = "cpu"
            self.predictor = None

        def __call__(self, frame, device=None, verbose=False, **kwargs):
            calls.append((device, verbose, kwargs))
            self.predictor = SimpleNamespace(device="cpu", model=SimpleNamespace(device="cpu"))
            return ["ok"]

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    )
    with patch.dict("sys.modules", {"torch": fake_torch}):
        res, actual_dev = run_yolo_inference(_FakeYOLO(), _sample_frame(), conf=0.4)

    assert res == ["ok"]
    assert calls == [("cpu", False, {"conf": 0.4})]
    assert actual_dev == "cpu"


# ---------------------------------------------------------------------------
# 2. Explicit model initialization & runtime failure handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_cls,module_path",
    [
        (ObjectDetectionTask, "src.tasks.object_detection"),
        (InstanceSegmentationTask, "src.tasks.instance_segmentation"),
        (SemanticSegmentationTask, "src.tasks.semantic_segmentation"),
        (PoseEstimationTask, "src.tasks.pose_estimation"),
        (ClassificationTask, "src.tasks.classification"),
    ],
)
def test_yolo_tasks_report_explicit_error_on_load_failure(task_cls, module_path):
    task = task_cls()
    frame = _sample_frame()
    with patch(f"{module_path}.load_yolo_model", return_value=(None, "weights missing")):
        out, meta = task.process(frame)

    assert out.shape == frame.shape
    assert meta["status"] == "error"
    assert "weights missing" in meta["error"]
    assert task.get_last_error() == "weights missing"
    assert not np.array_equal(out, frame)


@pytest.mark.parametrize("task_cls", [FaceDetectionTask, FaceMeshTask, HandTrackingTask])
def test_mediapipe_tasks_report_explicit_error_on_import_failure(task_cls, monkeypatch):
    real_import = builtins.__import__

    def _blocked_mp(name, *args, **kwargs):
        if name == "mediapipe" or name.startswith("mediapipe."):
            raise ImportError("mediapipe blocked in test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_mp)
    task = task_cls()
    frame = _sample_frame()
    out, meta = task.process(frame)

    assert meta["status"] == "error"
    assert "mediapipe blocked in test" in meta["error"]
    assert task.get_last_error() is not None
    assert not np.array_equal(out, frame)


def test_style_transfer_reports_explicit_error_on_unknown_style():
    task = StyleTransferTask()
    task._selected_style = "NonExistentStyle"
    frame = _sample_frame()
    out, meta = task.process(frame)

    assert meta["status"] == "error"
    assert "NonExistentStyle" in meta["error"]
    assert not np.array_equal(out, frame)


# ---------------------------------------------------------------------------
# 3. Resource lifecycle & idempotent cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_cls,attr_name",
    [
        (FaceDetectionTask, "_detector"),
        (FaceMeshTask, "_face_mesh"),
        (HandTrackingTask, "_hands"),
    ],
)
def test_mediapipe_cleanup_is_idempotent_and_handles_uninitialized_and_errors(task_cls, attr_name):
    task = task_cls()
    # Safe when uninitialized
    task.close()
    task.close()

    close_calls = 0

    class _DummyGraph:
        def close(self):
            nonlocal close_calls
            close_calls += 1
            if close_calls > 1:
                raise ValueError("Graph closed twice")

    setattr(task, attr_name, _DummyGraph())
    task.close()
    assert getattr(task, attr_name) is None
    assert close_calls == 1

    # Repeated close does not re-invoke underlying close() or crash
    task.close()
    assert close_calls == 1

    # Handles close() raising on first call cleanly
    class _BrokenGraph:
        def close(self):
            raise RuntimeError("close failed")

    setattr(task, attr_name, _BrokenGraph())
    task.close()
    assert getattr(task, attr_name) is None


def test_cleanup_inactive_tasks_preserves_active_tasks():
    class _SpyTask(BaseTask):
        def __init__(self, name: str):
            self._name = name
            self.closed = 0
            self.reset_calls = 0

        def get_name(self) -> str:
            return self._name

        def get_icon(self) -> str:
            return "T"

        def get_description(self) -> str:
            return "spy"

        def process(self, frame: np.ndarray):
            return self._ensure_bgr(frame), {"status": "ok"}

        def close(self) -> None:
            self.closed += 1

        def reset(self) -> None:
            self.reset_calls += 1

    active = _SpyTask("ActiveTask")
    stale = _SpyTask("StaleTask")
    reg = {"ActiveTask": active, "StaleTask": stale}

    new_active = cleanup_inactive_tasks([active], {"ActiveTask", "StaleTask"}, registry=reg)
    assert new_active == {"ActiveTask"}
    assert active.closed == 0
    assert active.reset_calls == 0
    assert stale.closed == 1
    assert stale.reset_calls == 1


def test_optical_flow_and_style_transfer_close_and_reset():
    flow = OpticalFlowTask()
    flow._prev_gray = np.zeros((10, 10), dtype=np.uint8)
    flow.close()
    flow.close()
    assert flow._prev_gray is None

    st_task = StyleTransferTask()
    st_task._net = object()
    st_task._current_style = "Mosaic"
    st_task.close()
    st_task.close()
    assert st_task._net is None
    assert st_task._current_style is None


def test_reset_tasks_calls_reset_safely():
    class _BrokenReset(EdgeDetectionTask):
        def reset(self):
            raise RuntimeError("boom")

    flow = OpticalFlowTask()
    flow._prev_gray = np.ones((8, 8), dtype=np.uint8)
    reset_tasks([_BrokenReset(), flow])
    assert flow._prev_gray is None


def test_ensure_bgr_handles_none_empty_gray_and_bgra():
    assert BaseTask._ensure_bgr(None).shape == (480, 640, 3)
    assert BaseTask._ensure_bgr(np.empty((0, 0, 3), dtype=np.uint8)).shape == (480, 640, 3)
    gray = np.zeros((20, 30), dtype=np.uint8)
    assert BaseTask._ensure_bgr(gray).shape == (20, 30, 3)
    bgra = np.zeros((20, 30, 4), dtype=np.uint8)
    assert BaseTask._ensure_bgr(bgra).shape == (20, 30, 3)


# ---------------------------------------------------------------------------
# 4. Combined Mode & single task failure isolation
# ---------------------------------------------------------------------------


def test_combined_mode_isolates_failing_task_in_grid_and_overlay():
    class _ExplodingTask(BaseTask):
        def get_name(self) -> str:
            return "Exploding"

        def get_icon(self) -> str:
            return "X"

        def get_description(self) -> str:
            return "Always raises"

        def process(self, frame: np.ndarray):
            raise RuntimeError("unexpected failure")

    edge = EdgeDetectionTask()
    frame = _sample_frame()

    for overlay in (False, True):
        results = run_combined_tasks([_ExplodingTask(), edge], frame, overlay_mode=overlay)
        assert len(results) == 2
        fail_label, fail_frame, fail_meta = results[0]
        ok_label, ok_frame, ok_meta = results[1]

        assert fail_label == "X Exploding"
        assert fail_frame.shape == frame.shape
        assert fail_meta["status"] == "error"
        assert "unexpected failure" in fail_meta["error"]

        assert ok_label == "📐 Edge Detection"
        assert ok_frame.shape == frame.shape
        assert ok_meta["status"] == "ok"

    out_s, meta_s = run_single_task(_ExplodingTask(), frame)
    assert out_s.shape == frame.shape
    assert meta_s["status"] == "error"
    assert "unexpected failure" in meta_s["error"]
