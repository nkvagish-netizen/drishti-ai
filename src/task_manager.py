"""
Task Manager module.

Instantiates and manages all available CV tasks.
Supports both single-task and combined (multi-task) modes.
"""

from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import streamlit as st

from src.tasks.base_task import BaseTask
from src.tasks.device_utils import has_streamlit_context
from src.tasks.object_detection import ObjectDetectionTask
from src.tasks.instance_segmentation import InstanceSegmentationTask
from src.tasks.semantic_segmentation import SemanticSegmentationTask
from src.tasks.pose_estimation import PoseEstimationTask
from src.tasks.classification import ClassificationTask
from src.tasks.face_detection import FaceDetectionTask
from src.tasks.face_mesh import FaceMeshTask
from src.tasks.hand_tracking import HandTrackingTask
from src.tasks.edge_detection import EdgeDetectionTask
from src.tasks.optical_flow import OpticalFlowTask
from src.tasks.style_transfer import StyleTransferTask


def _build_task_registry() -> Dict[str, BaseTask]:
    """Instantiate all tasks and return a name→task mapping."""
    tasks: List[BaseTask] = [
        ObjectDetectionTask(),
        InstanceSegmentationTask(),
        SemanticSegmentationTask(),
        PoseEstimationTask(),
        ClassificationTask(),
        FaceDetectionTask(),
        FaceMeshTask(),
        HandTrackingTask(),
        EdgeDetectionTask(),
        OpticalFlowTask(),
        StyleTransferTask(),
    ]
    return {t.get_name(): t for t in tasks}


# Singleton registry stored in session state so tasks are not re-created
# on every Streamlit rerun.
_REGISTRY_KEY = "_cv_studio_tasks"
_HEADLESS_REGISTRY: Optional[Dict[str, BaseTask]] = None


def get_task_registry() -> Dict[str, BaseTask]:
    """Return (or create) the singleton task registry."""
    global _HEADLESS_REGISTRY
    if has_streamlit_context():
        if _REGISTRY_KEY not in st.session_state:
            st.session_state[_REGISTRY_KEY] = _build_task_registry()
        return st.session_state[_REGISTRY_KEY]
    if _HEADLESS_REGISTRY is None:
        _HEADLESS_REGISTRY = _build_task_registry()
    return _HEADLESS_REGISTRY


def get_task_list() -> List[BaseTask]:
    """Return all tasks as an ordered list."""
    return list(get_task_registry().values())


def get_task_by_name(name: str) -> Optional[BaseTask]:
    """Return a task by its display name, or None."""
    return get_task_registry().get(name)


def cleanup_inactive_tasks(
    active_tasks: List[BaseTask],
    previous_active_names: Optional[Iterable[str]],
    registry: Optional[Dict[str, BaseTask]] = None,
) -> Set[str]:
    """
    Close and reset only tasks that were previously active and are no longer
    in *active_tasks*. Active tasks are left untouched.
    """
    current_names = {t.get_name() for t in active_tasks}
    if not previous_active_names:
        return current_names

    reg = registry if registry is not None else get_task_registry()
    for prev_name in set(previous_active_names) - current_names:
        task = reg.get(prev_name)
        if task is not None:
            try:
                task.close()
            except Exception:
                pass
            try:
                task.reset()
            except Exception:
                pass
    return current_names


def reset_tasks(tasks: Iterable[BaseTask]) -> None:
    """Safely reset per-stream state on each task in *tasks*."""
    for task in tasks:
        try:
            task.reset()
        except Exception:
            pass


def run_single_task(
    task: BaseTask, frame: np.ndarray
) -> Tuple[np.ndarray, dict]:
    """Process *frame* with a single task and return annotated frame + metadata."""
    try:
        return task.process(frame)
    except Exception as exc:
        fallback = BaseTask._ensure_bgr(frame)
        err = f"{task.get_name()} failed: {exc}"
        BaseTask._render_error_overlay(fallback, err)
        return fallback, {"error": err, "status": "error"}


def run_combined_tasks(
    tasks: List[BaseTask],
    frame: np.ndarray,
    overlay_mode: bool = False,
) -> List[Tuple[str, np.ndarray, dict]]:
    """
    Process *frame* with multiple tasks, isolating failures per task so one
    broken or failing task does not crash unrelated tasks.

    Parameters
    ----------
    tasks : list of BaseTask
        Tasks to apply.
    frame : np.ndarray
        Input BGR frame.
    overlay_mode : bool
        If True, apply all tasks sequentially on the same frame.
        If False, apply each task independently on a copy of *frame*.

    Returns
    -------
    results : list of (task_label, annotated_frame, metadata)
    """
    results: List[Tuple[str, np.ndarray, dict]] = []

    if overlay_mode:
        combined = BaseTask._ensure_bgr(frame)
        for task in tasks:
            label = f"{task.get_icon()} {task.get_name()}"
            try:
                processed, meta = task.process(combined)
                if meta.get("status") == "error" or "error" in meta:
                    results.append((label, processed, meta))
                else:
                    combined = processed
                    results.append((label, combined.copy(), meta))
            except Exception as exc:
                fallback = combined.copy()
                err = f"{task.get_name()} failed: {exc}"
                BaseTask._render_error_overlay(fallback, err)
                results.append((label, fallback, {"error": err, "status": "error"}))
    else:
        for task in tasks:
            label = f"{task.get_icon()} {task.get_name()}"
            try:
                annotated, meta = task.process(frame.copy())
                results.append((label, annotated, meta))
            except Exception as exc:
                fallback = BaseTask._ensure_bgr(frame)
                err = f"{task.get_name()} failed: {exc}"
                BaseTask._render_error_overlay(fallback, err)
                results.append((label, fallback, {"error": err, "status": "error"}))

    return results
