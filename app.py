"""
DRISHTI AI — Intelligent Computer Vision Studio

Main Streamlit application entry point.
Run with:  streamlit run app.py
"""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st

from config import APP_DESCRIPTION, APP_ICON, APP_NAME, TARGET_FPS
from src.exporters import (
    VideoExportRecorder,
    build_combined_grid_image,
    build_inference_metadata_json,
    encode_annotated_image_png,
)
from src.input_handler import (
    IMG_SIG_KEY,
    VID_CAP_KEY,
    VID_ENDED_KEY,
    VID_ERROR_KEY,
    VID_FRAMES_READ_KEY,
    VID_SIG_KEY,
    WEBCAM_ERROR_KEY,
    WEBCAM_INDEX_KEY,
    WEBCAM_LAST_FRAME_ID_KEY,
    WEBCAM_LAST_FRAME_KEY,
    WEBCAM_PLAY_KEY,
    WEBCAM_WORKER_KEY,
    cleanup_input_resources,
    get_live_webcam_frame,
    get_uploaded_image,
    get_video_frame,
    get_webcam_snapshot,
    process_snapshot_if_new,
    read_next_video_frame,
    release_live_webcam,
    release_video_capture,
)
from src.task_manager import (
    cleanup_inactive_tasks,
    get_task_list,
    reset_tasks,
    run_combined_tasks,
    run_single_task,
)
from src.tasks.base_task import BaseTask
from src.ui import (
    find_category_for_task,
    get_system_status,
    get_task_category_map,
    inject_theme_css,
    render_brand_header,
    render_dashboard,
    render_empty_state,
    render_sidebar_brand,
    render_workspace_status_bar,
)
from src.visualization import (
    display_frame,
    draw_fps,
    format_result_info_caption,
    render_result_info,
    resize_frame,
)

# ──────────────────────────────────────────────────────────────────────────────
# Page configuration & CSS
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{APP_NAME} — {APP_DESCRIPTION}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

_SOURCE_DISPLAY = {
    "🎥 Live Webcam": "Live Webcam (Stream)",
    "📹 Webcam": "Camera Snapshot",
    "🎬 Video Upload": "Video File Upload",
    "🖼️ Image Upload": "Image File Upload",
}

_VID_LAST_ANNOTATED_KEY = "_cv_last_vid_annotated"
_VID_LAST_META_KEY = "_cv_last_vid_meta"
_VID_LAST_GRID_KEY = "_cv_last_vid_grid"
_VID_LAST_FPS_KEY = "_cv_last_vid_fps"
_VID_RECORDER_KEY = "_cv_vid_export_recorder"
_VID_RECORDER_SIG_KEY = "_cv_vid_export_sig"


def _clear_video_export_state() -> None:
    """Release any active VideoExportRecorder and cached last-frame buffers."""
    s = st.session_state
    recorder = s.pop(_VID_RECORDER_KEY, None)
    if recorder is not None:
        recorder.close()
    s.pop(_VID_RECORDER_SIG_KEY, None)
    s.pop(_VID_LAST_ANNOTATED_KEY, None)
    s.pop(_VID_LAST_META_KEY, None)
    s.pop(_VID_LAST_GRID_KEY, None)
    s.pop(_VID_LAST_FPS_KEY, None)


def _nav_open_single(task_name: Optional[str] = None) -> None:
    """Navigate from the landing dashboard into Single-Task Workspace."""
    st.session_state["drishti_view"] = "Workspace"
    st.session_state["drishti_exec_mode"] = "Single Task"
    if task_name:
        st.session_state["drishti_category"] = find_category_for_task(task_name)
        st.session_state["drishti_task_radio"] = task_name


def _nav_open_combined() -> None:
    """Navigate from the landing dashboard into Combined Mode Workspace."""
    st.session_state["drishti_view"] = "Workspace"
    st.session_state["drishti_exec_mode"] = "Combined Mode"


def _cleanup_workspace_resources(prev_tasks_key: str = "_cv_prev_active_tasks") -> None:
    """
    Release active captures, temporary video files, export recorders, and
    initialized task graphs idempotently when exiting Workspace to Overview.
    """
    release_live_webcam()
    release_video_capture()
    _clear_video_export_state()
    s = st.session_state
    s.pop("_cv_stream_token", None)
    s.pop("_cv_prev_vid_frames", None)
    s[prev_tasks_key] = cleanup_inactive_tasks([], s.get(prev_tasks_key))


def _resolve_tasks_device(
    active_tasks: List[BaseTask],
    results_or_meta: Optional[Any] = None,
) -> str:
    """
    Determine the real inference device string for *active_tasks*.

    YOLO tasks report their actual runtime device (e.g. CUDA:0 or CPU), while
    MediaPipe and classical OpenCV tasks report CPU rather than inheriting
    the global CUDA availability flag.
    """
    devices: List[str] = []
    if isinstance(results_or_meta, list):
        for idx, (_, _, t_meta) in enumerate(results_or_meta):
            raw = (t_meta or {}).get("device") if isinstance(t_meta, dict) else None
            if not raw and idx < len(active_tasks):
                raw = active_tasks[idx].get_execution_device()
            if raw:
                devices.append(str(raw).upper())
    elif isinstance(results_or_meta, dict):
        raw = results_or_meta.get("device")
        if not raw and active_tasks:
            raw = active_tasks[0].get_execution_device()
        if raw:
            devices.append(str(raw).upper())

    if not devices:
        for t in active_tasks:
            devices.append(str(t.get_execution_device()).upper())

    unique = list(dict.fromkeys(devices))
    return " + ".join(unique) if unique else "CPU"


def _task_settings_signature(t: BaseTask) -> tuple:
    """Build a deterministic signature of user-configurable task settings."""
    items = []
    for k, v in sorted(t.__dict__.items()):
        if k in (
            "_model",
            "_detector",
            "_face_mesh",
            "_hands",
            "_net",
            "_net_cache",
            "_current_style",
            "_prev_gray",
            "_prev_scale",
            "_last_error",
            "_contour_styles",
            "_lm_styles",
            "_conn_styles",
        ) or k.startswith("_mp_"):
            continue
        if isinstance(v, list):
            items.append((k, tuple(v)))
        else:
            items.append((k, v))
    return tuple(items)


def _check_streamlit_yield() -> None:
    """Allow Streamlit Stop/Rerun control requests to preempt live streaming."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        ctx = get_script_run_ctx(suppress_warning=True)
        coord = getattr(ctx, "parallel_coordinator", None) if ctx is not None else None
        if coord is not None and hasattr(coord, "_yield_check"):
            coord._yield_check()
    except BaseException as exc:
        if type(exc).__name__ in ("StopException", "RerunException", "ScriptControlException"):
            raise


def _init_combined_grid_slots(frame_placeholder: Any, count: int, num_cols: int = 2) -> list:
    """Build persistent per-cell placeholders for Combined Grid Mode once."""
    slots = []
    with frame_placeholder.container():
        cols = st.columns(num_cols)
        for i in range(count):
            with cols[i % num_cols]:
                badge_slot = st.empty()
                img_slot = st.empty()
                meta_slot = st.empty()
                slots.append((badge_slot, img_slot, meta_slot))
    return slots


def _update_combined_grid_slots(
    grid_slots: list,
    results: list,
    fast_jpeg: bool,
    inline_base64: bool,
    cell_states: list,
) -> None:
    """Update Combined Grid cells in place without tearing down columns."""
    for i, (label, frm, meta) in enumerate(results):
        badge_slot, img_slot, meta_slot = grid_slots[i]
        status_val = str(meta.get("status", "ok")).lower() if isinstance(meta, dict) else "ok"
        has_err = status_val == "error" or bool(meta.get("error"))
        badge_key = (label, status_val, has_err)
        if cell_states[i]["badge"] != badge_key:
            badge_color = "#EF4444" if has_err else "#10B981"
            badge_text = "Error" if has_err else "Ready"
            badge_slot.markdown(
                f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:0.3rem;'>"
                f"<span style='font-weight:600;font-size:0.9rem;color:#F1F5F9;'>{label}</span>"
                f"<span style='font-size:0.72rem;font-weight:600;color:{badge_color};"
                f"border:1px solid {badge_color}55;border-radius:4px;padding:1px 6px;'>{badge_text}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            cell_states[i]["badge"] = badge_key

        display_frame(
            frm,
            fast_jpeg=fast_jpeg,
            inline_base64=inline_base64,
            target=img_slot,
        )

        meta_text = format_result_info_caption(meta)
        if cell_states[i]["meta"] != meta_text:
            if meta_text:
                meta_slot.caption(meta_text)
            elif cell_states[i]["meta"] is not None:
                meta_slot.empty()
            cell_states[i]["meta"] = meta_text


def _sync_info_and_error_slots(
    info_placeholder: Any,
    error_placeholder: Any,
    meta_caption: str,
    errors: list,
    slot_state: dict,
) -> None:
    """Update telemetry caption and error banner slots only when content changes."""
    prev_info = slot_state.get("info")
    if meta_caption != prev_info:
        if meta_caption:
            info_placeholder.caption(meta_caption)
        elif prev_info:
            info_placeholder.empty()
        slot_state["info"] = meta_caption

    err_sig = tuple(errors)
    prev_errs = slot_state.get("errors", ())
    if err_sig != prev_errs:
        if not err_sig:
            error_placeholder.empty()
        elif len(err_sig) == 1:
            kind, msg = err_sig[0]
            if kind == "error":
                error_placeholder.error(msg)
            else:
                error_placeholder.warning(msg)
        else:
            with error_placeholder.container():
                for kind, msg in err_sig:
                    if kind == "error":
                        st.error(msg)
                    else:
                        st.warning(msg)
        slot_state["errors"] = err_sig


def _update_status_bar_throttled(
    status_placeholder: Any,
    title: str,
    description: str,
    status_label: str,
    status_tone: str,
    device_label: str,
    input_source: str,
    fps: Optional[float],
    extra_badges: Optional[list],
    slot_state: dict,
    force: bool = False,
) -> None:
    """Update workspace status bar in place, throttling FPS refreshes."""
    now = time.perf_counter()
    badges_tuple = tuple(extra_badges or ())
    status_sig = (title, description, status_label, status_tone, device_label, input_source, badges_tuple)
    sig_changed = slot_state.get("status_sig") != status_sig
    last_ts = slot_state.get("status_ts", 0.0)
    if force or sig_changed or (fps is not None and now - last_ts >= 0.25):
        render_workspace_status_bar(
            title,
            description,
            status_label,
            status_tone,
            device_label,
            input_source,
            fps=fps,
            extra_badges=extra_badges,
            target=status_placeholder,
        )
        slot_state["status_sig"] = status_sig
        slot_state["status_ts"] = now


def _render_export_controls(
    png_frame: Optional[np.ndarray],
    meta_json: Optional[str],
    export_stem: str,
    source: str,
    video_playing: bool,
    video_ended: bool = False,
) -> None:
    """Render non-disruptive image, JSON metadata, and video download actions."""
    png_bytes = encode_annotated_image_png(png_frame)
    recorder: Optional[VideoExportRecorder] = st.session_state.get(_VID_RECORDER_KEY)
    video_ready_bytes: Optional[bytes] = None
    if source == "🎬 Video Upload" and recorder is not None and recorder.frame_count > 0:
        if video_ended or recorder._writer is None:
            video_ready_bytes = recorder.finalize_bytes()

    if png_bytes is None and meta_json is None and video_ready_bytes is None:
        return

    with st.expander("Export Results", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                label="Download Annotated Image (.png)",
                data=png_bytes or b"",
                file_name=f"{export_stem}_annotated.png",
                mime="image/png",
                disabled=png_bytes is None,
                width="stretch",
                on_click="ignore",
                key="export_png_btn",
            )
        with c2:
            st.download_button(
                label="Download Inference Metadata (.json)",
                data=meta_json or "{}",
                file_name=f"{export_stem}_metadata.json",
                mime="application/json",
                disabled=meta_json is None,
                width="stretch",
                on_click="ignore",
                key="export_json_btn",
            )
        with c3:
            if source == "🎬 Video Upload":
                if video_ready_bytes is not None and recorder is not None:
                    ext = recorder.extension
                    st.download_button(
                        label=f"Download Processed Video ({ext})",
                        data=video_ready_bytes,
                        file_name=f"{export_stem}_processed{ext}",
                        mime=recorder.mime_type,
                        width="stretch",
                        on_click="ignore",
                        key="export_video_btn",
                    )
                elif not video_playing and recorder is not None and recorder.frame_count > 0:
                    if st.button(
                        f"Finalize Clip for Video Export ({recorder.frame_count} frames)",
                        key="prepare_video_export_btn",
                        width="stretch",
                    ):
                        recorder.finalize_bytes()
                        st.rerun()
                elif video_playing and recorder is not None and recorder.frame_count > 0:
                    st.caption(
                        f"Recording processed frames ({recorder.frame_count} captured). "
                        "Pause or finish playback to export video."
                    )
                else:
                    st.caption("Play uploaded video to record a downloadable output clip.")
            else:
                st.caption("Video export is available in Video File Upload mode.")


def main() -> None:
    """Main application entry point."""
    inject_theme_css()

    tasks_all = get_task_list()
    grouped_tasks = get_task_category_map(tasks_all)
    task_by_name = {t.get_name(): t for t in tasks_all}

    if "drishti_view" not in st.session_state:
        st.session_state["drishti_view"] = "Overview"
    if "drishti_exec_mode" not in st.session_state:
        st.session_state["drishti_exec_mode"] = "Single Task"

    # ── Sidebar navigation & controls ────────────────────────────────────────
    with st.sidebar:
        render_sidebar_brand()
        st.divider()

        st.markdown("**Navigation**")
        view = st.radio(
            "Platform View",
            ["Overview", "Workspace"],
            horizontal=True,
            key="drishti_view",
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown("**Input Source**")
        source = st.radio(
            "Choose source",
            list(_SOURCE_DISPLAY.keys()),
            format_func=lambda k: _SOURCE_DISPLAY[k],
            key="input_source",
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown("**Execution Mode**")
        exec_mode = st.radio(
            "Execution Mode",
            ["Single Task", "Combined Mode"],
            horizontal=True,
            key="drishti_exec_mode",
            label_visibility="collapsed",
        )
        combined_mode = exec_mode == "Combined Mode"

        if combined_mode:
            layout_choice = st.radio(
                "Combined Output Layout",
                ["Grid View (Side-by-side)", "Overlay View (Stacked)"],
                key="combined_layout_mode",
            )
            overlay_mode = layout_choice.startswith("Overlay")
            st.caption("Select 2–4 tasks across any category:")

            selected_names: List[str] = []
            for category, cat_tasks in grouped_tasks.items():
                st.markdown(f"<small style='color:#00C2FF;font-weight:600;'>{category}</small>", unsafe_allow_html=True)
                for t in cat_tasks:
                    t_name = t.get_name()
                    if st.checkbox(t_name, key=f"cb_{t.get_icon()} {t_name}", value=False):
                        selected_names.append(t_name)

            active_tasks = [task_by_name[n] for n in selected_names if n in task_by_name]
            if len(active_tasks) > 4:
                st.warning("Maximum 4 tasks supported simultaneously; using first 4.")
                active_tasks = active_tasks[:4]
        else:
            categories = list(grouped_tasks.keys())
            if st.session_state.get("drishti_category") not in categories:
                st.session_state["drishti_category"] = categories[0]

            selected_cat = st.selectbox(
                "Category",
                categories,
                key="drishti_category",
            )
            cat_task_names = [t.get_name() for t in grouped_tasks[selected_cat]]
            if st.session_state.get("drishti_task_radio") not in cat_task_names:
                st.session_state["drishti_task_radio"] = cat_task_names[0]

            selected_task_name = st.radio(
                "Active Task",
                cat_task_names,
                key="drishti_task_radio",
                label_visibility="collapsed",
            )
            active_tasks = [task_by_name[selected_task_name]]
            overlay_mode = False

        if view == "Workspace" and active_tasks:
            st.divider()
            st.markdown("**Parameters**")
            for task in active_tasks:
                with st.expander(f"{task.get_name()}", expanded=True):
                    task.get_settings()

    # ── Overview / Landing vs Workspace resource lifecycle ───────────────────
    prev_tasks_key = "_cv_prev_active_tasks"
    prev_source_key = "_cv_prev_input_source"
    source_display = _SOURCE_DISPLAY.get(source, source)
    system_status = get_system_status(source_display)

    if view == "Overview":
        _cleanup_workspace_resources(prev_tasks_key)
        st.session_state[prev_source_key] = source
        render_dashboard(
            tasks=tasks_all,
            system_status=system_status,
            on_open_single=_nav_open_single,
            on_open_combined=_nav_open_combined,
        )
        return

    st.session_state[prev_tasks_key] = cleanup_inactive_tasks(
        active_tasks, st.session_state.get(prev_tasks_key)
    )
    if st.session_state.get(prev_source_key) != source:
        cleanup_input_resources(active_source=source)
        reset_tasks(active_tasks)
        _clear_video_export_state()
        st.session_state[prev_source_key] = source
        st.session_state["_cv_fps_ts"] = time.time()

    # ── Workspace Chrome ─────────────────────────────────────────────────────
    render_brand_header(system_status)

    expected_device = _resolve_tasks_device(active_tasks)

    if not active_tasks or (combined_mode and len(active_tasks) < 2):
        render_workspace_status_bar(
            title="Combined Mode",
            description="Run up to 4 computer vision pipelines side-by-side in Grid View or stacked sequentially in Overlay View.",
            status_label=f"{len(active_tasks)}/4 Selected",
            status_tone="warn",
            device_label=expected_device,
            input_source=source_display,
        )
        render_empty_state(
            "Select 2 to 4 tasks to launch Combined Mode",
            f"Currently selected: {len(active_tasks)}/4. Use the categorized checkboxes in the sidebar "
            "or switch to Single Task mode to inspect an individual vision pipeline.",
        )
        return

    if combined_mode:
        mode_tag = "Overlay View" if overlay_mode else "Grid View"
        header_title = f"Combined Mode · {mode_tag}"
        header_desc = " · ".join(t.get_name() for t in active_tasks)
    else:
        header_title = active_tasks[0].get_name()
        header_desc = active_tasks[0].get_description()

    status_placeholder = st.empty()
    frame_placeholder = st.empty()
    info_placeholder = st.empty()
    error_placeholder = st.empty()
    export_placeholder = st.empty()
    video_msg_placeholder = st.empty()

    FPS_KEY = "_cv_fps_ts"
    if FPS_KEY not in st.session_state:
        st.session_state[FPS_KEY] = time.time()

    def _get_fps() -> float:
        now = time.time()
        elapsed = now - st.session_state[FPS_KEY]
        st.session_state[FPS_KEY] = now
        return 1.0 / elapsed if elapsed > 0 else 0.0

    # ── Acquire initial frame from the selected source ────────────────────────
    frame: Optional[np.ndarray] = None
    live_active = False
    has_more = False
    snapshot_id = None

    if source == "🎥 Live Webcam":
        frame, live_active = get_live_webcam_frame(video_msg_placeholder)
    elif source == "📹 Webcam":
        frame, snapshot_id, snap_err = get_webcam_snapshot()
        if snap_err:
            render_workspace_status_bar(
                header_title, header_desc, "Input Error", "warn",
                expected_device, source_display, target=status_placeholder,
            )
            frame_placeholder.error(snap_err)
            return
    elif source == "🎬 Video Upload":
        frame, has_more = get_video_frame(video_msg_placeholder)
    else:
        frame = get_uploaded_image()

    s = st.session_state
    slot_state: Dict[str, Any] = {}
    grid_slots: Optional[list] = None
    grid_cell_states: Optional[list] = None

    def _ensure_grid_initialized(results: list) -> None:
        nonlocal grid_slots, grid_cell_states
        if grid_slots is None or len(grid_slots) != len(results):
            grid_slots = _init_combined_grid_slots(frame_placeholder, len(results))
            grid_cell_states = [{"badge": None, "meta": None} for _ in results]

    # ── Nothing new to process / Retained video pause & EOF views ────────────
    if frame is None and not (source == "🎥 Live Webcam" and live_active and s.get(WEBCAM_WORKER_KEY) is not None):
        if source == "🎥 Live Webcam" and live_active:
            render_workspace_status_bar(
                header_title, header_desc, "Initializing Camera", "accent",
                expected_device, source_display, target=status_placeholder,
            )
            with frame_placeholder.container():
                render_empty_state(
                    "Waiting for live camera stream",
                    "The webcam capture worker is starting up and acquiring frames.",
                )
            return

        if source == "🎬 Video Upload" and not s.get(VID_ERROR_KEY):
            vid_ended = bool(s.get(VID_ENDED_KEY))
            cached_fps = s.get(_VID_LAST_FPS_KEY)
            state_lbl = "Playback Finished" if vid_ended else "Paused"

            if combined_mode and not overlay_mode:
                last_grid = s.get(_VID_LAST_GRID_KEY)
                if last_grid:
                    dev_lbl = _resolve_tasks_device(active_tasks, last_grid)
                    render_workspace_status_bar(
                        header_title, header_desc, state_lbl, "ok" if vid_ended else "accent",
                        dev_lbl, source_display, fps=cached_fps, target=status_placeholder,
                    )
                    _ensure_grid_initialized(last_grid)
                    _update_combined_grid_slots(
                        grid_slots, last_grid, fast_jpeg=True, inline_base64=True, cell_states=grid_cell_states,
                    )
                    export_img = build_combined_grid_image(last_grid)
                    export_meta = {label: t_meta for label, _, t_meta in last_grid}
                    export_json = build_inference_metadata_json(
                        task_name=", ".join(t.get_name() for t in active_tasks),
                        device=dev_lbl,
                        input_source=source_display,
                        metadata=export_meta,
                        mode="combined_grid",
                        fps=cached_fps,
                    )
                    with export_placeholder.container():
                        _render_export_controls(
                            export_img,
                            export_json,
                            "drishti_combined_grid",
                            source,
                            False,
                            video_ended=vid_ended,
                        )
                    return
            else:
                last_vid = s.get(_VID_LAST_ANNOTATED_KEY)
                if last_vid is not None:
                    last_meta = s.get(_VID_LAST_META_KEY, {})
                    dev_lbl = _resolve_tasks_device(active_tasks, last_meta)
                    render_workspace_status_bar(
                        header_title, header_desc, state_lbl, "ok" if vid_ended else "accent",
                        dev_lbl, source_display, fps=cached_fps, target=status_placeholder,
                    )
                    display_frame(
                        last_vid,
                        fast_jpeg=True,
                        inline_base64=True,
                        target=frame_placeholder,
                    )
                    render_result_info(last_meta, target=info_placeholder)
                    export_mode = "combined_overlay" if combined_mode else "single"
                    export_json = build_inference_metadata_json(
                        task_name=header_title,
                        device=dev_lbl,
                        input_source=source_display,
                        metadata=last_meta,
                        mode=export_mode,
                        fps=cached_fps,
                    )
                    with export_placeholder.container():
                        _render_export_controls(
                            last_vid,
                            export_json,
                            "drishti_video",
                            source,
                            False,
                            video_ended=vid_ended,
                        )
                    return

        render_workspace_status_bar(
            header_title, header_desc, "Standby", "accent",
            expected_device, source_display, target=status_placeholder,
        )

        with frame_placeholder.container():
            if source == "🎥 Live Webcam":
                render_empty_state(
                    "Live Webcam Ready",
                    "Click Start under Webcam Controls in the sidebar to begin real-time GPU/CPU perception. "
                    "Ensure no other application holds exclusive access to the camera.",
                )
            elif source == "📹 Webcam":
                render_empty_state(
                    "Camera Snapshot Mode",
                    "Use the camera capture prompt above to take a single snapshot. Inference runs once per capture "
                    "or when you adjust task settings.",
                )
            elif source == "🎬 Video Upload":
                render_empty_state(
                    "Video File Processing",
                    "Upload an MP4, AVI, MOV, or MKV file in the sidebar and click Play to begin frame-by-frame analysis.",
                )
            else:
                render_empty_state(
                    "Image File Analysis",
                    "Upload a JPG, PNG, BMP, or WEBP image in the sidebar to run inference and download annotated outputs.",
                )
        return

    # ── Sync stream-state resets & export recorder lifecycle ─────────────────
    if source == "🎥 Live Webcam":
        stream_token = (source, s.get(WEBCAM_INDEX_KEY), id(s.get(WEBCAM_WORKER_KEY)))
    elif source == "🎬 Video Upload":
        cur_frames = s.get(VID_FRAMES_READ_KEY, 0)
        prev_frames = s.get("_cv_prev_vid_frames", 0)
        if cur_frames < prev_frames:
            s["_cv_vid_epoch"] = s.get("_cv_vid_epoch", 0) + 1
            _clear_video_export_state()
        s["_cv_prev_vid_frames"] = cur_frames
        stream_token = (
            source,
            s.get(VID_SIG_KEY),
            id(s.get(VID_CAP_KEY)),
            s.get("_cv_vid_epoch", 0),
        )
    elif source == "📹 Webcam":
        stream_token = (source, snapshot_id)
    else:
        stream_token = (source, s.get(IMG_SIG_KEY))

    if s.get("_cv_stream_token") != stream_token:
        reset_tasks(active_tasks)
        s["_cv_stream_token"] = stream_token
        if source == "🎬 Video Upload":
            _clear_video_export_state()

    fast_jpeg = source in ("🎥 Live Webcam", "🎬 Video Upload")

    recorder: Optional[VideoExportRecorder] = None
    if source == "🎬 Video Upload":
        rec_sig = (stream_token, combined_mode, overlay_mode, tuple(t.get_name() for t in active_tasks))
        if s.get(_VID_RECORDER_SIG_KEY) != rec_sig or s.get(_VID_RECORDER_KEY) is None:
            old_rec = s.pop(_VID_RECORDER_KEY, None)
            if old_rec is not None:
                old_rec.close()
            recorder = VideoExportRecorder(fps=min(float(TARGET_FPS), 20.0))
            s[_VID_RECORDER_KEY] = recorder
            s[_VID_RECORDER_SIG_KEY] = rec_sig
        else:
            recorder = s[_VID_RECORDER_KEY]

    def _process_and_display_frame(cur_frame: np.ndarray, force_status: bool = False):
        resized = resize_frame(cur_frame, max_width=1280)
        exp_png: Optional[np.ndarray] = None
        exp_json: Optional[str] = None
        exp_stem = "drishti"

        if combined_mode and len(active_tasks) >= 2:
            if source == "📹 Webcam":
                pipe_sig = (
                    "combined",
                    overlay_mode,
                    tuple((t.get_name(), _task_settings_signature(t)) for t in active_tasks),
                )
                results, _ = process_snapshot_if_new(
                    snapshot_id,
                    pipe_sig,
                    lambda: run_combined_tasks(active_tasks, resized, overlay_mode=overlay_mode),
                )
            else:
                results = run_combined_tasks(active_tasks, resized, overlay_mode=overlay_mode)

            fps = _get_fps()
            has_err = any(bool(m.get("error")) for _, _, m in results)
            dev_used = _resolve_tasks_device(active_tasks, results)
            slot_state["last_dev_used"] = dev_used
            _update_status_bar_throttled(
                status_placeholder,
                header_title,
                header_desc,
                "Partial Error" if has_err else "Active",
                "warn" if has_err else "ok",
                dev_used,
                source_display,
                fps=fps if fast_jpeg else None,
                extra_badges=[f"{len(active_tasks)} Tasks"],
                slot_state=slot_state,
                force=force_status,
            )

            err_items = [
                ("warn", f"{label}: {t_meta['error']}")
                for label, _, t_meta in results
                if t_meta.get("error")
            ]

            if overlay_mode:
                _, last_frame, last_meta = results[-1]
                display_out = draw_fps(last_frame.copy(), fps) if fast_jpeg else last_frame.copy()
                if source == "🎬 Video Upload":
                    s[_VID_LAST_ANNOTATED_KEY] = display_out
                    s[_VID_LAST_META_KEY] = last_meta
                    s[_VID_LAST_FPS_KEY] = fps
                    s.pop(_VID_LAST_GRID_KEY, None)
                    if recorder is not None:
                        recorder.write_frame(display_out)
                display_frame(
                    display_out,
                    fast_jpeg=fast_jpeg,
                    inline_base64=fast_jpeg,
                    target=frame_placeholder,
                )
                _sync_info_and_error_slots(
                    info_placeholder,
                    error_placeholder,
                    format_result_info_caption(last_meta),
                    err_items,
                    slot_state,
                )
                exp_png = display_out
                exp_json = build_inference_metadata_json(
                    task_name=", ".join(t.get_name() for t in active_tasks),
                    device=dev_used,
                    input_source=source_display,
                    metadata={label: t_meta for label, _, t_meta in results},
                    mode="combined_overlay",
                    fps=fps if fast_jpeg else None,
                )
                exp_stem = "drishti_combined_overlay"
            else:
                if source == "🎬 Video Upload":
                    s[_VID_LAST_GRID_KEY] = [(lbl, frm.copy(), m) for lbl, frm, m in results]
                    s[_VID_LAST_FPS_KEY] = fps
                    s.pop(_VID_LAST_ANNOTATED_KEY, None)
                    if recorder is not None:
                        grid_canvas = build_combined_grid_image(results)
                        recorder.write_frame(grid_canvas)
                        exp_png = grid_canvas
                _ensure_grid_initialized(results)
                _update_combined_grid_slots(
                    grid_slots,
                    results,
                    fast_jpeg=fast_jpeg,
                    inline_base64=fast_jpeg,
                    cell_states=grid_cell_states,
                )
                _sync_info_and_error_slots(
                    info_placeholder,
                    error_placeholder,
                    "",
                    err_items,
                    slot_state,
                )
                if exp_png is None and not is_actively_streaming:
                    exp_png = build_combined_grid_image(results)
                exp_json = build_inference_metadata_json(
                    task_name=", ".join(t.get_name() for t in active_tasks),
                    device=dev_used,
                    input_source=source_display,
                    metadata={label: t_meta for label, _, t_meta in results},
                    mode="combined_grid",
                    fps=fps if fast_jpeg else None,
                )
                exp_stem = "drishti_combined_grid"
        else:
            task = active_tasks[0]
            if source == "📹 Webcam":
                pipe_sig = ("single", task.get_name(), _task_settings_signature(task))
                (annotated, meta), _ = process_snapshot_if_new(
                    snapshot_id,
                    pipe_sig,
                    lambda: run_single_task(task, resized),
                )
                annotated = annotated.copy()
            else:
                annotated, meta = run_single_task(task, resized)

            fps = _get_fps()
            if fast_jpeg:
                annotated = draw_fps(annotated, fps)

            has_err = bool(meta.get("error") or meta.get("status") == "error")
            dev_used = _resolve_tasks_device(active_tasks, meta)
            slot_state["last_dev_used"] = dev_used
            _update_status_bar_throttled(
                status_placeholder,
                header_title,
                header_desc,
                "Error" if has_err else "Active",
                "warn" if has_err else "ok",
                dev_used,
                source_display,
                fps=fps if fast_jpeg else None,
                extra_badges=None,
                slot_state=slot_state,
                force=force_status,
            )

            if source == "🎬 Video Upload":
                s[_VID_LAST_ANNOTATED_KEY] = annotated
                s[_VID_LAST_META_KEY] = meta
                s[_VID_LAST_FPS_KEY] = fps
                s.pop(_VID_LAST_GRID_KEY, None)
                if recorder is not None:
                    recorder.write_frame(annotated)

            display_frame(
                annotated,
                fast_jpeg=fast_jpeg,
                inline_base64=fast_jpeg,
                target=frame_placeholder,
            )

            err_items = [("error", str(meta["error"]))] if meta.get("error") else []
            _sync_info_and_error_slots(
                info_placeholder,
                error_placeholder,
                format_result_info_caption(meta),
                err_items,
                slot_state,
            )

            exp_png = annotated
            exp_json = build_inference_metadata_json(
                task_name=task.get_name(),
                device=dev_used,
                input_source=source_display,
                metadata=meta,
                mode="single",
                fps=fps if fast_jpeg else None,
            )
            exp_stem = f"drishti_{task.get_name().lower().replace(' ', '_')}"

        return exp_png, exp_json, exp_stem

    is_actively_streaming = (
        (source == "🎥 Live Webcam" and live_active and s.get(WEBCAM_WORKER_KEY) is not None)
        or (source == "🎬 Video Upload" and has_more)
    )

    if not is_actively_streaming:
        export_png_frame, export_meta_json, export_stem = _process_and_display_frame(
            frame, force_status=True
        )
        with export_placeholder.container():
            _render_export_controls(
                export_png_frame,
                export_meta_json,
                export_stem,
                source,
                video_playing=False,
            )
        return

    # ── Continuous persistent in-place streaming loop (no st.rerun clears) ────
    max_stream_frames_raw = s.get("_drishti_max_stream_frames")
    max_stream_frames = int(max_stream_frames_raw) if max_stream_frames_raw is not None else None
    max_stream_iters = max(max_stream_frames * 4, max_stream_frames) if max_stream_frames is not None else None

    min_interval = 1.0 / max(1, TARGET_FPS)
    last_displayed_fid = s.get(WEBCAM_LAST_FRAME_ID_KEY, -1) if frame is not None else -1
    last_exp_png: Optional[np.ndarray] = None
    last_exp_json: Optional[str] = None
    last_exp_stem = "drishti"
    processed_count = 0
    loop_iter = 0
    waiting_shown = False

    if frame is None and source == "🎥 Live Webcam":
        _update_status_bar_throttled(
            status_placeholder,
            header_title,
            header_desc,
            "Initializing Camera",
            "accent",
            expected_device,
            source_display,
            fps=None,
            extra_badges=None,
            slot_state=slot_state,
            force=True,
        )
        with frame_placeholder.container():
            render_empty_state(
                "Waiting for live camera stream",
                "The webcam capture worker is starting up and acquiring frames.",
            )
        waiting_shown = True

    while True:
        _check_streamlit_yield()
        cycle_start = time.perf_counter()

        if frame is not None:
            last_exp_png, last_exp_json, last_exp_stem = _process_and_display_frame(
                frame, force_status=(processed_count == 0)
            )
            processed_count += 1
            if (
                source == "🎬 Video Upload"
                and recorder is not None
                and recorder.frame_count > 0
                and (processed_count == 1 or processed_count % 5 == 0)
            ):
                export_placeholder.caption(
                    f"Recording processed frames ({recorder.frame_count} captured). "
                    "Pause or finish playback to export PNG, MP4, and JSON."
                )

        if max_stream_frames is not None and processed_count >= max_stream_frames:
            break
        if max_stream_iters is not None and loop_iter >= max_stream_iters:
            break
        loop_iter += 1

        if source == "🎥 Live Webcam":
            if not s.get(WEBCAM_PLAY_KEY):
                break
            worker = s.get(WEBCAM_WORKER_KEY)
            if worker is None:
                break

            cycle_elapsed = time.perf_counter() - cycle_start
            if frame is not None:
                remaining = min_interval - cycle_elapsed
                if remaining > 0.002:
                    time.sleep(remaining)

            next_frame, next_fid, err = worker.read_latest(
                wait_timeout=0.05,
                last_frame_id=last_displayed_fid,
            )
            if err and not worker.is_running():
                release_live_webcam(s)
                s[WEBCAM_ERROR_KEY] = err
                video_msg_placeholder.error(err)
                _update_status_bar_throttled(
                    status_placeholder,
                    header_title,
                    header_desc,
                    "Error",
                    "warn",
                    expected_device,
                    source_display,
                    fps=None,
                    extra_badges=None,
                    slot_state=slot_state,
                    force=True,
                )
                break

            if next_frame is None or next_fid == last_displayed_fid:
                # Preserve the currently displayed frame without clearing or re-encoding.
                frame = None
                continue

            if waiting_shown:
                waiting_shown = False
            s[WEBCAM_LAST_FRAME_ID_KEY] = next_fid
            s[WEBCAM_LAST_FRAME_KEY] = next_frame
            last_displayed_fid = next_fid
            frame = next_frame

        elif source == "🎬 Video Upload":
            if not has_more:
                break
            cycle_elapsed = time.perf_counter() - cycle_start
            remaining = min_interval - cycle_elapsed
            if remaining > 0.002:
                time.sleep(remaining)

            next_frame, has_more, msg, vid_status = read_next_video_frame(
                uploaded=s.get("vid_uploader"),
                state=s,
            )
            if msg:
                if vid_status == "error":
                    video_msg_placeholder.error(msg)
                elif vid_status == "finished":
                    video_msg_placeholder.success(msg)
                else:
                    video_msg_placeholder.info(msg)

            if next_frame is None:
                if vid_status == "finished" and last_exp_json is not None:
                    if s.get(_VID_LAST_GRID_KEY):
                        last_exp_png = build_combined_grid_image(s[_VID_LAST_GRID_KEY])
                    _update_status_bar_throttled(
                        status_placeholder,
                        header_title,
                        header_desc,
                        "Playback Finished",
                        "ok",
                        slot_state.get("last_dev_used") or _resolve_tasks_device(active_tasks, None),
                        source_display,
                        fps=s.get(_VID_LAST_FPS_KEY),
                        extra_badges=None,
                        slot_state=slot_state,
                        force=True,
                    )
                    with export_placeholder.container():
                        _render_export_controls(
                            last_exp_png,
                            last_exp_json,
                            last_exp_stem,
                            source,
                            video_playing=False,
                            video_ended=True,
                        )
                break

            frame = next_frame
        else:
            break


if __name__ == "__main__":
    main()
