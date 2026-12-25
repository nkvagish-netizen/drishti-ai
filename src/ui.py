"""
DRISHTI AI UI components, dark-graphite styling, and dashboard/workspace views.

Keeps presentation concerns cleanly separated from CV algorithms and camera I/O
while remaining 100% native Streamlit.
"""

import html
from typing import Any, Callable, Dict, List, Optional, Sequence

import streamlit as st

from config import APP_DESCRIPTION, APP_NAME, APP_TAGLINE, APP_VERSION, TASK_CATEGORIES
from src.tasks.base_task import BaseTask
from src.tasks.device_utils import select_torch_device

# ---------------------------------------------------------------------------
# Brand emblem & visual task taxonomy
# ---------------------------------------------------------------------------

_BRAND_SVG = """
<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="1" y="1" width="34" height="34" rx="8" fill="#0F172A" stroke="rgba(0,194,255,0.45)" stroke-width="1.2"/>
  <path d="M8 18C10.8 12.8 14.2 10.5 18 10.5C21.8 10.5 25.2 12.8 28 18C25.2 23.2 21.8 25.5 18 25.5C14.2 25.5 10.8 23.2 8 18Z" stroke="#00C2FF" stroke-width="1.6" stroke-linejoin="round"/>
  <circle cx="18" cy="18" r="4.2" fill="rgba(0,194,255,0.16)" stroke="#3B82F6" stroke-width="1.6"/>
  <circle cx="18" cy="18" r="1.6" fill="#00C2FF"/>
</svg>
""".strip()

_TASK_METADATA: Dict[str, Dict[str, str]] = {
    "Object Detection": {"code": "DET", "engine": "YOLOv8 CUDA/CPU"},
    "Instance Segmentation": {"code": "SEG", "engine": "YOLOv8-Seg"},
    "Semantic Segmentation": {"code": "MAP", "engine": "YOLOv8-Seg + LUT"},
    "Pose Estimation": {"code": "POSE", "engine": "YOLOv8-Pose"},
    "Face Detection": {"code": "FACE", "engine": "MediaPipe Vision"},
    "Face Mesh": {"code": "MESH", "engine": "MediaPipe 468pt"},
    "Hand Tracking": {"code": "HAND", "engine": "MediaPipe 21pt"},
    "Image Classification": {"code": "CLS", "engine": "YOLOv8-Cls"},
    "Edge Detection": {"code": "EDGE", "engine": "OpenCV Filters"},
    "Optical Flow": {"code": "FLOW", "engine": "Farneback Dense"},
    "Style Transfer": {"code": "DNN", "engine": "OpenCV Torch7"},
}

_THEME_CSS = """
<style>
  :root {
    --drishti-bg: #0B0F17;
    --drishti-surface: #121824;
    --drishti-surface-2: #161E2E;
    --drishti-border: rgba(148, 163, 184, 0.16);
    --drishti-border-accent: rgba(0, 194, 255, 0.42);
    --drishti-cyan: #00C2FF;
    --drishti-blue: #2563EB;
    --drishti-text: #E6EDF7;
    --drishti-muted: #94A3B8;
  }

  .stApp {
    background: radial-gradient(circle at 12% 0%, rgba(37, 99, 235, 0.08), transparent 42%),
                radial-gradient(circle at 88% 4%, rgba(0, 194, 255, 0.06), transparent 36%),
                var(--drishti-bg);
    color: var(--drishti-text);
  }

  .block-container {
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    max-width: 1400px;
  }

  section[data-testid="stSidebar"] {
    background-color: #0E141F;
    border-right: 1px solid var(--drishti-border);
  }

  .drishti-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.9rem 1.15rem;
    margin-bottom: 1rem;
    background: linear-gradient(135deg, rgba(18, 24, 36, 0.96), rgba(15, 23, 42, 0.92));
    border: 1px solid var(--drishti-border);
    border-left: 3px solid var(--drishti-cyan);
    border-radius: 10px;
  }

  .drishti-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
  }

  .drishti-wordmark {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #F8FAFC;
    line-height: 1.2;
  }

  .drishti-subtitle {
    font-size: 0.82rem;
    color: var(--drishti-cyan);
    font-weight: 500;
    letter-spacing: 0.02em;
  }

  .drishti-tagline {
    font-size: 0.8rem;
    color: var(--drishti-muted);
    margin-top: 0.15rem;
  }

  .drishti-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
  }

  .drishti-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 500;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--drishti-border);
    color: var(--drishti-text);
    white-space: nowrap;
  }

  .drishti-pill--accent {
    border-color: var(--drishti-border-accent);
    color: #7CE4FF;
    background: rgba(0, 194, 255, 0.08);
  }

  .drishti-pill--ok {
    border-color: rgba(16, 185, 129, 0.38);
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.08);
  }

  .drishti-pill--warn {
    border-color: rgba(245, 158, 11, 0.42);
    color: #FCD34D;
    background: rgba(245, 158, 11, 0.08);
  }

  .drishti-status-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.15rem;
  }

  .drishti-stat-card {
    background: var(--drishti-surface);
    border: 1px solid var(--drishti-border);
    border-radius: 8px;
    padding: 0.75rem 0.95rem;
    transition: border-color 150ms ease;
  }

  .drishti-stat-card:hover {
    border-color: var(--drishti-border-accent);
  }

  .drishti-stat-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--drishti-muted);
    margin-bottom: 0.25rem;
  }

  .drishti-stat-value {
    font-size: 0.92rem;
    font-weight: 600;
    color: #F1F5F9;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .drishti-intro-card {
    background: var(--drishti-surface);
    border: 1px solid var(--drishti-border);
    border-radius: 10px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 1rem;
  }

  .drishti-intro-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-bottom: 0.3rem;
  }

  .drishti-intro-copy {
    font-size: 0.87rem;
    color: #CBD5E1;
    line-height: 1.5;
    margin: 0;
  }

  .drishti-cap-card {
    background: var(--drishti-surface);
    border: 1px solid var(--drishti-border);
    border-radius: 8px;
    padding: 0.85rem 0.95rem;
    min-height: 122px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 0.4rem;
    transition: border-color 150ms ease, transform 150ms ease;
  }

  .drishti-cap-card:hover {
    border-color: var(--drishti-border-accent);
    transform: translateY(-1px);
  }

  .drishti-cap-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
  }

  .drishti-cap-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #F1F5F9;
    overflow-wrap: anywhere;
  }

  .drishti-cap-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    padding: 0.14rem 0.42rem;
    border-radius: 4px;
    color: #7CE4FF;
    background: rgba(0, 194, 255, 0.1);
    border: 1px solid rgba(0, 194, 255, 0.25);
    flex-shrink: 0;
  }

  .drishti-cap-desc {
    font-size: 0.8rem;
    color: var(--drishti-muted);
    line-height: 1.4;
    margin-bottom: 0.45rem;
  }

  .drishti-cap-engine {
    font-size: 0.71rem;
    color: #60A5FA;
    font-weight: 500;
  }

  .drishti-cat-title {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--drishti-cyan);
    margin: 1rem 0 0.5rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--drishti-border);
  }

  .drishti-workspace-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    margin-bottom: 0.85rem;
    background: var(--drishti-surface);
    border: 1px solid var(--drishti-border);
    border-radius: 8px;
  }

  .drishti-ws-title {
    font-size: 1rem;
    font-weight: 600;
    color: #F8FAFC;
  }

  .drishti-ws-desc {
    font-size: 0.8rem;
    color: var(--drishti-muted);
    margin-top: 0.12rem;
  }

  .drishti-empty-state {
    background: rgba(18, 24, 36, 0.75);
    border: 1px dashed rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 1.65rem 1.25rem;
    text-align: center;
    color: #CBD5E1;
  }

  .drishti-empty-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-bottom: 0.35rem;
  }

  .drishti-empty-body {
    font-size: 0.83rem;
    color: var(--drishti-muted);
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.45;
  }

  div.stButton > button,
  div.stDownloadButton > button {
    border-radius: 7px;
    border: 1px solid var(--drishti-border);
    font-weight: 500;
    transition: border-color 150ms ease, background-color 150ms ease;
  }

  div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0284C7, #2563EB);
    border-color: rgba(0, 194, 255, 0.45);
    color: #FFFFFF;
  }

  div.stButton > button[kind="primary"]:hover {
    border-color: #00C2FF;
  }

  [data-testid="stImage"],
  [data-testid="stImage"] img {
    opacity: 1 !important;
    transition: none !important;
    border-radius: 8px;
  }

  [data-testid="stImage"] img {
    display: block;
    width: 100%;
    height: auto;
    object-fit: contain;
    border: 1px solid var(--drishti-border);
    background: #05080E;
  }

  @media (max-width: 1100px) {
    .drishti-status-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .block-container {
      padding-left: 1.25rem;
      padding-right: 1.25rem;
    }
  }

  @media (max-width: 640px) {
    .drishti-status-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
""".strip()


def inject_theme_css() -> None:
    """Apply DRISHTI AI dark-graphite CSS once per Streamlit script run."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def get_system_status(active_source: str) -> Dict[str, Any]:
    """Query live PyTorch / CUDA status without fabricating hardware metrics."""
    selected_device = select_torch_device()
    cuda_available = False
    gpu_name = "CPU Only (no CUDA GPU)"
    try:
        import torch

        cuda_available = bool(
            torch.cuda.is_available() and torch.cuda.device_count() > 0
        )
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "selected_device": selected_device,
        "active_source": active_source,
    }


def get_task_category_map(tasks: Sequence[BaseTask]) -> Dict[str, List[BaseTask]]:
    """Group tasks into the platform's canonical 3 UI categories."""
    by_name = {t.get_name(): t for t in tasks}
    grouped: Dict[str, List[BaseTask]] = {}
    assigned = set()

    for category, names in TASK_CATEGORIES.items():
        cat_tasks = [by_name[n] for n in names if n in by_name]
        if cat_tasks:
            grouped[category] = cat_tasks
            assigned.update(names)

    extras = [t for t in tasks if t.get_name() not in assigned]
    if extras:
        grouped["Other Capabilities"] = extras
    return grouped


def find_category_for_task(task_name: str) -> str:
    """Return the canonical category owning *task_name*."""
    for category, names in TASK_CATEGORIES.items():
        if task_name in names:
            return category
    return next(iter(TASK_CATEGORIES.keys()))


def render_sidebar_brand() -> None:
    """Render compact brand identity at the top of the sidebar."""
    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:0.65rem;padding:0.2rem 0 0.35rem 0;">
          {_BRAND_SVG}
          <div style="min-width:0;">
            <div style="font-size:0.98rem;font-weight:700;letter-spacing:0.08em;color:#F8FAFC;">
              {html.escape(APP_NAME)}
            </div>
            <div style="font-size:0.74rem;color:#94A3B8;">
              {html.escape(APP_DESCRIPTION)} · v{html.escape(APP_VERSION)}
            </div>
          </div>
        </div>
        """
    )


def render_brand_header(system_status: Optional[Dict[str, Any]] = None) -> None:
    """Render the consistent top DRISHTI AI header and runtime badges."""
    badges_html = ""
    if system_status:
        cuda_ok = system_status.get("cuda_available", False)
        badge_cls = "drishti-pill drishti-pill--ok" if cuda_ok else "drishti-pill drishti-pill--warn"
        cuda_label = "CUDA Ready" if cuda_ok else "CPU Mode"
        dev = html.escape(str(system_status.get("selected_device", "cpu")).upper())
        src = html.escape(str(system_status.get("active_source", "")))
        badges_html = (
            f'<div class="drishti-badges">'
            f'<span class="{badge_cls}">{cuda_label} · {dev}</span>'
            f'<span class="drishti-pill drishti-pill--accent">{src}</span>'
            f"</div>"
        )

    st.html(
        f"""
        <header class="drishti-header">
          <div class="drishti-brand">
            {_BRAND_SVG}
            <div>
              <div class="drishti-wordmark">{html.escape(APP_NAME)}</div>
              <div class="drishti-subtitle">{html.escape(APP_DESCRIPTION)}</div>
              <div class="drishti-tagline">{html.escape(APP_TAGLINE)}</div>
            </div>
          </div>
          {badges_html}
        </header>
        """
    )


def render_dashboard(
    tasks: Sequence[BaseTask],
    system_status: Dict[str, Any],
    on_open_single: Callable[[Optional[str]], None],
    on_open_combined: Callable[[], None],
) -> None:
    """Render the DRISHTI AI landing overview dashboard."""
    render_brand_header(system_status)

    cuda_text = "Available (CUDA)" if system_status["cuda_available"] else "Unavailable"
    gpu_name = html.escape(str(system_status["gpu_name"]))
    selected_dev = html.escape(str(system_status["selected_device"]).upper())
    active_src = html.escape(str(system_status["active_source"]))

    st.html(
        f"""
        <section class="drishti-intro-card">
          <div class="drishti-intro-title">Unified Vision &amp; Perception Platform</div>
          <p class="drishti-intro-copy">
            Run 11 GPU-accelerated and classical computer vision pipelines across live cameras, snapshots,
            video streams, and still imagery. Switch seamlessly between focused Single-Task inspection and
            synchronized Combined Mode execution with lossless frame and metadata export.
          </p>
        </section>

        <section class="drishti-status-grid">
          <div class="drishti-stat-card">
            <div class="drishti-stat-label">CUDA Availability</div>
            <div class="drishti-stat-value">{cuda_text}</div>
          </div>
          <div class="drishti-stat-card">
            <div class="drishti-stat-label">Accelerator</div>
            <div class="drishti-stat-value" title="{gpu_name}">{gpu_name}</div>
          </div>
          <div class="drishti-stat-card">
            <div class="drishti-stat-label">Selected Device</div>
            <div class="drishti-stat-value">{selected_dev}</div>
          </div>
          <div class="drishti-stat-card">
            <div class="drishti-stat-label">Active Input Source</div>
            <div class="drishti-stat-value">{active_src}</div>
          </div>
        </section>
        """
    )

    cta1, cta2, _spacer = st.columns([1.2, 1.2, 2.2])
    with cta1:
        st.button(
            "Launch Single-Task Workspace →",
            type="primary",
            width="stretch",
            key="dash_enter_single",
            on_click=on_open_single,
            args=(None,),
        )
    with cta2:
        st.button(
            "Open Combined Mode →",
            type="secondary",
            width="stretch",
            key="dash_enter_combined",
            on_click=on_open_combined,
        )

    grouped = get_task_category_map(tasks)
    for category, cat_tasks in grouped.items():
        st.html(f'<div class="drishti-cat-title">{html.escape(category)}</div>')
        cols = st.columns(min(4, len(cat_tasks)))
        for idx, task in enumerate(cat_tasks):
            t_name = task.get_name()
            meta_info = _TASK_METADATA.get(
                t_name, {"code": "CV", "engine": "Vision Pipeline"}
            )
            with cols[idx % len(cols)]:
                st.html(
                    f"""
                    <div class="drishti-cap-card">
                      <div>
                        <div class="drishti-cap-top">
                          <span class="drishti-cap-title">{html.escape(t_name)}</span>
                          <span class="drishti-cap-code">{html.escape(meta_info['code'])}</span>
                        </div>
                        <div class="drishti-cap-desc">{html.escape(task.get_description())}</div>
                      </div>
                      <div class="drishti-cap-engine">{html.escape(meta_info['engine'])}</div>
                    </div>
                    """
                )
                st.button(
                    f"Open {meta_info['code']}",
                    key=f"dash_open_{t_name}",
                    width="stretch",
                    on_click=on_open_single,
                    args=(t_name,),
                )


def build_workspace_status_html(
    title: str,
    description: str,
    status_label: str,
    status_tone: str,
    device_label: str,
    input_source: str,
    fps: Optional[float] = None,
    extra_badges: Optional[Sequence[str]] = None,
) -> str:
    """Build HTML markup for the compact Workspace telemetry header bar."""
    tone_class = {
        "ok": "drishti-pill drishti-pill--ok",
        "warn": "drishti-pill drishti-pill--warn",
        "accent": "drishti-pill drishti-pill--accent",
    }.get(status_tone, "drishti-pill")

    fps_html = (
        f'<span class="drishti-pill drishti-pill--accent">FPS: {fps:.1f}</span>'
        if fps is not None and fps > 0
        else ""
    )
    extra_html = "".join(
        f'<span class="drishti-pill">{html.escape(b)}</span>'
        for b in (extra_badges or ())
    )

    return f"""
        <div class="drishti-workspace-bar">
          <div>
            <div class="drishti-ws-title">{html.escape(title)}</div>
            <div class="drishti-ws-desc">{html.escape(description)}</div>
          </div>
          <div class="drishti-badges">
            <span class="{tone_class}">{html.escape(status_label)}</span>
            <span class="drishti-pill">Device: {html.escape(device_label)}</span>
            <span class="drishti-pill">{html.escape(input_source)}</span>
            {fps_html}
            {extra_html}
          </div>
        </div>
        """


def render_workspace_status_bar(
    title: str,
    description: str,
    status_label: str,
    status_tone: str,
    device_label: str,
    input_source: str,
    fps: Optional[float] = None,
    extra_badges: Optional[Sequence[str]] = None,
    target: Optional[Any] = None,
) -> None:
    """Render compact telemetry bar for the active Workspace pipeline."""
    markup = build_workspace_status_html(
        title=title,
        description=description,
        status_label=status_label,
        status_tone=status_tone,
        device_label=device_label,
        input_source=input_source,
        fps=fps,
        extra_badges=extra_badges,
    )
    widget = target if target is not None else st
    widget.html(markup)


def render_empty_state(title: str, message: str) -> None:
    """Render a consistent restrained empty/instructional state card."""
    st.html(
        f"""
        <div class="drishti-empty-state">
          <div class="drishti-empty-title">{html.escape(title)}</div>
          <div class="drishti-empty-body">{html.escape(message)}</div>
        </div>
        """
    )
