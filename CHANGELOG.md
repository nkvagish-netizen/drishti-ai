# Changelog

All notable changes to **DRISHTI AI (दृष्टि) — Intelligent Computer Vision Studio** are documented in this file.

## [v2.0.0] - 2026-12-25

First public **DRISHTI AI (दृष्टि)** release (`2.0.0`), evolving the baseline project into a unified GPU-capable computer vision workspace.

### Added & Updated

- **Platform UI & Navigation:** Dark-graphite Streamlit interface featuring the DRISHTI AI Overview dashboard (live hardware telemetry and categorized capability cards) and dedicated Single-Task and Combined Mode workspaces.
- **11 Computer Vision Pipelines:**
  - *Detection & Segmentation (YOLOv8 CUDA / CPU fallback):* Object Detection (`yolov8n`), Instance Segmentation (`yolov8n-seg`), and Semantic Segmentation (`yolov8n-seg` with collision-free class colormap LUT).
  - *Human Understanding:* Pose Estimation (`yolov8n-pose` on CUDA/CPU), plus Face Detection, 468-landmark Face Mesh, and 21-landmark Hand Tracking (`MediaPipe` on CPU).
  - *Image Intelligence:* Image Classification (`yolov8n-cls` on CUDA/CPU), Edge Detection (Canny, Sobel, Laplacian), Farneback Optical Flow, and local OpenCV DNN Style Transfer (`models/mosaic.t7` on CPU).
- **Four Input Sources:** Live Webcam (`WebcamCaptureWorker` threaded latest-frame stream), Camera Snapshot (deduplicated per capture), Video File Upload (Play, Pause, Restart), and Image File Upload (EXIF-oriented decoding).
- **Combined Mode:** Execute 2 to 4 tasks concurrently in **Grid View** or **Overlay View** with per-task error isolation and retained pause/EOF video previews.
- **Result Export Capabilities:** Non-disruptive download of annotated **PNG** frames, structured inference metadata (**JSON**), and bounded **MP4** processed clips (`VideoExportRecorder`).
- **CUDA Support & Runtime Diagnostics:** Deterministic PyTorch CUDA selection when a compatible GPU is present (falling back cleanly to CPU), explicit device reporting distinguishing GPU YOLO tasks from CPU MediaPipe/OpenCV tasks, and explicit error reporting when optional local weights are missing.
- **Resource Lifecycle & Live-Preview Stability:** Persistent in-place Streamlit rendering without per-frame `st.rerun()` container resets, duplicate frame-ID skipping, idempotent MediaPipe `.close()` and Optical Flow `.reset()` cleanup, source-switch resource release, automatic temporary video/export file cleanup, and full workspace resource cleanup when returning to Overview.
- **Documentation & Repository Hygiene:** Added `.gitignore`, `.gitattributes`, `ENVIRONMENT.md`, `requirements-dev.txt`, UI screenshots (`assets/demo_overview_dashboard.png`, `assets/demo_combined_grid.png`), and updated `README.md`, `requirements.txt`, and `setup.py`.

### Environment, Weights & Testing

- **Python Runtime:** Requires Python `3.11` (`3.11.9` verified) for pinned runtime compatibility (`mediapipe==0.10.21`).
- **Model Weights:** Model weights are excluded from Git tracking and downloaded or placed separately (YOLOv8 `.pt` weights download separately or run from local weights; Style Transfer runs strictly from local `.t7` weights in `models/`).
- **Verification:** Passed the automated pytest suite (**137 passed**) covering task outputs, accuracy/boundary behavior, CUDA/CPU device selection, resource lifecycle cleanup, input pipelines, live preview rendering, UI navigation, and exports.

See [README.md](README.md) for installation instructions, setup steps, and Known Limitations.
