# ◈ DRISHTI AI (दृष्टि) — Intelligent Computer Vision Studio

<div align="center">

[![Python](https://img.shields.io/badge/python-3.11.9-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/Version-2.0.0-00C2FF)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)

**DRISHTI AI — Intelligent Computer Vision Studio built with Streamlit, PyTorch CUDA, YOLOv8, MediaPipe, and OpenCV.**

*Run 11 GPU-accelerated and classical CV pipelines across live webcam streams, camera snapshots, uploaded videos, and images — with categorized workspaces, Combined Mode (Grid & Overlay), and PNG/JSON/MP4 result export.*

</div>

---

## ✨ Features

| Category | Task | Engine | Description |
|----------|------|--------|-------------|
| Detection & Segmentation | **Object Detection** | YOLOv8n (`cuda`/`cpu`) | Detect and locate 80 COCO objects with clipped bounding boxes & badges |
| Detection & Segmentation | **Instance Segmentation** | YOLOv8n-seg | Per-instance aligned binary masks, contours, and confidence badges |
| Detection & Segmentation | **Semantic Segmentation** | YOLOv8n-seg + LUT | Per-class colormap overlay reserving `0` strictly for background |
| Human Understanding | **Pose Estimation** | YOLOv8n-pose | 17-keypoint skeleton detection with keypoint confidence filtering |
| Human Understanding | **Face Detection** | MediaPipe | Clipped bounding boxes and 6 facial landmarks |
| Human Understanding | **Face Mesh** | MediaPipe | 468 facial landmarks + boundary-safe mesh tessellation |
| Human Understanding | **Hand Tracking** | MediaPipe | 21 hand landmarks and connection drawing |
| Image Intelligence | **Image Classification** | YOLOv8n-cls | Adaptive Top-K ImageNet predictions and formatted probability metadata |
| Image Intelligence | **Edge Detection** | OpenCV | Canny (validated thresholds), normalized Sobel and Laplacian gradients |
| Image Intelligence | **Optical Flow** | OpenCV Farneback | Dense motion estimation with noise-stabilized HSV or filtered arrows |
| Image Intelligence | **Style Transfer** | OpenCV DNN | Cached local Torch7 style transfer (`.t7` weights in `models/`) |

### Platform Capabilities
- **Overview & Categorized Workspace:** Landing status dashboard (CUDA/GPU hardware telemetry + 11 categorized capability cards) and Single-Task / Combined Mode workspace.
- **Four Input Sources:** Live Webcam (`WebcamCaptureWorker` threaded persistent stream), Camera Snapshot (deduplicated per capture), Video File Upload (Play/Pause/Restart + temp cleanup), and Image File Upload.
- **Combined Mode:** Run 2–4 tasks simultaneously in **Grid View** or **Overlay View**, retaining the last rendered output across video pause and EOF.
- **Result Export:** Non-disruptive download of annotated **PNG** images, structured inference **JSON** metadata, and finalized **MP4** processed clips.

---

## 📸 Screenshots

### Overview Dashboard
*Hardware telemetry (`CUDA Ready`, GPU accelerator identity, active input source) and categorized task cards for Single-Task or Combined Mode.*

![DRISHTI AI Overview Dashboard](assets/demo_overview_dashboard.png)

### Live Combined Mode (Grid View)
*Real-time multi-task webcam inference running Pose Estimation (`cuda:0`), Face Detection (`cpu`), Face Mesh (`cpu`), and Hand Tracking (`cpu`) simultaneously.*

![DRISHTI AI Combined Mode Grid](assets/demo_combined_grid.png)

---

## 🚀 Fresh-Clone Setup (Python 3.11.9)

See [ENVIRONMENT.md](ENVIRONMENT.md) for detailed Windows RTX 4060 CUDA `13.2` notes and troubleshooting. Standard `pip install -e .` is intentionally unsupported because PyTorch CUDA wheels require PyTorch's extra index and `ultralytics` must be installed with `--no-deps` so `opencv-python` does not overwrite `opencv-contrib-python`.

### 1. Create Isolated Virtual Environment

```powershell
git clone https://github.com/nkvagish-netizen/drishti-ai.git
cd drishti-ai
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install PyTorch (CUDA 13.2 GPU vs CPU Fallback)

**NVIDIA GPU (RTX 4060 / CUDA 13.2):**
```powershell
.\.venv\Scripts\python.exe -m pip install --no-input `
  "torch==2.16.0+cu132" `
  "torchvision==0.29.2+cu132" `
  "numpy==1.26.4" `
  --extra-index-url https://download.pytorch.org/whl/cu132
```

**CPU-Only Fallback:**
```powershell
.\.venv\Scripts\python.exe -m pip install --no-input `
  "torch==2.16.0" `
  "torchvision==0.29.2" `
  "numpy==1.26.4" `
  --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install Application & Ultralytics Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --no-input `
  "pillow==12.3.0" "protobuf==4.25.9" "jax==0.7.1" "jaxlib==0.7.1" "ml-dtypes==0.5.4" `
  "opencv-contrib-python==4.11.0.86" "mediapipe==0.10.21" "streamlit==1.60.0" `
  "requests==2.34.2" "psutil==7.2.2" "nvidia-ml-py==13.620.70" `
  "ultralytics-thop==2.2.6" "ultralytics-platform==0.2.21"

# Install Ultralytics with --no-deps to prevent opencv-python/opencv-contrib-python conflict
.\.venv\Scripts\python.exe -m pip install --no-input --no-deps "ultralytics==8.4.254"

# Optional development/testing dependency
.\.venv\Scripts\python.exe -m pip install --no-input "pytest==9.2.0"
```

### 4. Launch DRISHTI AI

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app.py
```

The application launches at `http://localhost:8501`.

---

## 🧠 Model Weights & Offline Behavior

- **YOLOv8 Models (`.pt`):** Object Detection (`yolov8n.pt`), Segmentation (`yolov8n-seg.pt`), Pose (`yolov8n-pose.pt`), and Classification (`yolov8n-cls.pt`) are excluded from Git via `.gitignore`. On a fresh clone, Ultralytics downloads the requested `.pt` weights on first inference (internet required), or you can pre-place them in the repository root for offline use.
- **Style Transfer Models (`models/*.t7`):** Inference never downloads weights over the network. Style Transfer loads local Torch7 `.t7` weights from `models/` (currently **`Mosaic`** via `models/mosaic.t7`). Place any additional styles (`candy.t7`, `udnie.t7`, `rain-princess.t7`, `la_muse.t7`, `the_scream.t7`, `feathers.t7`) in `models/` using the URLs listed in `config.py`; missing styles show an explicit offline path/error message.
- **MediaPipe Models:** `FaceDetection`, `FaceMesh`, and `Hands` graphs are bundled inside `mediapipe==0.10.21` and run offline on CPU.

---

## ⚠️ Known Limitations

- **Python `3.11.x` Required:** `mediapipe==0.10.21` (`mp.solutions`) and pinned runtime wheels require Python `3.11` (`3.11.9` verified).
- **YOLO CUDA with CPU Fallback:** All five YOLOv8 tasks automatically execute on CUDA (`cuda:0`) when a compatible NVIDIA GPU is available and fall back to CPU otherwise.
- **MediaPipe & OpenCV Execute on CPU:** MediaPipe (`Face Detection`, `Face Mesh`, `Hand Tracking`) and OpenCV (`Edge Detection`, `Optical Flow`, `Style Transfer`) run on CPU; prebuilt OpenCV wheels are CPU-only.
- **YOLO Weights Excluded from Git:** `.pt` model files (`yolov8n*.pt`) are downloaded separately by Ultralytics on first use (or pre-placed locally for offline execution).
- **Style Transfer Local Weight Bundle:** Only the **`Mosaic`** model (`models/mosaic.t7`) is currently used offline unless additional `.t7` styles from `config.py` are manually placed in `models/`.

---

## 🏗️ Architecture

```
drishti-ai/
├── .gitattributes           # Line-ending rules for source/docs/binaries
├── .gitignore               # Excludes .venv, caches, secrets, and weights
├── .streamlit/config.toml   # Dark graphite Streamlit theme
├── app.py                   # DRISHTI AI Streamlit entry point
├── config.py                # Branding, task categories, constants & COCO classes
├── ENVIRONMENT.md           # Detailed CUDA 13.2 & CPU setup guide
├── LICENSE                  # MIT License
├── README.md                # Project documentation
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Testing dependencies
├── setup.py                 # Package metadata (references ENVIRONMENT.md setup)
├── assets/                  # Demo screenshots (demo_*.png) & asset guide
├── models/                  # Local Torch7 style weights (gitignored)
├── notebooks/               # Companion Google Colab demo notebook
├── src/
│   ├── exporters.py         # PNG, JSON metadata & bounded MP4 export helpers
│   ├── input_handler.py     # Threaded webcam worker, snapshot, video & image I/O
│   ├── task_manager.py      # Task registry, lifecycle cleanup & Combined execution
│   ├── ui.py                # Theme CSS, brand header, dashboard & workspace bars
│   ├── visualization.py     # JPEG-accelerated frame display, grids & FPS overlay
│   └── tasks/
│       ├── base_task.py             # Shared BaseTask interface & boundary helpers
│       ├── device_utils.py          # Deterministic CUDA/CPU selection & mask alignment
│       └── ... (11 CV task modules)
└── tests/
    ├── test_input_pipeline.py
    ├── test_live_mediapipe_rendering.py
    ├── test_runtime_lifecycle.py
    ├── test_tasks.py
    ├── test_tasks_accuracy_and_perf.py
    └── test_ui_and_export.py
```

---

## 🧪 Tests

Run the full automated regression suite:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v
```

---

## 📦 Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` / `torchvision` | `2.16.0+cu132` / `0.29.2+cu132` | CUDA GPU tensor execution and vision operators (or CPU fallback) |
| `ultralytics` | `8.4.254` (`--no-deps`) | YOLOv8 detection, segmentation, pose estimation, and classification |
| `opencv-contrib-python` | `4.11.0.86` | Video capture, image codecs, edge detection, optical flow, DNN style transfer |
| `mediapipe` | `0.10.21` | Face detection, 468-point face mesh, and hand tracking (`mp.solutions`) |
| `streamlit` | `1.60.0` | Interactive dark-graphite workspace and dashboard UI |
| `Pillow` / `numpy` | `12.3.0` / `1.26.4` | Image I/O, EXIF handling, and array operations |

---

## 🤝 Contributing

Contributions are welcome:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-new-task`
3. Implement your changes following the modular `src/tasks/` architecture
4. Add focused regression tests under `tests/` and verify the full `pytest` suite passes
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
