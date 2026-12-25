# DRISHTI AI — Environment Setup Guide

Verified reproducible environment specification for **DRISHTI AI — Intelligent Vision & Perception Platform** on **Windows 10/11 (x64)** with **Python 3.11.9** and **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 13.2)**.

---

## 1. Python 3.11.9 Requirements

- **Required version:** Python **3.11.9** (64-bit, `win_amd64`).
- Why 3.11.9:
  - `mediapipe==0.10.21` provides native `cp311-win_amd64` wheels and retains the legacy `mediapipe.solutions` API used by Face Detection, Face Mesh, and Hand Tracking (`mediapipe>=0.10.31` removed `mp.solutions`).
  - `ultralytics-platform==0.2.21` and `scipy==1.17.1` require Python `>=3.11`.
- Do **not** use Python 3.13/3.14; MediaPipe `0.10.21` does not ship `cp313`/`cp314` Windows wheels.
- Verify your Python 3.11 installation before creating the virtual environment:

```powershell
py -3.11 --version
# Expected: Python 3.11.9
```

---

## 2. Virtual Environment Setup

Always work inside a project-local `.venv` (never modify the global Python installation):

```powershell
cd drishti-ai
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Verify virtual environment isolation:

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)"
# Expected: <repo-root>\drishti-ai\.venv\Scripts\python.exe and True
```

All subsequent `python`, `pip`, `pytest`, and `streamlit` commands should invoke `.\.venv\Scripts\python.exe` explicitly (or run after `.\.venv\Scripts\Activate.ps1`).

---

## 3. RTX 4060 & CUDA 13.2 PyTorch Setup (Step 1 of Installation)

- Verified GPU hardware: **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB` VRAM, Compute Capability `8.9`, NVIDIA Driver `610.91` / CUDA UMD `13.3`).
- Install CUDA-enabled PyTorch `2.16.0+cu132`, Torchvision `0.29.2+cu132`, and pinned `numpy==1.26.4` **first** from the official PyTorch CUDA 13.2 index:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-input `
  "torch==2.16.0+cu132" `
  "torchvision==0.29.2+cu132" `
  "numpy==1.26.4" `
  --extra-index-url https://download.pytorch.org/whl/cu132
```

> **Why `numpy==1.26.4`?** `mediapipe==0.10.21` requires `numpy<2`, and `opencv-contrib-python==4.11.0.86` / `jax==0.7.1` / `ml-dtypes==0.5.4` are the latest versions compatible with NumPy `1.26.4`.

---

## 4. Dependency Installation Order (Step 2 & Step 3)

Because `mediapipe==0.10.21` requires `opencv-contrib-python` while `ultralytics==8.4.254` declares `opencv-python`, installing everything in a single default `pip install` command pulls **both** OpenCV packages into `site-packages/cv2/`. Follow this exact order to keep `torch`/`torchvision`/`numpy` intact and avoid dual OpenCV conflicts:

### Step 2 — Foundational & Application Dependencies (excluding `ultralytics`)

```powershell
.\.venv\Scripts\python.exe -m pip install --no-input `
  "pillow==12.3.0" `
  "protobuf==4.25.9" `
  "jax==0.7.1" `
  "jaxlib==0.7.1" `
  "ml-dtypes==0.5.4" `
  "opencv-contrib-python==4.11.0.86" `
  "mediapipe==0.10.21" `
  "streamlit==1.60.0" `
  "requests==2.34.2" `
  "psutil==7.2.2" `
  "nvidia-ml-py==13.620.70" `
  "ultralytics-thop==2.2.6" `
  "ultralytics-platform==0.2.21"
```

### Step 3 — Special Ultralytics Installation (`--no-deps`)

Install `ultralytics==8.4.254` with `--no-deps` so `pip` does **not** install `opencv-python` over `opencv-contrib-python==4.11.0.86`:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-input --no-deps "ultralytics==8.4.254"
```

### Step 4 — Development / Testing Dependencies (Optional)

```powershell
.\.venv\Scripts\python.exe -m pip install --no-input "pytest==9.2.0"
```

---

## 5. CPU Fallback Installation Guidance

On machines without an NVIDIA CUDA-capable GPU, replace **Step 1** with the CPU-only PyTorch wheels (from PyTorch's CPU index or PyPI), then run **Steps 2–4** identically:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-input `
  "torch==2.16.0" `
  "torchvision==0.29.2" `
  "numpy==1.26.4" `
  --index-url https://download.pytorch.org/whl/cpu
```

*(Note: `requirements.txt` pins `torch==2.16.0+cu132` and `torchvision==0.29.2+cu132` to protect GPU workstations from accidental CPU wheel overwrites. On CPU-only hosts, install the PyTorch CPU wheels above first and install the remaining non-torch lines from `requirements.txt`, finishing with `ultralytics==8.4.254 --no-deps`.)*

---

## 6. Known OpenCV Packaging Warning

Running `pip check` after installation prints one expected metadata warning:

```text
ultralytics 8.4.254 requires opencv-python, which is not installed.
```

- **Why this occurs:** `ultralytics` specifies `opencv-python!=4.13.0.90,>=4.7.0` in its wheel metadata, whereas `mediapipe==0.10.21` requires `opencv-contrib-python`. Both packages write into `site-packages/cv2/`.
- **Why it is safe:** `opencv-contrib-python==4.11.0.86` provides all standard `cv2` modules plus contrib modules. `import cv2` and `YOLO` execute normally without `opencv-python` installed, and avoiding `opencv-python` prevents `cv2.pyd` file overwrites.

---

## 7. Verification Commands

### GPU, CUDA & Core Stack Check

```powershell
.\.venv\Scripts\python.exe -B -c "
import torch, torchvision, numpy, cv2, mediapipe as mp, streamlit as st, ultralytics
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('torchvision:', torchvision.__version__, 'numpy:', numpy.__version__)
print('cv2:', cv2.__version__, 'mp:', mp.__version__, 'mp.solutions:', hasattr(mp, 'solutions'))
print('streamlit:', st.__version__, 'ultralytics:', ultralytics.__version__)
"
```

### Run Baseline Test Suite

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v
```

### Launch Application

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run app.py
```

---

## 8. Windows-Specific Setup Considerations

1. **Non-ASCII Windows Usernames / `YOLO_CONFIG_DIR`:** `config.py` sets `os.environ["YOLO_CONFIG_DIR"]` to `%TEMP%\ultralytics` before `ultralytics` loads, preventing `[Errno 22] Invalid argument` if `%USERPROFILE%` contains non-ASCII characters or network paths. Always import `config` before `ultralytics` in scripts.
2. **Git / IDE Indexing Slowdowns:** Ensure `.gitignore` excludes `.venv/`, `__pycache__/`, `.pytest_cache/`, and `*.pt`/`*.t7` weights. Without `.gitignore`, background `git.exe` diff scans over `.venv` cause severe CPU and disk contention that slows cold `torch` DLL imports.
3. **Webcam Backend (Windows):** `src/input_handler.py` (`open_camera_capture`) prioritizes DirectShow (`cv2.CAP_DSHOW`) before OpenCV's default MSMF backend on Windows and captures frames asynchronously on a background latest-frame thread (`WebcamCaptureWorker`) with automatic index fallback when requested.
4. **Long Paths & Execution Policy:** If PowerShell blocks activation (`Activate.ps1`), invoke `.\.venv\Scripts\python.exe` directly instead of changing system-wide execution policies.
5. **Prebuilt OpenCV Wheels Are CPU-Only:** `opencv-contrib-python==4.11.0.86` provides GPU-free OpenCV builds; deep learning GPU acceleration runs through CUDA-enabled PyTorch (`torch==2.16.0+cu132`).

---

## 9. Model Weight Requirements & Offline Behavior

1. **YOLOv8 Local Weights:** The five YOLO-based tasks expect local weights in the repository root (`yolov8n.pt`, `yolov8n-seg.pt`, `yolov8n-pose.pt`, `yolov8n-cls.pt`). When present, they run deterministically on `cuda:0` (or CPU when CUDA is unavailable).
2. **Style Transfer Local Weights (`models/`):** Neural Style Transfer (`src/tasks/style_transfer.py`) loads pre-trained `.t7` weights strictly from local `models/` (currently `models/mosaic.t7`). Network downloads during inference are disabled; selecting styles without local `.t7` weights (`Candy`, `Udnie`, `Rain Princess`, `La Muse`, `The Scream`, `Feathers`) fails immediately with an explicit local-path and URL message.
3. **MediaPipe Solutions:** `FaceDetection`, `FaceMesh`, and `Hands` ship inside `mediapipe==0.10.21` and run offline on CPU via TensorFlow Lite XNNPACK.
