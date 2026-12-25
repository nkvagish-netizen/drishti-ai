"""
Runtime device-selection and Ultralytics YOLO inference utilities.

Provides deterministic CUDA/CPU device selection (preferring CUDA without
hardcoding a GPU index) and verifies the actual post-inference device used
by Ultralytics predictors.
"""

from typing import Any, Optional, Tuple

import cv2
import numpy as np


def has_streamlit_context() -> bool:
    """Return True when running inside an active Streamlit ScriptRunContext."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:
            return get_script_run_ctx() is not None
    except Exception:
        return False


def select_torch_device(preferred: Optional[str] = None) -> str:
    """
    Select the PyTorch execution device deterministically.

    Parameters
    ----------
    preferred : str or None
        Requested device ("auto", "cuda", "cpu", or explicit torch device string).
        Defaults to ``config.YOLO_DEVICE`` when None.

    Returns
    -------
    device : str
        "cuda" (or the requested CUDA device) when CUDA is available,
        otherwise "cpu". Never hardcodes a GPU index for default selection.
    """
    if preferred is None:
        try:
            from config import YOLO_DEVICE

            preferred = YOLO_DEVICE
        except Exception:
            preferred = "auto"

    choice = (preferred or "auto").strip().lower()
    if choice == "cpu":
        return "cpu"

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        cuda_ok = False

    if choice == "auto":
        return "cuda" if cuda_ok else "cpu"

    if choice.startswith("cuda"):
        return choice if cuda_ok else "cpu"

    return choice


def get_actual_yolo_device(model: Any) -> str:
    """
    Inspect an Ultralytics YOLO object and return the actual device executing
    its model parameters (preferring the live predictor over wrapper metadata).
    """
    if model is None:
        return "none"

    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        backend = getattr(predictor, "model", None)
        if backend is not None:
            inner = getattr(backend, "model", None)
            if inner is not None and hasattr(inner, "parameters"):
                try:
                    return str(next(inner.parameters()).device)
                except StopIteration:
                    pass
            backend_dev = getattr(backend, "device", None)
            if backend_dev is not None:
                return str(backend_dev)

        pred_dev = getattr(predictor, "device", None)
        if pred_dev is not None:
            return str(pred_dev)

    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "parameters"):
        try:
            return str(next(inner_model.parameters()).device)
        except StopIteration:
            pass

    model_dev = getattr(model, "device", None)
    return str(model_dev) if model_dev is not None else "unknown"


def load_yolo_model(model_path: str) -> Tuple[Optional[Any], Optional[str]]:
    """
    Load an Ultralytics YOLO model safely without silent swallowing.

    Returns
    -------
    (model, error_message) : (YOLO or None, str or None)
    """
    try:
        from ultralytics import YOLO

        model = YOLO(model_path)
        return model, None
    except Exception as exc:
        return None, f"Could not load YOLO model '{model_path}': {exc}"


def run_yolo_inference(
    model: Any,
    frame: Any,
    preferred_device: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[Any, str]:
    """
    Execute YOLO inference on *frame* using deterministic device selection
    and report the actual runtime device post-inference.
    """
    target_device = select_torch_device(preferred_device)
    results = model(frame, device=target_device, verbose=False, **kwargs)
    actual_device = get_actual_yolo_device(model)
    return results, actual_device


def extract_aligned_binary_masks(
    masks_obj: Any,
    target_hw: Tuple[int, int],
    threshold: float = 0.5,
) -> Optional[np.ndarray]:
    """
    Convert Ultralytics or mock segmentation masks into uint8 binary masks
    aligned to ``target_hw = (height, width)``.

    When masks already match ``target_hw`` (e.g. via ``retina_masks=True``),
    thresholding runs on the tensor's existing device (CUDA when available)
    before host transfer. Otherwise scales masks cleanly (letterbox-aware via
    ``ultralytics.utils.ops.scale_masks`` when available) and thresholds once.
    """
    if masks_obj is None:
        return None
    h, w = int(target_hw[0]), int(target_hw[1])
    if h <= 0 or w <= 0:
        return None

    data = getattr(masks_obj, "data", masks_obj)
    if data is None or len(data) == 0:
        return np.empty((0, h, w), dtype=np.uint8)

    try:
        import torch

        if isinstance(data, torch.Tensor):
            if data.ndim == 2:
                data = data.unsqueeze(0)
            mh, mw = int(data.shape[-2]), int(data.shape[-1])
            if (mh, mw) == (h, w):
                return (data > threshold).to(dtype=torch.uint8).cpu().numpy()

            try:
                from ultralytics.utils import ops

                use_padding = hasattr(masks_obj, "orig_shape")
                scaled = ops.scale_masks(
                    data.unsqueeze(1).float(),
                    (h, w),
                    padding=use_padding,
                )
                return (scaled.squeeze(1) > threshold).to(dtype=torch.uint8).cpu().numpy()
            except Exception:
                data = data.detach().cpu().numpy()
    except ImportError:
        pass

    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.shape[0] == 0:
        return np.empty((0, h, w), dtype=np.uint8)
    if arr.shape[-2:] == (h, w):
        return (arr > threshold).astype(np.uint8)

    out = np.empty((arr.shape[0], h, w), dtype=np.uint8)
    for i, mask in enumerate(arr):
        resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        out[i] = (resized > threshold).astype(np.uint8)
    return out
