"""
inference.py
Inference service used by the Streamlit dashboard.

Responsibilities:
  - Load the trained checkpoint once (validated, with clear error messages)
  - CUDA detection with automatic CPU fallback
  - Image validation / quality checks on uploaded bytes
  - Single-image prediction with real per-stage timings
  - Model-input preview (the exact tensor the network sees, de-normalised)

The preprocessing pipeline is NOT redefined here: it reuses
src.data_loader.get_eval_transform(), the same transform used for the
official CIFAKE validation and test evaluation.

Every number returned comes from actual model execution. There is no
heuristic fallback in this module: if the checkpoint cannot be loaded,
an error is raised and shown to the user.
"""

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import BEST_MODEL_PATH, CFG, CLASS_NAMES, MEAN, STD
from src.data_loader import get_eval_transform
from src.model import create_model
from src.predict import convert_to_rgb

SUPPORTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]

SMALL_IMAGE_PX = 32          # CIFAKE resolution; smaller than this is unusual
LARGE_IMAGE_PX = 4096        # informational only
MAX_MEGAPIXELS = 100         # refuse beyond this (memory safety)
EXTREME_ASPECT_RATIO = 2.0   # centre crop will discard a lot of the image


class ModelLoadError(RuntimeError):
    """Raised when the checkpoint is missing or has an unexpected format."""


class InvalidImageError(ValueError):
    """Raised when uploaded bytes are not a usable image."""


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────

def select_device() -> torch.device:
    """
    CUDA if a usable GPU exists, else CPU.
    torch.cuda.is_available() alone can report True with zero visible devices
    (e.g. CUDA_VISIBLE_DEVICES=""), so the device count and a real allocation
    are checked as well.
    """
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            torch.zeros(1, device="cuda")
            return torch.device("cuda", torch.cuda.current_device())
    except (RuntimeError, AssertionError):
        pass
    return torch.device("cpu")


def describe_device(device: torch.device) -> Dict[str, str]:
    """Human-readable description of the device actually in use."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return {
            "type": "cuda",
            "label": "GPU",
            "name": props.name,
            "detail": f"{props.total_memory / 1024**3:.1f} GB VRAM · CUDA {torch.version.cuda}",
        }
    return {"type": "cpu", "label": "CPU", "name": "CPU Mode", "detail": "CUDA not available"}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LoadedModel:
    model: torch.nn.Module
    device: torch.device
    checkpoint_path: Path
    checkpoint_meta: Dict
    notices: List[str] = field(default_factory=list)


def _extract_state_dict(ckpt) -> Dict[str, torch.Tensor]:
    """Accept either the project's training dict or a bare state_dict."""
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    raise ModelLoadError(
        "Unrecognised checkpoint format. Expected a dict containing "
        "'model_state_dict' (as saved by src/train.py) or a plain state_dict."
    )


def load_detector(checkpoint_path: Optional[Path] = None) -> LoadedModel:
    """
    Load the trained ResNet-18 checkpoint for inference.

    The architecture is built with pretrained=False because every weight is
    immediately replaced by the checkpoint; this avoids an unnecessary
    ImageNet download and makes loading work offline.
    """
    path = Path(checkpoint_path or BEST_MODEL_PATH).resolve()
    if not path.exists():
        raise ModelLoadError(
            f"Model checkpoint not found at '{path}'. "
            "Train the model first with:  python src/train.py"
        )

    try:
        # The checkpoint is produced by this project's own train.py and stores
        # the full training dict (config snapshot etc.), hence weights_only=False.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ModelLoadError(f"Could not read checkpoint '{path.name}': {exc}") from exc

    state_dict = _extract_state_dict(ckpt)
    meta = {k: v for k, v in ckpt.items()
            if k not in ("model_state_dict", "optimizer_state_dict")} if "model_state_dict" in ckpt else {}

    ckpt_model_cfg = meta.get("config", {}).get("model", {})
    freeze = ckpt_model_cfg.get("freeze_backbone", CFG["model"]["freeze_backbone"])

    model = create_model(pretrained=False, freeze_backbone=freeze)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ModelLoadError(
            "Checkpoint weights do not match the ResNet-18 (2-class) architecture. "
            f"Details: {str(exc).splitlines()[0]}"
        ) from exc

    model.eval()
    notices: List[str] = []
    device = select_device()
    if device.type == "cuda":
        try:
            model = model.to(device)
            # One-time warm-up: verifies the GPU really works and keeps CUDA/cuDNN
            # initialisation out of the first user prediction. Output is discarded.
            size = CFG["image"]["crop_size"]
            with torch.no_grad():
                model(torch.zeros(1, 3, size, size, device=device))
            torch.cuda.synchronize(device)
        except (RuntimeError, AssertionError) as exc:  # driver problem, out of memory, ...
            notices.append(f"GPU could not be used ({str(exc).splitlines()[0]}); running on CPU instead.")
            device = torch.device("cpu")
            model = model.to(device)
    else:
        model = model.to(device)
        notices.append("CUDA is not available; running inference on CPU (slower but fully supported).")

    return LoadedModel(model=model, device=device, checkpoint_path=path,
                       checkpoint_meta=meta, notices=notices)


def model_statistics(loaded: LoadedModel) -> Dict:
    """Parameter counts and training-state facts read from the actual model/checkpoint."""
    model = loaded.model
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for p in model.fc.parameters())

    meta = loaded.checkpoint_meta
    mcfg = meta.get("config", {}).get("model", {})
    freeze = mcfg.get("freeze_backbone")
    unfreeze_epoch = mcfg.get("unfreeze_after_epoch")
    epoch = meta.get("epoch")

    if freeze is None or epoch is None:
        backbone_state = "Unknown (checkpoint has no training config)"
    elif freeze and (unfreeze_epoch is None or epoch < unfreeze_epoch):
        backbone_state = "Frozen — only the classifier head was trained"
    else:
        backbone_state = "Unfrozen — full fine-tuning"

    return {
        "architecture": "ResNet-18",
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "head_params": head,
        "in_features": model.fc.in_features,
        "num_classes": model.fc.out_features,
        "backbone_state": backbone_state,
        "freeze_backbone": freeze,
        "unfreeze_after_epoch": unfreeze_epoch,
        "checkpoint_epoch": epoch,
        "val_f1": meta.get("val_f1"),
        "val_accuracy": meta.get("val_accuracy"),
        "seed": meta.get("seed"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE VALIDATION & QUALITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ImageCheck:
    image: Image.Image             # RGB, EXIF-corrected
    width: int
    height: int
    file_size_kb: float
    format: str
    original_mode: str
    warnings: List[str]
    info: List[str]


def check_image_bytes(data: bytes, filename: str = "") -> ImageCheck:
    """
    Validate uploaded bytes and report image quality issues.

    Raises InvalidImageError for empty, corrupted or unreadable files.
    Normal images are never rejected; unusual ones get warnings.
    """
    if not data:
        raise InvalidImageError("The uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if filename and ext not in SUPPORTED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()                      # structural integrity check
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(
            "This file is not a valid image or it is corrupted. "
            f"({type(exc).__name__})"
        ) from exc

    try:
        raw = Image.open(io.BytesIO(data))   # verify() invalidates the object
        w, h = raw.size
        if (w * h) / 1e6 > MAX_MEGAPIXELS:
            raise InvalidImageError(
                f"Image is too large ({w}×{h}, {(w*h)/1e6:.0f} MP). "
                f"The maximum supported size is {MAX_MEGAPIXELS} MP."
            )
        fmt = raw.format or ext.lstrip(".").upper()
        n_frames = getattr(raw, "n_frames", 1)
        raw = ImageOps.exif_transpose(raw)
        raw.load()                          # full decode — catches truncated files
    except InvalidImageError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"The image could not be decoded: {exc}") from exc

    original_mode = raw.mode
    rgb = convert_to_rgb(raw)
    w, h = rgb.size

    warnings, info = [], []
    if min(w, h) < SMALL_IMAGE_PX:
        warnings.append(
            f"Very small image ({w}×{h} px). It will be heavily upscaled, "
            "so the prediction may be less reliable."
        )
    if max(w, h) / max(1, min(w, h)) > EXTREME_ASPECT_RATIO:
        warnings.append(
            f"Unusual aspect ratio ({w}×{h}). The centre crop used by the model "
            "will discard the outer parts of the image."
        )
    if max(w, h) > LARGE_IMAGE_PX:
        info.append(f"Large image ({w}×{h} px); it is downscaled for the model.")
    if original_mode not in ("RGB", "L"):
        info.append(f"Colour mode '{original_mode}' was converted to RGB.")
    if n_frames > 1:
        info.append("Animated image detected; only the first frame is analysed.")

    return ImageCheck(image=rgb, width=w, height=h,
                      file_size_kb=round(len(data) / 1024, 1), format=fmt,
                      original_mode=original_mode, warnings=warnings, info=info)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(image: Image.Image) -> torch.Tensor:
    """Apply the project's evaluation transform (Resize 256 → CenterCrop 224 → Normalize)."""
    return get_eval_transform()(image).unsqueeze(0)


def tensor_to_preview(tensor: torch.Tensor) -> Image.Image:
    """De-normalise a (1,3,H,W) model input back to a viewable RGB image."""
    t = tensor.detach().cpu()[0]
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    arr = ((t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict(
    loaded: LoadedModel,
    image: Image.Image,
    on_stage: Optional[Callable[[str], None]] = None,
) -> Dict:
    """
    Run the trained model on one RGB image.

    on_stage(name) is called as each real processing stage begins, so the UI
    can report progress. No artificial delays are added.
    """
    stage = on_stage or (lambda _name: None)
    timings: Dict[str, float] = {}

    stage("preprocess")
    t0 = time.perf_counter()
    tensor = preprocess(image)
    timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000

    stage("forward")
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = loaded.model(tensor.to(loaded.device))
    _sync(loaded.device)
    timings["forward_ms"] = (time.perf_counter() - t0) * 1000

    stage("softmax")
    t0 = time.perf_counter()
    probs = torch.softmax(logits, dim=1)[0].cpu()
    idx = int(probs.argmax().item())
    timings["softmax_ms"] = (time.perf_counter() - t0) * 1000

    return {
        "predicted_index": idx,
        "predicted_class": CLASS_NAMES[idx],
        "prob_real": float(probs[0]),
        "prob_ai_generated": float(probs[1]),
        "confidence": float(probs[idx]),
        "logits": [float(x) for x in logits[0].cpu()],
        "input_tensor": tensor,
        "device": str(loaded.device),
        "timings": timings,
    }
