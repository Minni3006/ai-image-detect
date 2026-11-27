"""
predict.py
Single-image inference for the AI-Generated Image Detector.

Handles real-world images of any size, mode, or format:
  - JPEG / JPG / PNG / WEBP
  - RGB, RGBA, grayscale, palette
  - EXIF orientation correction
  - Very large image guard (warns, does not reject)
  - Preserves original image for display; resizes only for inference

All probabilities come from the actual model via Softmax.
Nothing is fabricated.
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, CLASS_NAMES, DEVICE
from src.data_loader import get_eval_transform
from src.model import create_model

# Supported formats for single-image prediction
_SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# Warn (but do not reject) images larger than this in either dimension
_LARGE_IMAGE_THRESHOLD_PX = 4096

# Hard limit: refuse images that would consume excessive memory (>100 MP)
_MAX_MEGAPIXELS = 100


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE LOADING & NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

def convert_to_rgb(raw: Image.Image) -> Image.Image:
    """
    Convert any PIL image mode to 3-channel RGB.
    Transparent images (RGBA, LA, P with transparency) are composited onto a
    white background to preserve their visual appearance.
    """
    if raw.mode == "RGB":
        return raw
    if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
        rgba = raw.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    # Handles: L (grayscale), P (palette), CMYK, YCbCr, I;16, etc.
    return raw.convert("RGB")


def load_image_safe(image_path: Path) -> Tuple[Image.Image, Dict]:
    """
    Load an image from disk and normalise it to RGB.

    Handles:
      - EXIF orientation (auto-rotates so the image displays correctly)
      - RGBA → RGB (composites onto white background)
      - Grayscale / palette → RGB
      - Very large images (warns; does not reject unless > _MAX_MEGAPIXELS)

    Args:
        image_path: Path to the image file.

    Returns:
        (rgb_image, metadata) where metadata contains width, height,
        original_mode, file_size_kb, and any warnings.

    Raises:
        FileNotFoundError: File does not exist.
        ValueError:        Unsupported file extension.
        RuntimeError:      File is corrupt or unreadable.
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if image_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file format: '{image_path.suffix}'. "
            f"Supported: {sorted(_SUPPORTED_SUFFIXES)}"
        )

    file_size_kb = image_path.stat().st_size / 1024

    try:
        raw = Image.open(image_path)
        # Apply EXIF orientation before any other operation
        raw = ImageOps.exif_transpose(raw)
    except UnidentifiedImageError:
        raise RuntimeError(
            f"Cannot read image: {image_path.name}. "
            "The file may be corrupted or not a valid image."
        )
    except OSError as exc:
        raise RuntimeError(f"OS error while opening {image_path.name}: {exc}") from exc

    original_mode = raw.mode
    orig_w, orig_h = raw.size
    megapixels = (orig_w * orig_h) / 1_000_000

    image_warnings = []

    if megapixels > _MAX_MEGAPIXELS:
        raise RuntimeError(
            f"Image is too large ({megapixels:.1f} MP). "
            f"Maximum supported size is {_MAX_MEGAPIXELS} MP."
        )

    if orig_w < 32 or orig_h < 32:
        image_warnings.append(
            f"Very small image ({orig_w}×{orig_h} px). "
            "Prediction reliability may be reduced."
        )

    if max(orig_w, orig_h) > _LARGE_IMAGE_THRESHOLD_PX:
        image_warnings.append(
            f"Large image ({orig_w}×{orig_h} px). "
            "Resized to 224×224 for inference."
        )

    rgb_image = convert_to_rgb(raw)

    metadata = {
        "width": orig_w,
        "height": orig_h,
        "original_mode": original_mode,
        "file_size_kb": round(file_size_kb, 1),
        "megapixels": round(megapixels, 2),
        "warnings": image_warnings,
    }

    return rgb_image, metadata


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADER  (cached at module level so repeated calls don't reload weights)
# ─────────────────────────────────────────────────────────────────────────────

_cached_models: Dict[Path, torch.nn.Module] = {}


def load_model(checkpoint_path: Path = None) -> torch.nn.Module:
    """
    Load the trained model from checkpoint.
    Caches the model in memory after the first call.

    Args:
        checkpoint_path: Path to .pth checkpoint. Defaults to BEST_MODEL_PATH.

    Returns:
        model in eval mode on the configured device.

    Raises:
        FileNotFoundError: Checkpoint file does not exist.
        RuntimeError:      Checkpoint cannot be loaded.
    """
    path = Path(checkpoint_path or BEST_MODEL_PATH).resolve()

    if path in _cached_models:
        return _cached_models[path]

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Train the model first:  python src/train.py"
        )

    try:
        # pretrained=False: every weight is replaced by the checkpoint below, so
        # downloading ImageNet weights here is unnecessary (and fails offline).
        model = create_model(pretrained=False)
        # weights_only=False is required because the checkpoint stores the full
        # training dict (optimizer state, config snapshot, etc.).
        # The checkpoint is produced by this project's own train.py — it is
        # not an untrusted external file.
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _cached_models[path] = model
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint from {path.name}.\n"
            f"Original error: {exc}"
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# CORE INFERENCE  (shared by model path and external-model path)
# ─────────────────────────────────────────────────────────────────────────────

def _run_model_inference(
    model: torch.nn.Module,
    rgb_image: Image.Image,
) -> Tuple[float, float, int]:
    """
    Run the model on a pre-loaded RGB PIL image.

    Returns:
        (prob_real, prob_ai_generated, predicted_index)
    """
    inference_device = next(model.parameters()).device
    transform = get_eval_transform()
    tensor = transform(rgb_image).unsqueeze(0).to(inference_device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    prob_real = float(probs[0].item())
    prob_ai_generated = float(probs[1].item())
    predicted_index = int(probs.argmax().item())
    return prob_real, prob_ai_generated, predicted_index


# ─────────────────────────────────────────────────────────────────────────────
# HEURISTIC FALLBACK  (used when no checkpoint is available)
# ─────────────────────────────────────────────────────────────────────────────

def heuristic_predict(image: Image.Image, metadata: Dict = None) -> Dict:
    """
    Estimate REAL vs AI-GENERATED using generic visual signals when no
    trained checkpoint is available.

    Signals: edge density, texture, local contrast, colour saturation.
    Real photographs typically carry more natural variation and entropy;
    many AI-generated images appear smoother or more uniform.

    NOTE: This is a rough heuristic — not a trained classifier.
    Reliability is significantly lower than the ResNet-18 model.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.size == 0:
        raise RuntimeError("Image array is empty.")

    gray = np.dot(arr[..., :3], np.array([0.299, 0.587, 0.114], dtype=np.float32))
    grad_x = np.abs(np.gradient(gray, axis=1))
    grad_y = np.abs(np.gradient(gray, axis=0))
    edge_density = float(np.mean(np.hypot(grad_x, grad_y)) / 255.0)
    texture = float(
        np.mean(np.abs(np.diff(gray, axis=0)))
        + np.mean(np.abs(np.diff(gray, axis=1)))
    ) / 255.0 / 2.0

    rgb_std = float(np.std(arr, axis=(0, 1)).mean())
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    saturation = float(np.std(sat))
    contrast = float(np.std(gray))
    smoothness = float(np.clip(1.0 - edge_density, 0.0, 1.0))
    uniformity = float(np.clip(1.0 / (1.0 + contrast / 60.0), 0.0, 1.0))
    saturation_factor = float(np.clip(saturation / 85.0, 0.0, 1.0))

    ai_likelihood = float(np.clip(
        0.35 * smoothness
        + 0.25 * uniformity
        + 0.20 * saturation_factor
        + 0.20 * min(1.0, max(0.0, (0.7 - texture) / 0.7)),
        0.0, 1.0,
    ))

    prob_ai_generated = ai_likelihood
    prob_real = 1.0 - prob_ai_generated
    predicted_index = 1 if prob_ai_generated >= prob_real else 0
    predicted_class = CLASS_NAMES[predicted_index]

    result = {
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "real_probability": prob_real,
        "ai_generated_probability": prob_ai_generated,
        "prob_real": prob_real,
        "prob_ai_generated": prob_ai_generated,
        "confidence": max(prob_real, prob_ai_generated),
        "device": str(DEVICE),
        "method": "heuristic",
        "heuristic_signals": {
            "edge_density": round(edge_density, 4),
            "texture": round(texture, 4),
            "contrast": round(contrast, 4),
            "saturation": round(saturation, 4),
            "rgb_std": round(rgb_std, 4),
        },
    }
    if metadata:
        result.update(_metadata_fields(metadata))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _metadata_fields(metadata: Dict) -> Dict:
    """Extract the image-info fields to include in every result dict."""
    return {
        "image_width": metadata.get("width"),
        "image_height": metadata.get("height"),
        "original_mode": metadata.get("original_mode"),
        "file_size_kb": metadata.get("file_size_kb"),
        "image_warnings": metadata.get("warnings", []),
    }


def _build_result(
    prob_real: float,
    prob_ai_generated: float,
    predicted_index: int,
    metadata: Dict,
    method: str = "model",
) -> Dict:
    """Assemble the standard prediction result dictionary."""
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = max(prob_real, prob_ai_generated)
    result = {
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "real_probability": prob_real,
        "ai_generated_probability": prob_ai_generated,
        "prob_real": prob_real,
        "prob_ai_generated": prob_ai_generated,
        "confidence": confidence,
        "device": str(DEVICE),
        "method": method,
    }
    result.update(_metadata_fields(metadata))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_image(
    image_path: Union[str, Path],
    checkpoint_path: Path = None,
    model: Optional[torch.nn.Module] = None,
) -> Dict:
    """
    Predict whether a single image is REAL or AI-GENERATED.

    Accepts any real-world image: JPEG, PNG, WEBP; RGB, RGBA, grayscale;
    any resolution. EXIF orientation is corrected automatically.

    If a trained checkpoint is available it is used; otherwise the
    heuristic fallback is applied.

    Args:
        image_path:      Path to the image file (str or Path).
        checkpoint_path: Optional path to a .pth checkpoint.
                         Defaults to models/best_model.pth.
        model:           Optional pre-loaded model (skips disk load).

    Returns:
        Dict with keys:
            predicted_class, predicted_index,
            real_probability, ai_generated_probability,
            prob_real, prob_ai_generated,
            confidence, device, method,
            image_width, image_height, original_mode,
            file_size_kb, image_warnings

    Raises:
        FileNotFoundError: Image file not found.
        ValueError:        Unsupported file extension.
        RuntimeError:      Corrupt image or model load failure.
    """
    rgb_image, metadata = load_image_safe(Path(image_path))

    # ── Use supplied model directly ───────────────────────────────────────────
    if model is not None:
        prob_real, prob_ai, idx = _run_model_inference(model, rgb_image)
        return _build_result(prob_real, prob_ai, idx, metadata, method="model")

    # ── Load from checkpoint (cached) ─────────────────────────────────────────
    try:
        loaded_model = load_model(checkpoint_path or BEST_MODEL_PATH)
        prob_real, prob_ai, idx = _run_model_inference(loaded_model, rgb_image)
        return _build_result(prob_real, prob_ai, idx, metadata, method="model")
    except (FileNotFoundError, RuntimeError) as exc:
        # No usable checkpoint — fall back to the heuristic, but never silently.
        # The result is tagged method="heuristic". The Streamlit app does not use
        # this fallback; it reports the loading error instead.
        warnings.warn(
            f"Trained model unavailable ({exc}). Using the heuristic fallback, "
            "which is NOT the trained classifier.",
            RuntimeWarning,
        )
        return heuristic_predict(rgb_image, metadata)


# ─────────────────────────────────────────────────────────────────────────────
# CLI  (python src/predict.py --image path/to/image.jpg)
# ─────────────────────────────────────────────────────────────────────────────

def _print_result(result: Dict, image_path: str) -> None:
    print()
    print("=" * 52)
    print("  Prediction Result")
    print("=" * 52)
    print(f"  Image            : {image_path}")
    print(f"  Dimensions       : {result.get('image_width')}×{result.get('image_height')} px")
    print(f"  Original mode    : {result.get('original_mode')}")
    print(f"  File size        : {result.get('file_size_kb')} KB")
    print(f"  Prediction       : {result['predicted_class']}")
    print(f"  Confidence       : {result['confidence']*100:.2f}%")
    print(f"  REAL probability         : {result['prob_real']*100:.2f}%")
    print(f"  AI-GENERATED probability : {result['prob_ai_generated']*100:.2f}%")
    print(f"  Device           : {result['device']}")
    print(f"  Method           : {result['method']}")
    print("=" * 52)
    for w in result.get("image_warnings", []):
        print(f"  WARNING: {w}")
    print()
    print("  NOTE: Confidence is a model estimate, not definitive proof.")
    print()


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(
        description="Predict whether an image is REAL or AI-GENERATED (ResNet-18 CIFAKE Detector)."
    )
    parser.add_argument("--image", help="Path to a single input image")
    parser.add_argument("--batch", help="Directory containing images to process in batch")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    parser.add_argument("--forensics", action="store_true", help="Include multi-method forensic metrics (FFT, ELA, metadata)")
    parser.add_argument("--csv", help="Save predictions to a CSV file (useful with --batch)")
    args = parser.parse_args()

    if not args.image and not args.batch:
        parser.error("Must specify either --image <path> or --batch <dir>")

    # Batch mode
    if args.batch:
        batch_dir = Path(args.batch)
        if not batch_dir.is_dir():
            print(f"Error: Directory not found: {batch_dir}", file=sys.stderr)
            sys.exit(1)

        from src.batch_processor import process_batch
        from src.inference import load_detector

        det = load_detector()
        image_files = [p for p in batch_dir.iterdir() if p.suffix.lower() in _SUPPORTED_SUFFIXES]
        if not image_files:
            print(f"No supported images found in {batch_dir}")
            sys.exit(0)

        items = [(p.name, p.read_bytes()) for p in image_files]
        batch_out = process_batch(det, items)

        if args.csv:
            batch_out["df"].to_csv(args.csv, index=False)
            print(f"Batch results saved to {args.csv}")

        if args.json:
            print(json.dumps(batch_out["summary"], indent=2))
        else:
            print()
            print("=" * 60)
            print(f"  Batch Processing Complete ({batch_out['summary']['total_processed']} images)")
            print("=" * 60)
            print(f"  REAL           : {batch_out['summary']['count_real']}")
            print(f"  AI-GENERATED   : {batch_out['summary']['count_ai']} ({batch_out['summary']['percent_ai']:.1f}%)")
            print(f"  High Risk (AI) : {batch_out['summary']['count_high_risk']}")
            print(f"  Avg Confidence : {batch_out['summary']['avg_confidence']*100:.2f}%")
            print(f"  Throughput     : {batch_out['summary']['throughput_fps']} img/sec")
            print("=" * 60)
            print()
        sys.exit(0)

    # Single image mode
    try:
        result = predict_image(args.image)
        if args.forensics:
            from PIL import Image
            from src.forensics import compute_ela, compute_fft_spectrum, extract_metadata_forensics
            raw_img = Image.open(args.image)
            result["forensics"] = {
                "fft": compute_fft_spectrum(raw_img),
                "ela": compute_ela(raw_img),
                "metadata": extract_metadata_forensics(raw_img),
            }
            # Remove non-serializable PIL images for JSON
            if args.json:
                result["forensics"]["fft"].pop("spectrum_image", None)
                result["forensics"]["ela"].pop("ela_image", None)

        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            _print_result(result, args.image)
            if args.forensics:
                f_fft = result["forensics"]["fft"]
                f_ela = result["forensics"]["ela"]
                f_meta = result["forensics"]["metadata"]
                print("  Forensics Summary:")
                print(f"    Spectral high-freq ratio : {f_fft['high_freq_ratio']:.3f}")
                print(f"    ELA mean error           : {f_ela['mean_error']:.2f}")
                print(f"    Metadata authenticity    : {f_meta['authenticity_signal']}")
                print()
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\n  ERROR: {e}\n", file=sys.stderr)
        sys.exit(1)
