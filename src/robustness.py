"""
robustness.py
Adversarial and real-world perturbation stress testing for the AI Image Detector.

Evaluates detector stability against common distortions:
  - JPEG recompression
  - Gaussian blur
  - Additive Gaussian noise
  - Brightness / Contrast shifts
  - Downsampling & Rescaling

Helps researchers and practitioners determine if a model prediction is robust
or fragile under standard transmission/editing degradations.
"""

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.inference import LoadedModel, predict


PERTURBATION_TYPES = {
    "jpeg": "JPEG Compression",
    "blur": "Gaussian Blur",
    "noise": "Gaussian Noise",
    "brightness": "Brightness Variation",
    "contrast": "Contrast Variation",
}

DEFAULT_LEVELS = {
    "jpeg": [95, 80, 65, 50, 35, 20],               # Quality factors
    "blur": [0.0, 0.75, 1.5, 2.5, 4.0, 6.0],        # Radius in pixels
    "noise": [0.0, 0.02, 0.05, 0.08, 0.12, 0.18],   # Noise standard deviation
    "brightness": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6],   # Multiplier
    "contrast": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6],     # Multiplier
}


def apply_perturbation(image: Image.Image, ptype: str, value: float) -> Image.Image:
    """Apply a single perturbation to an image and return the modified PIL Image."""
    rgb = image.convert("RGB")

    if ptype == "jpeg":
        quality = int(round(value))
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=max(5, min(100, quality)))
        buf.seek(0)
        return Image.open(buf)

    elif ptype == "blur":
        radius = float(value)
        if radius <= 0.05:
            return rgb
        return rgb.filter(ImageFilter.GaussianBlur(radius=radius))

    elif ptype == "noise":
        std = float(value)
        if std <= 0.005:
            return rgb
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        noise = np.random.normal(loc=0.0, scale=std, size=arr.shape)
        noisy = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))

    elif ptype == "brightness":
        factor = float(value)
        enhancer = ImageEnhance.Brightness(rgb)
        return enhancer.enhance(factor)

    elif ptype == "contrast":
        factor = float(value)
        enhancer = ImageEnhance.Contrast(rgb)
        return enhancer.enhance(factor)

    return rgb


def run_robustness_test(
    detector: LoadedModel,
    image: Image.Image,
    ptype: str = "jpeg",
    levels: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Run the model across multiple perturbation severities and measure prediction stability.

    Returns:
        dict containing:
          - 'perturbation_type': str
          - 'levels': list of tested values
          - 'baseline_prediction': dict
          - 'results': list of dicts with level, preview, prob_real, prob_ai, predicted_class
          - 'stability_score': percentage of levels where prediction matched baseline
          - 'confidence_drop': maximum confidence drop observed
          - 'verdict_flipped': bool
    """
    if levels is None:
        levels = DEFAULT_LEVELS.get(ptype, [90, 70, 50, 30])

    # Baseline prediction on original image
    baseline = predict(detector, image)
    baseline_class = baseline["predicted_class"]
    baseline_conf = baseline["confidence"]

    results = []
    consistent_count = 0
    max_conf_drop = 0.0
    verdict_flipped = False

    for val in levels:
        perturbed_img = apply_perturbation(image, ptype, val)
        pred = predict(detector, perturbed_img)

        is_match = pred["predicted_class"] == baseline_class
        if is_match:
            consistent_count += 1
        else:
            verdict_flipped = True

        conf_diff = baseline_conf - pred["confidence"]
        if conf_diff > max_conf_drop:
            max_conf_drop = conf_diff

        results.append({
            "level": val,
            "image": perturbed_img,
            "predicted_class": pred["predicted_class"],
            "prob_real": pred["prob_real"],
            "prob_ai_generated": pred["prob_ai_generated"],
            "confidence": pred["confidence"],
            "matches_baseline": is_match,
        })

    stability_score = (consistent_count / len(levels)) * 100.0 if levels else 100.0

    return {
        "perturbation_type": ptype,
        "perturbation_label": PERTURBATION_TYPES.get(ptype, ptype.title()),
        "levels": levels,
        "baseline_class": baseline_class,
        "baseline_conf": baseline_conf,
        "results": results,
        "stability_score": stability_score,
        "max_confidence_drop": max(0.0, float(max_conf_drop)),
        "verdict_flipped": verdict_flipped,
    }
