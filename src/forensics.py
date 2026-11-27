"""
forensics.py
Multi-method forensic analysis tools for image integrity and synthetic artifact detection.

Methods:
  1. 2D Fast Fourier Transform (FFT) Spectral Analysis:
     Detects periodic frequency spikes and high-frequency energy anomalies typical
     of GAN/diffusion deconvolution and upsampling grid artifacts.
  2. Error Level Analysis (ELA):
     Measures compression error discrepancy by re-saving at a fixed JPEG quality
     and magnifying differences between regions.
  3. Noise Residual / Sensor Pattern Analysis:
     Extracts high-frequency sensor noise layer (PRNU approximation) and analyzes
     cross-quadrant uniformity.
  4. Metadata & Provenance Inspector:
     Extracts EXIF tags, PNG text chunks, and scans for known AI generator
     prompts, workflows, or C2PA / Content Credentials markers.
"""

import io
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi
from matplotlib import colormaps
from PIL import ExifTags, Image, ImageChops


def compute_fft_spectrum(image: Image.Image) -> Dict[str, Any]:
    """
    Compute 2D Fast Fourier Transform (FFT) magnitude spectrum of an image.

    AI generators (especially GANs and Diffusion models with upsampling layers)
    frequently produce periodic frequency artifacts or unnatural high-frequency
    energy distributions compared to natural camera sensors.

    Returns:
        dict containing:
          - 'spectrum_image': Colormapped PIL Image of the 2D log magnitude spectrum
          - 'high_freq_ratio': Ratio of high-frequency energy to total spectral energy
          - 'spectral_entropy': Measure of spectral energy distribution complexity
          - 'radial_profile': 1D azimuthal radial mean spectrum
          - 'summary': Human-readable forensic interpretation
    """
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # 2D FFT and center zero-frequency component
    fft = np.fft.fft2(arr)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    # Log scale to make wide dynamic range visible
    log_magnitude = np.log1p(magnitude)

    # Normalize to [0, 1] for visualization
    mag_min = float(log_magnitude.min())
    mag_max = float(log_magnitude.max())
    norm_mag = (log_magnitude - mag_min) / (mag_max - mag_min + 1e-8)

    # Apply colormap (inferno highlights high-frequency peaks clearly)
    heat = (colormaps["inferno"](norm_mag)[..., :3] * 255).astype(np.uint8)
    spectrum_img = Image.fromarray(heat)

    # Compute high-frequency energy ratio
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = np.sqrt(cx**2 + cy**2)

    # Low frequency: inner 25% radius; High frequency: outer 50% radius
    low_freq_mask = r < (max_r * 0.25)
    high_freq_mask = r >= (max_r * 0.50)

    total_energy = float(np.sum(magnitude))
    high_freq_energy = float(np.sum(magnitude[high_freq_mask]))
    high_freq_ratio = high_freq_energy / (total_energy + 1e-8)

    # Radial profile (azimuthal average)
    r_int = r.astype(np.int32)
    radial_bins = min(int(max_r), 100)
    radial_profile = []
    for bi in range(radial_bins):
        mask = (r_int >= bi * max_r / radial_bins) & (r_int < (bi + 1) * max_r / radial_bins)
        if np.any(mask):
            radial_profile.append(float(np.mean(log_magnitude[mask])))
        else:
            radial_profile.append(0.0)

    # Normalized spectral entropy
    prob = magnitude.ravel() / (total_energy + 1e-8)
    prob = prob[prob > 0]
    spectral_entropy = float(-np.sum(prob * np.log2(prob)) / np.log2(len(prob) + 1e-8))

    # Interpret findings
    if high_freq_ratio > 0.45:
        summary = (
            "Elevated high-frequency energy detected. This can occur with synthetic "
            "upscaling artifacts, checkerboard textures, or sharp uncompressed graphics."
        )
    elif high_freq_ratio < 0.15:
        summary = (
            "Muffled high-frequency spectrum. Typical of heavily smoothed, denoised, "
            "or low-detail imagery."
        )
    else:
        summary = "Balanced frequency spectrum typical of natural camera capture or realistic rendering."

    return {
        "spectrum_image": spectrum_img,
        "high_freq_ratio": high_freq_ratio,
        "spectral_entropy": spectral_entropy,
        "radial_profile": radial_profile,
        "summary": summary,
    }


def compute_ela(
    image: Image.Image,
    quality: int = 90,
    scale: int = 15,
) -> Dict[str, Any]:
    """
    Perform Error Level Analysis (ELA).

    ELA resaves the image at a specified JPEG compression level and computes
    the difference between original and resaved pixels. In genuine camera photos,
    homogeneous surfaces compress similarly. In composite or synthetic images,
    edges, generative artifacts, or spliced elements exhibit sharply contrasting
    compression error levels.

    Returns:
        dict with 'ela_image', 'mean_error', 'max_error', 'error_std', 'summary'.
    """
    rgb = image.convert("RGB")

    # Resave to JPEG in memory
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)

    # Difference between original and resaved
    diff = ImageChops.difference(rgb, resaved)
    diff_arr = np.asarray(diff, dtype=np.float32)

    mean_err = float(np.mean(diff_arr))
    max_err = float(np.max(diff_arr))
    err_std = float(np.std(diff_arr))

    # Scale difference for clear visual inspection
    scaled = diff.point(lambda p: min(255, int(p * scale)))

    if mean_err > 18.0 or max_err > 180:
        summary = (
            f"High compression error variance (mean error: {mean_err:.1f}). "
            "Pronounced localized highlights suggest multi-generation compression, "
            "sharp synthetic edges, or high-contrast manipulation."
        )
    elif mean_err < 3.0:
        summary = (
            f"Low compression delta (mean error: {mean_err:.1f}). Image closely matches "
            f"the {quality}% JPEG compression grid or has minimal high-frequency detail."
        )
    else:
        summary = (
            f"Moderate, consistent error distribution (mean error: {mean_err:.1f}). "
            "Compression artifacts are uniformly dispersed across surfaces."
        )

    return {
        "ela_image": scaled,
        "mean_error": mean_err,
        "max_error": max_err,
        "error_std": err_std,
        "quality": quality,
        "scale": scale,
        "summary": summary,
    }


def compute_noise_residual(image: Image.Image) -> Dict[str, Any]:
    """
    Extract noise residual pattern and evaluate sensor noise uniformity.

    Physical digital cameras introduce Photo Response Non-Uniformity (PRNU)
    and sensor readout noise that is uniformly distributed across the sensor.
    AI generators synthesize pixels mathematically, often leaving regions
    that are unnaturally noiseless or texturally disjoint.

    Returns:
        dict with 'residual_image', 'noise_variance', 'uniformity_score', 'summary'.
    """
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    # 3x3 median filter estimates local structural content
    blurred = ndi.median_filter(arr, size=3)
    residual = arr - blurred

    # Variance of the residual
    total_var = float(np.var(residual))

    # Analyze noise uniformity across 4 quadrants
    h, w = arr.shape
    hy, hx = h // 2, w // 2
    quadrants = [
        residual[:hy, :hx],
        residual[:hy, hx:],
        residual[hy:, :hx],
        residual[hy:, hx:],
    ]
    quad_vars = [float(np.var(q)) for q in quadrants]
    min_v, max_v = min(quad_vars), max(quad_vars)
    uniformity_score = float(min_v / (max_v + 1e-8))

    # Magnify residual for visualization (center at 128)
    disp = np.clip((residual * 10.0 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    residual_img = Image.fromarray(disp).convert("RGB")

    if uniformity_score < 0.35:
        summary = (
            f"Low noise uniformity across quadrants ({uniformity_score*100:.1f}%). "
            "Discrepancies in local high-frequency noise can indicate regional editing or "
            "synthetic generation."
        )
    else:
        summary = (
            f"High noise uniformity ({uniformity_score*100:.1f}%). High-frequency residuals "
            "are distributed evenly across image regions."
        )

    return {
        "residual_image": residual_img,
        "noise_variance": total_var,
        "uniformity_score": uniformity_score,
        "quadrant_variances": quad_vars,
        "summary": summary,
    }


_AI_PROMPT_PATTERNS = [
    re.compile(r"\b(stable\s*diffusion|sdxl|midjourney|dall[- ]?e|novelai|comfyui|automatic1111)\b", re.I),
    re.compile(r"\b(steps:\s*\d+|sampler:\s*[\w+]+|cfg\s*scale:\s*[\d.]+|seed:\s*\d+)\b", re.I),
    re.compile(r"\b(adobe\s*firefly|content\s*credentials|c2pa)\b", re.I),
    re.compile(r"\b(civitai|flux(\.1)?|prompt:\s*[\w\s,]+)\b", re.I),
]


def extract_metadata_forensics(image: Image.Image) -> Dict[str, Any]:
    """
    Inspect image metadata, EXIF headers, and embedded text chunks for forensic cues.

    Identifies:
      - Camera Make / Model / Lens / Exposure (present in genuine photos)
      - Explicit AI generator parameter blocks (Automatic1111, ComfyUI, NovelAI)
      - C2PA / Content Credentials tags
      - Stripped / missing metadata signals
    """
    findings: List[str] = []
    ai_indicators: List[str] = []
    exif_data: Dict[str, Any] = {}
    software: Optional[str] = None
    camera_model: Optional[str] = None

    # Check image.info (PNG text chunks, JPEG comments)
    info_dict = getattr(image, "info", {}) or {}
    raw_text_corpus = ""

    for k, v in info_dict.items():
        if isinstance(v, (str, bytes)):
            text_val = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else str(v)
            raw_text_corpus += f" {k}:{text_val}"
            for pattern in _AI_PROMPT_PATTERNS:
                matches = pattern.findall(text_val)
                if matches:
                    matched_str = ", ".join(m if isinstance(m, str) else m[0] for m in matches[:3])
                    ai_indicators.append(f"Header '{k}' matches AI pattern: {matched_str}")

    # Inspect EXIF
    try:
        exif = image.get_exif()
        if exif:
            for tag_id, val in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif_data[tag_name] = str(val)[:120]
                if tag_name == "Software":
                    software = str(val)
                elif tag_name in ("Model", "Make"):
                    if not camera_model:
                        camera_model = str(val)
                    else:
                        camera_model += f" {val}"
                val_str = str(val)
                raw_text_corpus += f" {tag_name}:{val_str}"
                for pattern in _AI_PROMPT_PATTERNS:
                    matches = pattern.findall(val_str)
                    if matches:
                        matched_str = ", ".join(m if isinstance(m, str) else m[0] for m in matches[:3])
                        ai_indicators.append(f"EXIF '{tag_name}' matches AI pattern: {matched_str}")
    except Exception:
        pass

    # Deduplicate AI indicators
    ai_indicators = list(dict.fromkeys(ai_indicators))

    has_camera_hardware = bool(camera_model or any(k in exif_data for k in ("ExposureTime", "FNumber", "ISOSpeedRatings")))
    is_stripped = len(exif_data) == 0 and len(info_dict) <= 1

    if ai_indicators:
        authenticity_signal = "AI Marker Detected"
        status_color = "danger"
        findings.append(f"Identified {len(ai_indicators)} explicit AI generation signatures in file metadata.")
    elif has_camera_hardware:
        authenticity_signal = "Hardware EXIF Present"
        status_color = "ok"
        findings.append(f"Camera sensor metadata found: {camera_model or 'Present'}.")
    elif is_stripped:
        authenticity_signal = "Metadata Stripped"
        status_color = "neutral"
        findings.append("No hardware EXIF or generative metadata found (common in web/social media images).")
    else:
        authenticity_signal = "Standard Digital Metadata"
        status_color = "info"
        findings.append("Standard digital tags present without explicit camera or AI identifiers.")

    if software:
        findings.append(f"Software tag: {software}")

    return {
        "authenticity_signal": authenticity_signal,
        "status_color": status_color,
        "ai_indicators": ai_indicators,
        "findings": findings,
        "camera_model": camera_model,
        "software": software,
        "has_camera_hardware": has_camera_hardware,
        "is_stripped": is_stripped,
        "exif_count": len(exif_data),
        "exif_sample": dict(list(exif_data.items())[:8]),
    }
