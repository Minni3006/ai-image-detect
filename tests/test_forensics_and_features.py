"""
test_forensics_and_features.py
Unit tests for the new forensic modules, batch processor, robustness lab,
evidence sheets, report generation, sample library, and REST API.
"""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.batch_processor import batch_to_csv_bytes, process_batch
from src.forensics import (compute_ela, compute_fft_spectrum,
                           compute_noise_residual, extract_metadata_forensics)
from src.inference import load_detector
from src.reports import generate_forensic_report
from src.robustness import apply_perturbation, run_robustness_test
from src.samples import get_sample_specimens
from src.visualization import generate_forensic_evidence_sheet


@pytest.fixture
def dummy_rgb_image():
    np.random.seed(42)
    arr = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def loaded_model():
    return load_detector()


def test_fft_spectrum(dummy_rgb_image):
    res = compute_fft_spectrum(dummy_rgb_image)
    assert "spectrum_image" in res
    assert isinstance(res["spectrum_image"], Image.Image)
    assert 0.0 <= res["high_freq_ratio"] <= 1.0
    assert res["spectral_entropy"] >= 0.0
    assert len(res["radial_profile"]) > 0
    assert isinstance(res["summary"], str)


def test_error_level_analysis(dummy_rgb_image):
    res = compute_ela(dummy_rgb_image, quality=90, scale=10)
    assert "ela_image" in res
    assert isinstance(res["ela_image"], Image.Image)
    assert res["mean_error"] >= 0.0
    assert res["max_error"] >= 0.0
    assert res["quality"] == 90
    assert isinstance(res["summary"], str)


def test_noise_residual(dummy_rgb_image):
    res = compute_noise_residual(dummy_rgb_image)
    assert "residual_image" in res
    assert isinstance(res["residual_image"], Image.Image)
    assert 0.0 <= res["uniformity_score"] <= 1.0
    assert res["noise_variance"] >= 0.0
    assert len(res["quadrant_variances"]) == 4


def test_metadata_forensics(dummy_rgb_image):
    res = extract_metadata_forensics(dummy_rgb_image)
    assert "authenticity_signal" in res
    assert "status_color" in res
    assert isinstance(res["findings"], list)
    assert isinstance(res["ai_indicators"], list)


def test_sample_specimens():
    samples = get_sample_specimens()
    assert len(samples) >= 3
    for s in samples:
        assert Path(s["path"]).exists()
        assert s["title"]
        assert s["description"]


def test_forensic_evidence_sheet(dummy_rgb_image):
    sheet = generate_forensic_evidence_sheet(
        original=dummy_rgb_image,
        cam_overlay=dummy_rgb_image,
        fft_spectrum=dummy_rgb_image,
        ela_image=dummy_rgb_image,
        tile_size=100,
    )
    assert isinstance(sheet, Image.Image)
    assert sheet.size[0] >= 200
    assert sheet.size[1] >= 200


def test_forensic_report_generation(dummy_rgb_image):
    pred = {
        "predicted_class": "AI-GENERATED",
        "prob_real": 0.05,
        "prob_ai_generated": 0.95,
        "confidence": 0.95,
    }
    report_html = generate_forensic_report(
        image_name="test_sample.jpg",
        original_img=dummy_rgb_image,
        prediction_result=pred,
        gradcam_img=dummy_rgb_image,
        fft_img=dummy_rgb_image,
        ela_img=dummy_rgb_image,
        forensic_details={},
        device_name="Test CPU",
    )
    assert isinstance(report_html, str)
    assert "AI Generation Inspection Report" in report_html
    assert "test_sample.jpg" in report_html
    assert "95.0%" in report_html


def test_perturbations(dummy_rgb_image):
    jpeg_img = apply_perturbation(dummy_rgb_image, "jpeg", 50)
    assert isinstance(jpeg_img, Image.Image)
    blur_img = apply_perturbation(dummy_rgb_image, "blur", 2.0)
    assert isinstance(blur_img, Image.Image)
    noise_img = apply_perturbation(dummy_rgb_image, "noise", 0.05)
    assert isinstance(noise_img, Image.Image)


def test_robustness_test_runner(loaded_model, dummy_rgb_image):
    res = run_robustness_test(loaded_model, dummy_rgb_image, ptype="jpeg", levels=[90, 60])
    assert "stability_score" in res
    assert 0.0 <= res["stability_score"] <= 100.0
    assert len(res["results"]) == 2


def test_batch_processing(loaded_model, dummy_rgb_image):
    buf = io.BytesIO()
    dummy_rgb_image.save(buf, format="JPEG")
    raw_bytes = buf.getvalue()

    items = [("img1.jpg", raw_bytes), ("img2.jpg", raw_bytes)]
    batch_out = process_batch(loaded_model, items)

    assert "summary" in batch_out
    assert batch_out["summary"]["total_processed"] == 2
    assert batch_out["summary"]["successful"] == 2
    assert len(batch_out["records"]) == 2

    csv_bytes = batch_to_csv_bytes(batch_out["records"])
    assert b"img1.jpg" in csv_bytes
