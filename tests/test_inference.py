"""
tests/test_inference.py
Tests for the dashboard inference service, Grad-CAM and prediction history.
Uses synthetic images plus the real trained checkpoint; no outputs are mocked.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, CLASS_NAMES
from src.history import append_history, clear_history, history_csv_bytes, load_history, make_entry
from src.inference import (InvalidImageError, ModelLoadError, check_image_bytes, load_detector,
                           model_statistics, predict, tensor_to_preview)
from src.predict import predict_image
from src.visualization import grad_cam, overlay_heatmap

needs_checkpoint = pytest.mark.skipif(not BEST_MODEL_PATH.exists(), reason="checkpoint not available")


def _png_bytes(size=(64, 64), mode="RGB") -> bytes:
    """Deterministic random-noise PNG."""
    buf = io.BytesIO()
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(size[1], size[0], len(mode)), dtype=np.uint8)
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def detector():
    if not BEST_MODEL_PATH.exists():
        pytest.skip("checkpoint not available")
    return load_detector()


# ── Image checks ──────────────────────────────────────────────────────────────

def test_valid_image_passes():
    chk = check_image_bytes(_png_bytes(), "ok.png")
    assert chk.image.mode == "RGB" and (chk.width, chk.height) == (64, 64)
    assert chk.warnings == []


@pytest.mark.parametrize("data", [b"", b"not an image at all"])
def test_invalid_bytes_rejected(data):
    with pytest.raises(InvalidImageError):
        check_image_bytes(data, "bad.jpg")


def test_truncated_image_rejected():
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (10, 200, 30)).save(buf, format="JPEG")
    with pytest.raises(InvalidImageError):
        check_image_bytes(buf.getvalue()[:200], "truncated.jpg")


def test_unsupported_extension_rejected():
    with pytest.raises(InvalidImageError):
        check_image_bytes(_png_bytes(), "image.bmp")


def test_small_and_wide_images_warn_but_are_accepted():
    small = check_image_bytes(_png_bytes(size=(16, 16)), "small.png")
    assert any("small" in w.lower() for w in small.warnings)
    wide = check_image_bytes(_png_bytes(size=(600, 100)), "wide.png")
    assert any("aspect ratio" in w.lower() for w in wide.warnings)


def test_rgba_converted_to_rgb():
    chk = check_image_bytes(_png_bytes(mode="RGBA"), "alpha.png")
    assert chk.image.mode == "RGB" and chk.original_mode == "RGBA"


# ── Model loading ─────────────────────────────────────────────────────────────

def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(ModelLoadError):
        load_detector(tmp_path / "missing.pth")


def test_bad_checkpoint_format_raises(tmp_path):
    bad = tmp_path / "bad.pth"
    torch.save({"something": "else"}, bad)
    with pytest.raises(ModelLoadError):
        load_detector(bad)


def test_wrong_architecture_raises(tmp_path):
    bad = tmp_path / "wrong.pth"
    torch.save({"model_state_dict": {"fc.weight": torch.zeros(3, 3)}}, bad)
    with pytest.raises(ModelLoadError):
        load_detector(bad)


@needs_checkpoint
def test_model_statistics_are_real(detector):
    s = model_statistics(detector)
    assert s["total_params"] == sum(p.numel() for p in detector.model.parameters())
    assert s["total_params"] == s["trainable_params"] + s["frozen_params"]
    assert s["num_classes"] == 2 and s["in_features"] == 512
    assert not detector.model.training


# ── Prediction ────────────────────────────────────────────────────────────────

@needs_checkpoint
def test_predict_matches_legacy_pipeline(detector, tmp_path):
    """The dashboard path must give exactly the same output as src/predict.py."""
    data = _png_bytes(size=(80, 50))
    path = tmp_path / "img.png"
    path.write_bytes(data)
    new = predict(detector, check_image_bytes(data, "img.png").image)
    old = predict_image(path)
    assert old["method"] == "model"
    assert new["predicted_class"] == old["predicted_class"]
    assert abs(new["prob_ai_generated"] - old["prob_ai_generated"]) < 1e-5


@needs_checkpoint
def test_prediction_output_is_consistent(detector):
    r = predict(detector, check_image_bytes(_png_bytes(), "x.png").image)
    assert r["predicted_class"] in CLASS_NAMES
    assert abs(r["prob_real"] + r["prob_ai_generated"] - 1.0) < 1e-5
    assert r["confidence"] == max(r["prob_real"], r["prob_ai_generated"])
    assert tuple(r["input_tensor"].shape) == (1, 3, 224, 224)
    assert tensor_to_preview(r["input_tensor"]).size == (224, 224)
    assert set(r["timings"]) == {"preprocess_ms", "forward_ms", "softmax_ms"}


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

@needs_checkpoint
def test_gradcam_uses_real_model_and_leaves_weights_untouched(detector):
    r = predict(detector, check_image_bytes(_png_bytes(), "x.png").image)
    before = {k: v.clone() for k, v in detector.model.state_dict().items()}
    cam = grad_cam(detector.model, r["input_tensor"], r["predicted_index"])
    after = detector.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert cam["cam"].shape == (224, 224)
    assert 0.0 <= cam["cam"].min() and cam["cam"].max() <= 1.0
    assert abs(cam["probs"][1] - r["prob_ai_generated"]) < 1e-4
    assert not any(m._forward_hooks for m in detector.model.modules())   # hook removed
    assert overlay_heatmap(tensor_to_preview(r["input_tensor"]), cam["cam"]).size == (224, 224)


# ── History ───────────────────────────────────────────────────────────────────

def test_history_roundtrip(tmp_path):
    path = tmp_path / "h.csv"
    result = {"predicted_class": "REAL", "prob_real": 0.7, "prob_ai_generated": 0.3, "device": "cpu"}
    append_history(make_entry("a.jpg", result), path)
    append_history(make_entry("b.jpg", result), path)
    rows = load_history(path)
    assert [r["image_name"] for r in rows] == ["a.jpg", "b.jpg"]
    assert b"image_name" in history_csv_bytes(rows)
    clear_history(path)
    assert load_history(path) == []
