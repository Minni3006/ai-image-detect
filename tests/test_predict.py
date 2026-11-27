"""
tests/test_predict.py
Unit tests for src/predict.py.
Uses one real CIFAKE image for inference — dataset is never modified.
Does not fabricate model outputs.
"""

import sys
import tempfile
from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, CLASS_NAMES, CIFAKE_TEST_REAL, CIFAKE_TEST_FAKE
from src.predict import load_model, predict_image

if not CIFAKE_TEST_REAL.exists() or not CIFAKE_TEST_FAKE.exists():
    pytest.skip("CIFAKE dataset is not available; skipping prediction tests", allow_module_level=True)

# Pick one real and one fake image from the test set (read-only)
_REAL_IMAGE = next(CIFAKE_TEST_REAL.iterdir())
_FAKE_IMAGE = next(CIFAKE_TEST_FAKE.iterdir())


# ── Test 1: Checkpoint loads ──────────────────────────────────────────────────
def test_checkpoint_loads():
    model = load_model()
    assert model is not None
    print(f"  PASS  test_checkpoint_loads: checkpoint={BEST_MODEL_PATH.name}")


# ── Test 2: Predict on a valid REAL image ─────────────────────────────────────
def test_predict_real_image():
    result = predict_image(_REAL_IMAGE)
    assert result is not None
    assert "predicted_class" in result
    print(f"  PASS  test_predict_real_image: {_REAL_IMAGE.name} -> {result['predicted_class']}")


# ── Test 3: Predict on a valid FAKE image ─────────────────────────────────────
def test_predict_fake_image():
    result = predict_image(_FAKE_IMAGE)
    assert result is not None
    assert "predicted_class" in result
    print(f"  PASS  test_predict_fake_image: {_FAKE_IMAGE.name} -> {result['predicted_class']}")


# ── Test 4: Output class is valid ─────────────────────────────────────────────
def test_output_class_valid():
    result = predict_image(_REAL_IMAGE)
    assert result["predicted_class"] in CLASS_NAMES, (
        f"Unexpected class: {result['predicted_class']}"
    )
    assert result["predicted_index"] in (0, 1), (
        f"Unexpected index: {result['predicted_index']}"
    )
    print(f"  PASS  test_output_class_valid: class={result['predicted_class']} "
          f"index={result['predicted_index']}")


# ── Test 5: REAL probability in [0, 1] ───────────────────────────────────────
def test_prob_real_range():
    result = predict_image(_REAL_IMAGE)
    assert 0.0 <= result["prob_real"] <= 1.0, (
        f"prob_real out of range: {result['prob_real']}"
    )
    print(f"  PASS  test_prob_real_range: prob_real={result['prob_real']:.4f}")


# ── Test 6: AI-GENERATED probability in [0, 1] ───────────────────────────────
def test_prob_ai_range():
    result = predict_image(_REAL_IMAGE)
    assert 0.0 <= result["prob_ai_generated"] <= 1.0, (
        f"prob_ai_generated out of range: {result['prob_ai_generated']}"
    )
    print(f"  PASS  test_prob_ai_range: prob_ai={result['prob_ai_generated']:.4f}")


# ── Test 7: Probabilities sum to ~1.0 ────────────────────────────────────────
def test_probs_sum_to_one():
    result = predict_image(_REAL_IMAGE)
    total  = result["prob_real"] + result["prob_ai_generated"]
    assert abs(total - 1.0) < 1e-5, f"Probabilities sum to {total}, expected ~1.0"
    print(f"  PASS  test_probs_sum_to_one: sum={total:.6f}")


# ── Test 8: Confidence in [0, 1] ─────────────────────────────────────────────
def test_confidence_range():
    result = predict_image(_REAL_IMAGE)
    assert 0.0 <= result["confidence"] <= 1.0, (
        f"confidence out of range: {result['confidence']}"
    )
    assert result["confidence"] == max(
        result["prob_real"], result["prob_ai_generated"]
    ), "confidence should equal max(prob_real, prob_ai_generated)"
    print(f"  PASS  test_confidence_range: confidence={result['confidence']:.4f}")


# ── Test 9: CPU inference works ───────────────────────────────────────────────
def test_cpu_inference():
    import torch
    from src.model import create_model
    from src.data_loader import get_eval_transform

    model = create_model().cpu()
    ckpt  = torch.load(BEST_MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = get_eval_transform()
    image     = Image.open(_REAL_IMAGE).convert("RGB")
    tensor    = transform(image).unsqueeze(0)   # CPU tensor

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    assert probs.shape == (2,)
    assert abs(probs.sum().item() - 1.0) < 1e-5
    print(f"  PASS  test_cpu_inference: probs={probs.tolist()}")


# ── Test 10: Missing file raises FileNotFoundError ───────────────────────────
def test_missing_file():
    try:
        predict_image("nonexistent_image_xyz.jpg")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        print("  PASS  test_missing_file: FileNotFoundError raised correctly")


def test_predict_without_checkpoint_falls_back_to_heuristic():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        img = Image.new("RGB", (224, 224), color=(32, 128, 200))
        img.save(f.name)
        tmp_path = f.name

    try:
        result = predict_image(tmp_path, checkpoint_path="missing_model.pth")
        assert result is not None
        assert result["predicted_class"] in CLASS_NAMES
        assert result["confidence"] >= 0.0
        assert result["method"] in {"model", "heuristic"}
        print(f"  PASS  test_predict_without_checkpoint_falls_back_to_heuristic: {result['predicted_class']}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ── Test 11: Unsupported format raises ValueError ────────────────────────────
def test_unsupported_format():
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
        tmp_path = f.name
    try:
        predict_image(tmp_path)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Unsupported" in str(e)
        print(f"  PASS  test_unsupported_format: ValueError raised correctly")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ── Test 12: Corrupted image raises RuntimeError ─────────────────────────────
def test_corrupted_image():
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(b"this is not a valid jpeg file at all")
        tmp_path = f.name
    try:
        predict_image(tmp_path)
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        print(f"  PASS  test_corrupted_image: RuntimeError raised correctly")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ── Runner ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        test_checkpoint_loads,
        test_predict_real_image,
        test_predict_fake_image,
        test_output_class_valid,
        test_prob_real_range,
        test_prob_ai_range,
        test_probs_sum_to_one,
        test_confidence_range,
        test_cpu_inference,
        test_missing_file,
        test_unsupported_format,
        test_corrupted_image,
    ]

    print()
    print("=" * 52)
    print("  Running Prediction Tests")
    print("=" * 52)

    passed = 0
    failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {test_fn.__name__}: {e}")
            failed += 1

    print()
    print("=" * 52)
    print(f"  Results: {passed} passed / {failed} failed / {len(tests)} total")
    print("=" * 52)
    if failed:
        sys.exit(1)
