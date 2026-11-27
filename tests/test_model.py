"""
tests/test_model.py
Unit tests for src/model.py.
These tests do NOT run training. They verify model structure and behaviour only.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import create_model, model_summary, print_model_summary, unfreeze_backbone


# ── Test 1: Model creates without error ───────────────────────────────────────
def test_model_creation():
    model = create_model()
    assert model is not None
    print("  PASS  test_model_creation")


# ── Test 2: Output shape is [batch_size, 2] ───────────────────────────────────
def test_output_shape():
    model = create_model()
    model.eval()
    dummy = torch.zeros(4, 3, 224, 224).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (4, 2), f"Expected (4,2), got {out.shape}"
    print(f"  PASS  test_output_shape: {out.shape}")


# ── Test 3: Output contains finite values (no NaN / Inf) ─────────────────────
def test_output_finite():
    model = create_model()
    model.eval()
    dummy = torch.zeros(2, 3, 224, 224).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(dummy)
    assert torch.isfinite(out).all(), "Model output contains NaN or Inf"
    print("  PASS  test_output_finite")


# ── Test 4: Final classifier has exactly 2 outputs ───────────────────────────
def test_classifier_output_size():
    model = create_model()
    assert model.fc.out_features == 2, (
        f"Expected fc.out_features=2, got {model.fc.out_features}"
    )
    assert isinstance(model.fc, nn.Linear), (
        f"Expected nn.Linear, got {type(model.fc)}"
    )
    print(f"  PASS  test_classifier_output_size: fc.out_features={model.fc.out_features}")


# ── Test 5: Frozen backbone — only fc layer is trainable ─────────────────────
def test_frozen_backbone():
    model = create_model(freeze_backbone=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen    = [n for n, p in model.named_parameters() if not p.requires_grad]
    # Only fc.weight and fc.bias should be trainable
    assert all("fc" in n for n in trainable), (
        f"Non-fc params are trainable: {[n for n in trainable if 'fc' not in n]}"
    )
    assert len(frozen) > 0, "No parameters are frozen"
    print(f"  PASS  test_frozen_backbone: {len(trainable)} trainable, {len(frozen)} frozen")


# ── Test 6: Unfreezing enables all parameters ─────────────────────────────────
def test_unfreeze_backbone():
    model = create_model(freeze_backbone=True)
    unfreeze_backbone(model)
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert len(frozen) == 0, f"After unfreeze, {len(frozen)} params still frozen: {frozen[:3]}"
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    assert trainable == total, "Not all params are trainable after unfreeze"
    print(f"  PASS  test_unfreeze_backbone: all {trainable:,} params now trainable")


# ── Test 7: Forward pass on CPU ───────────────────────────────────────────────
def test_forward_pass_cpu():
    model = create_model().cpu()
    model.eval()
    dummy = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (2, 2)
    print(f"  PASS  test_forward_pass_cpu: output shape {out.shape}")


# ── Test 8: Output is logits, not probabilities ───────────────────────────────
def test_output_is_logits():
    """
    Softmax probabilities always sum to 1.0 per sample.
    Raw logits almost never sum to exactly 1.0.
    """
    model = create_model()
    model.eval()
    dummy = torch.randn(8, 3, 224, 224).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(dummy)
    row_sums = out.sum(dim=1)
    # If output were softmax probabilities, all row sums would be ~1.0
    assert not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3), (
        "Output appears to be softmax probabilities, not logits"
    )
    print(f"  PASS  test_output_is_logits: row sums are not 1.0 (confirmed logits)")


# ── Test 9: model_summary returns correct keys and types ─────────────────────
def test_model_summary():
    model = create_model(freeze_backbone=True)
    s = model_summary(model)
    required_keys = {
        "model_name", "pretrained", "freeze_backbone",
        "num_classes", "total_params", "trainable_params", "frozen_params", "device"
    }
    assert required_keys.issubset(s.keys()), f"Missing keys: {required_keys - s.keys()}"
    assert s["num_classes"]      == 2
    assert s["total_params"]     > 0
    assert s["trainable_params"] > 0
    assert s["frozen_params"]    > 0
    assert s["total_params"]     == s["trainable_params"] + s["frozen_params"]
    print(f"  PASS  test_model_summary: total={s['total_params']:,} "
          f"trainable={s['trainable_params']:,} frozen={s['frozen_params']:,}")


# ── Test 10: Invalid model name raises ValueError ─────────────────────────────
def test_invalid_model_name():
    try:
        create_model(model_name="vgg999")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "vgg999" in str(e)
        print(f"  PASS  test_invalid_model_name: raised ValueError correctly")


# ── Test 11: Non-pretrained model still has correct output shape ──────────────
def test_non_pretrained_shape():
    model = create_model(pretrained=False)
    model.eval()
    dummy = torch.zeros(2, 3, 224, 224).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (2, 2)
    print(f"  PASS  test_non_pretrained_shape: {out.shape}")


# ── Test 12: Configurable num_classes ────────────────────────────────────────
def test_configurable_num_classes():
    model = create_model(num_classes=2, pretrained=False)
    assert model.fc.out_features == 2
    print(f"  PASS  test_configurable_num_classes: out_features={model.fc.out_features}")


# ── Runner ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        test_model_creation,
        test_output_shape,
        test_output_finite,
        test_classifier_output_size,
        test_frozen_backbone,
        test_unfreeze_backbone,
        test_forward_pass_cpu,
        test_output_is_logits,
        test_model_summary,
        test_invalid_model_name,
        test_non_pretrained_shape,
        test_configurable_num_classes,
    ]

    print()
    print("=" * 52)
    print("  Running Model Tests")
    print("=" * 52)

    # Print summary once before tests
    print("  Loading pretrained ResNet-18 ...")
    model = create_model()
    print_model_summary(model)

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
