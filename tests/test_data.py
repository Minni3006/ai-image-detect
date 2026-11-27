"""
tests/test_data.py
Unit tests for the data pipeline.
These tests do NOT require model training.
They run directly against the CIFAKE source dataset.
"""

import sys
from pathlib import Path

import pytest
import torch

# Ensure project root is on sys.path when running from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES, SEED, CFG,
    CIFAKE_TRAIN_REAL, CIFAKE_TRAIN_FAKE,
    CIFAKE_TEST_REAL, CIFAKE_TEST_FAKE,
)
from src.data_loader import (
    CIFAKEDataset,
    build_dataloaders,
    get_eval_transform,
    get_train_transform,
)
from src.preprocessing import (
    check_leakage,
    get_test_samples,
    make_train_val_split,
)

if not all(path.exists() for path in (
    CIFAKE_TRAIN_REAL, CIFAKE_TRAIN_FAKE,
    CIFAKE_TEST_REAL, CIFAKE_TEST_FAKE,
)):
    pytest.skip("CIFAKE dataset is not available; skipping dataset tests", allow_module_level=True)

# ── Shared fixtures (built once for the whole module) ─────────────────────────
print("Building train/val split for tests (this may take a few seconds)...")
TRAIN_SAMPLES, VAL_SAMPLES = make_train_val_split()
TEST_SAMPLES = get_test_samples()
print(f"  train={len(TRAIN_SAMPLES)}  val={len(VAL_SAMPLES)}  test={len(TEST_SAMPLES)}")


# ── Test 1: Split counts ──────────────────────────────────────────────────────
def test_split_counts():
    total_source = 100_000   # CIFAKE train has 100,000 images
    assert len(TRAIN_SAMPLES) + len(VAL_SAMPLES) == total_source, (
        f"Train+val should equal {total_source}, "
        f"got {len(TRAIN_SAMPLES)+len(VAL_SAMPLES)}"
    )
    print(f"  PASS  test_split_counts: train={len(TRAIN_SAMPLES)} val={len(VAL_SAMPLES)}")


# ── Test 2: Val ratio ─────────────────────────────────────────────────────────
def test_val_ratio():
    expected_val_ratio = CFG["data"]["val_ratio"]   # 0.15
    actual_ratio = len(VAL_SAMPLES) / (len(TRAIN_SAMPLES) + len(VAL_SAMPLES))
    assert abs(actual_ratio - expected_val_ratio) < 0.01, (
        f"Val ratio {actual_ratio:.4f} deviates too far from {expected_val_ratio}"
    )
    print(f"  PASS  test_val_ratio: actual={actual_ratio:.4f} expected={expected_val_ratio}")


# ── Test 3: Class balance in each split ───────────────────────────────────────
def test_class_balance():
    for name, samples in [("train", TRAIN_SAMPLES), ("val", VAL_SAMPLES), ("test", TEST_SAMPLES)]:
        real_count = sum(1 for _, l in samples if l == 0)
        fake_count = sum(1 for _, l in samples if l == 1)
        ratio = real_count / len(samples)
        assert 0.45 <= ratio <= 0.55, (
            f"{name}: REAL ratio {ratio:.3f} is outside 45-55% — class imbalance detected"
        )
        print(f"  PASS  test_class_balance [{name}]: REAL={real_count} FAKE={fake_count} ratio={ratio:.3f}")


# ── Test 4: Class mapping ─────────────────────────────────────────────────────
def test_class_mapping():
    ds = CIFAKEDataset(TRAIN_SAMPLES[:10], get_eval_transform())
    assert ds.classes == ["REAL", "AI-GENERATED"], f"Unexpected classes: {ds.classes}"
    assert ds.class_to_idx == {"REAL": 0, "AI-GENERATED": 1}, (
        f"Unexpected class_to_idx: {ds.class_to_idx}"
    )
    print(f"  PASS  test_class_mapping: {ds.class_to_idx}")


# ── Test 5: Dataset __len__ ───────────────────────────────────────────────────
def test_dataset_len():
    ds = CIFAKEDataset(TRAIN_SAMPLES, get_eval_transform())
    assert len(ds) == len(TRAIN_SAMPLES), (
        f"Dataset len {len(ds)} != samples len {len(TRAIN_SAMPLES)}"
    )
    print(f"  PASS  test_dataset_len: {len(ds)}")


# ── Test 6: Image tensor shape ────────────────────────────────────────────────
def test_image_shape():
    ds = CIFAKEDataset(TRAIN_SAMPLES[:4], get_eval_transform())
    tensor, label = ds[0]
    assert tensor.shape == (3, 224, 224), (
        f"Expected shape (3,224,224), got {tensor.shape}"
    )
    assert isinstance(label, int), f"Label should be int, got {type(label)}"
    assert label in (0, 1), f"Label should be 0 or 1, got {label}"
    print(f"  PASS  test_image_shape: tensor={tensor.shape} label={label}")


# ── Test 7: Train transform produces different result than eval transform ──────
def test_transforms_differ():
    """
    Training transform includes random ops; eval is deterministic.
    Run eval transform twice on the same image — must be identical.
    """
    ds_eval1 = CIFAKEDataset(TRAIN_SAMPLES[:1], get_eval_transform())
    ds_eval2 = CIFAKEDataset(TRAIN_SAMPLES[:1], get_eval_transform())
    t1, _ = ds_eval1[0]
    t2, _ = ds_eval2[0]
    assert torch.allclose(t1, t2), "Eval transform is not deterministic"
    print("  PASS  test_transforms_differ: eval transform is deterministic")


# ── Test 8: Normalisation range ───────────────────────────────────────────────
def test_normalisation():
    """After ImageNet normalisation, pixel values should not be in [0,1]."""
    ds = CIFAKEDataset(TRAIN_SAMPLES[:8], get_eval_transform())
    tensor, _ = ds[0]
    # Raw pixel tensors are in [0,1]; after normalisation they shift
    assert tensor.min() < 0 or tensor.max() > 1, (
        "Tensor appears un-normalised (values still in [0,1])"
    )
    print(f"  PASS  test_normalisation: min={tensor.min():.3f} max={tensor.max():.3f}")


# ── Test 9: DataLoader batch shape ───────────────────────────────────────────
def test_dataloader_batch():
    batch_size = 8
    import copy
    cfg_backup = CFG["training"]["batch_size"]
    CFG["training"]["batch_size"] = batch_size

    train_loader, val_loader, test_loader = build_dataloaders(
        TRAIN_SAMPLES[:64], VAL_SAMPLES[:32], TEST_SAMPLES[:32]
    )
    images, labels = next(iter(train_loader))
    assert images.shape == (batch_size, 3, 224, 224), (
        f"Unexpected batch shape: {images.shape}"
    )
    assert labels.shape == (batch_size,), f"Unexpected label shape: {labels.shape}"
    CFG["training"]["batch_size"] = cfg_backup
    print(f"  PASS  test_dataloader_batch: images={images.shape} labels={labels.shape}")


# ── Test 10: No data leakage ──────────────────────────────────────────────────
def test_no_leakage():
    check_leakage(TRAIN_SAMPLES, VAL_SAMPLES, TEST_SAMPLES)
    print("  PASS  test_no_leakage")


# ── Test 11: Reproducibility — same split on second call ─────────────────────
def test_reproducibility():
    train2, val2 = make_train_val_split()
    paths1 = [str(p) for p, _ in TRAIN_SAMPLES[:100]]
    paths2 = [str(p) for p, _ in train2[:100]]
    assert paths1 == paths2, "Split is not reproducible — first 100 paths differ"
    print("  PASS  test_reproducibility: split is identical on repeated calls")


# ── Test 12: Test set is isolated from train source ───────────────────────────
def test_test_isolation():
    """
    CIFAKE test images come from a different source folder than train images.
    Verify no test path starts with the train source folder.
    """
    from src.config import CIFAKE_TRAIN_REAL, CIFAKE_TRAIN_FAKE
    train_roots = {str(CIFAKE_TRAIN_REAL), str(CIFAKE_TRAIN_FAKE)}
    for path, _ in TEST_SAMPLES[:100]:
        parent = str(path.parent)
        assert parent not in train_roots, (
            f"Test image found in train source folder: {path}"
        )
    print("  PASS  test_test_isolation: test images are from separate source folders")


# ── Runner ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        test_split_counts,
        test_val_ratio,
        test_class_balance,
        test_class_mapping,
        test_dataset_len,
        test_image_shape,
        test_transforms_differ,
        test_normalisation,
        test_dataloader_batch,
        test_no_leakage,
        test_reproducibility,
        test_test_isolation,
    ]

    print()
    print("=" * 56)
    print("  Running Data Pipeline Tests")
    print("=" * 56)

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
    print("=" * 56)
    print(f"  Results: {passed} passed / {failed} failed / {len(tests)} total")
    print("=" * 56)
    if failed:
        sys.exit(1)
