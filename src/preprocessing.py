"""
preprocessing.py
Builds the stratified train/val split from the CIFAKE source dataset.

Design decisions:
- The original CIFAKE files are NEVER copied, moved, or modified.
- We build two lists of (path, label) tuples: one for train, one for val.
- The CIFAKE test set is loaded directly from its source folder.
- All splits are reproducible via the fixed seed in config.yaml.
- Stratification is enforced: REAL and FAKE are split proportionally.
"""

from pathlib import Path
from typing import List, Tuple

from sklearn.model_selection import train_test_split

from src.config import (
    CFG, SEED,
    CIFAKE_TRAIN_REAL, CIFAKE_TRAIN_FAKE,
    CIFAKE_TEST_REAL,  CIFAKE_TEST_FAKE,
    CLASS_NAMES,
)

# Label indices: REAL=0, AI-GENERATED=1
LABEL_REAL = 0
LABEL_FAKE = 1

SUPPORTED = set(CFG["data"]["supported_formats"])   # {".jpg", ".jpeg", ".png"}


# ── File collection ───────────────────────────────────────────────────────────

def _collect(folder: Path, label: int) -> List[Tuple[Path, int]]:
    """Return sorted list of (path, label) for all supported images in folder."""
    if not folder.exists():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    samples = [
        (f, label)
        for f in sorted(folder.iterdir())
        if f.is_file() and f.suffix.lower() in SUPPORTED
    ]
    if not samples:
        raise ValueError(f"No supported images found in: {folder}")
    return samples


# ── Stratified split ──────────────────────────────────────────────────────────

def make_train_val_split() -> Tuple[
    List[Tuple[Path, int]],
    List[Tuple[Path, int]],
]:
    """
    Split CIFAKE train (100,000 images) into train and val subsets.

    Strategy:
    - Collect all REAL and FAKE paths from CIFAKE train folders.
    - Apply stratified split so both classes are proportionally represented.
    - Use fixed seed for reproducibility.
    - Returns (train_samples, val_samples) — lists of (Path, int) tuples.
    - Original files are never touched.
    """
    val_ratio = CFG["data"]["val_ratio"]   # 0.15

    real_samples = _collect(CIFAKE_TRAIN_REAL, LABEL_REAL)
    fake_samples = _collect(CIFAKE_TRAIN_FAKE, LABEL_FAKE)

    all_paths  = [s[0] for s in real_samples + fake_samples]
    all_labels = [s[1] for s in real_samples + fake_samples]

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=val_ratio,
        stratify=all_labels,
        random_state=SEED,
        shuffle=True,
    )

    train_samples = list(zip(train_paths, train_labels))
    val_samples   = list(zip(val_paths,   val_labels))
    return train_samples, val_samples


def get_test_samples() -> List[Tuple[Path, int]]:
    """
    Return all CIFAKE test samples as (Path, label) tuples.
    These are never used during training or validation.
    """
    real = _collect(CIFAKE_TEST_REAL, LABEL_REAL)
    fake = _collect(CIFAKE_TEST_FAKE, LABEL_FAKE)
    return real + fake


# ── Statistics ────────────────────────────────────────────────────────────────

def print_split_statistics(
    train: List[Tuple[Path, int]],
    val:   List[Tuple[Path, int]],
    test:  List[Tuple[Path, int]],
) -> None:
    """Print a formatted table of sample counts per split and class."""

    def _counts(samples):
        real = sum(1 for _, l in samples if l == LABEL_REAL)
        fake = sum(1 for _, l in samples if l == LABEL_FAKE)
        return real, fake, len(samples)

    tr_real, tr_fake, tr_total = _counts(train)
    va_real, va_fake, va_total = _counts(val)
    te_real, te_fake, te_total = _counts(test)
    grand = tr_total + va_total + te_total

    print()
    print("=" * 56)
    print("  Dataset Statistics")
    print("=" * 56)
    print(f"  {'Split':<12} {'REAL':>8} {'AI-GEN':>8} {'Total':>8}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'Train':<12} {tr_real:>8,} {tr_fake:>8,} {tr_total:>8,}")
    print(f"  {'Val':<12} {va_real:>8,} {va_fake:>8,} {va_total:>8,}")
    print(f"  {'Test':<12} {te_real:>8,} {te_fake:>8,} {te_total:>8,}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'Grand Total':<12} {'':>8} {'':>8} {grand:>8,}")
    print("=" * 56)
    print(f"  Class mapping: 0 = {CLASS_NAMES[0]}   1 = {CLASS_NAMES[1]}")
    print(f"  Seed used for split: {SEED}")
    print("=" * 56)
    print()


# ── Leakage check ─────────────────────────────────────────────────────────────

def check_leakage(
    train: List[Tuple[Path, int]],
    val:   List[Tuple[Path, int]],
    test:  List[Tuple[Path, int]],
) -> None:
    """
    Verify no file path appears in more than one split.
    Raises AssertionError if leakage is detected.
    """
    train_paths = {str(p) for p, _ in train}
    val_paths   = {str(p) for p, _ in val}
    test_paths  = {str(p) for p, _ in test}

    tv = train_paths & val_paths
    tt = train_paths & test_paths
    vt = val_paths   & test_paths

    assert not tv, f"DATA LEAKAGE: {len(tv)} paths shared between train and val"
    assert not tt, f"DATA LEAKAGE: {len(tt)} paths shared between train and test"
    assert not vt, f"DATA LEAKAGE: {len(vt)} paths shared between val and test"
    print("  Leakage check: PASSED — no paths shared across splits.")
