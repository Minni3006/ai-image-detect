"""
validate_dataset.py
Inspects the CIFAKE dataset at the given root path.
READ-ONLY — does not modify, move, rename or delete any source files.
Saves a validation report to results/metrics/dataset_validation_report.json
"""

import json
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.config import CIFAKE_ROOT, METRICS_PATH

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_ROOT = CIFAKE_ROOT
REPORT_PATH  = METRICS_PATH.parent / "dataset_validation_report.json"

SPLITS = {
    "train/REAL": DATASET_ROOT / "train" / "REAL",
    "train/FAKE": DATASET_ROOT / "train" / "FAKE",
    "test/REAL":  DATASET_ROOT / "test"  / "REAL",
    "test/FAKE":  DATASET_ROOT / "test"  / "FAKE",
}

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}

# ── Helpers ───────────────────────────────────────────────────────────────────
def validate_folder(folder: Path):
    counts      = defaultdict(int)
    corrupted   = []
    unsupported = []
    filenames   = []

    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        if ext not in SUPPORTED:
            unsupported.append(f.name)
            continue
        counts[ext] += 1
        filenames.append(f.name)
        try:
            with Image.open(f) as img:
                img.verify()          # detects truncated / corrupt headers
        except (UnidentifiedImageError, Exception):
            corrupted.append(f.name)

    return dict(counts), corrupted, unsupported, filenames


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("CIFAKE Dataset Validation")
    print("=" * 60)
    print(f"Dataset root : {DATASET_ROOT}")
    print()

    report = {"dataset_root": str(DATASET_ROOT), "splits": {}}
    all_filenames = defaultdict(list)
    grand_total   = 0
    total_corrupt = 0

    for split_name, folder in SPLITS.items():
        print(f"Checking  {split_name} ...", end=" ", flush=True)

        if not folder.exists():
            print("MISSING")
            report["splits"][split_name] = {"error": "folder not found"}
            continue

        counts, corrupted, unsupported, filenames = validate_folder(folder)

        total_files = sum(counts.values())
        grand_total  += total_files
        total_corrupt += len(corrupted)

        # track filenames per class for duplicate detection
        class_label = split_name.split("/")[1]   # REAL or FAKE
        all_filenames[class_label].extend(filenames)

        report["splits"][split_name] = {
            "folder_exists":    True,
            "total_images":     total_files,
            "format_counts":    counts,
            "corrupted_count":  len(corrupted),
            "corrupted_files":  corrupted[:10],   # show first 10 only
            "unsupported_count": len(unsupported),
            "unsupported_files": unsupported[:10],
        }

        status = "OK" if not corrupted else f"WARNING — {len(corrupted)} corrupted"
        print(f"{total_files:>6} images  [{status}]")
        if corrupted:
            for cf in corrupted[:5]:
                print(f"           CORRUPT: {cf}")

    # ── Duplicate filename check (within same class across splits) ────────────
    print()
    print("Checking for duplicate filenames across train/test within each class ...")
    duplicate_warnings = {}
    for class_label, fnames in all_filenames.items():
        seen = set()
        dups = []
        for fn in fnames:
            if fn in seen:
                dups.append(fn)
            seen.add(fn)
        if dups:
            duplicate_warnings[class_label] = dups[:20]
            print(f"  WARNING — {len(dups)} duplicate filenames in class {class_label}")
        else:
            print(f"  {class_label}: no duplicate filenames detected")

    # ── Summary ───────────────────────────────────────────────────────────────
    train_real = report["splits"].get("train/REAL", {}).get("total_images", 0)
    train_fake = report["splits"].get("train/FAKE", {}).get("total_images", 0)
    test_real  = report["splits"].get("test/REAL",  {}).get("total_images", 0)
    test_fake  = report["splits"].get("test/FAKE",  {}).get("total_images", 0)

    train_total = train_real + train_fake
    test_total  = test_real  + test_fake

    real_ratio = train_real / train_total * 100 if train_total else 0
    fake_ratio = train_fake / train_total * 100 if train_total else 0

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  train/REAL          : {train_real:>7,}")
    print(f"  train/FAKE          : {train_fake:>7,}")
    print(f"  train total         : {train_total:>7,}  (REAL {real_ratio:.1f}% / FAKE {fake_ratio:.1f}%)")
    print(f"  test/REAL           : {test_real:>7,}")
    print(f"  test/FAKE           : {test_fake:>7,}")
    print(f"  test total          : {test_total:>7,}")
    print(f"  GRAND TOTAL         : {grand_total:>7,}")
    print(f"  Corrupted images    : {total_corrupt:>7,}")
    print(f"  Duplicate filenames : {sum(len(v) for v in duplicate_warnings.values()):>7,}")
    print("=" * 60)

    if total_corrupt == 0:
        print("  No corrupted images found.")
    else:
        print(f"  WARNING: {total_corrupt} corrupted images detected.")

    if not duplicate_warnings:
        print("  No duplicate filename issues detected.")

    # ── Class balance check ───────────────────────────────────────────────────
    if train_real == train_fake:
        print("  Class balance: PERFECTLY BALANCED (50/50)")
    else:
        ratio = max(train_real, train_fake) / min(train_real, train_fake)
        print(f"  Class balance: imbalance ratio {ratio:.2f}x")

    # ── Save report ───────────────────────────────────────────────────────────
    report["summary"] = {
        "train_real":           train_real,
        "train_fake":           train_fake,
        "train_total":          train_total,
        "test_real":            test_real,
        "test_fake":            test_fake,
        "test_total":           test_total,
        "grand_total":          grand_total,
        "total_corrupted":      total_corrupt,
        "duplicate_warnings":   duplicate_warnings,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print()
    print(f"  Validation report saved to:")
    print(f"  {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
