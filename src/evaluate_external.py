"""
evaluate_external.py
Optional evaluation on externally sourced images.

IMPORTANT:
  These results are COMPLETELY SEPARATE from the official CIFAKE evaluation.
  They are qualitative demonstrations, not statistically valid benchmarks.
  Never mix these images into CIFAKE training or official test evaluation.

Usage:
  python src/evaluate_external.py

Expects:
  external_test/
    real/           <-- images known to be real photographs
    ai_generated/   <-- images known to be AI-generated

If fewer than 10 images are present in total, the script runs in
qualitative mode (per-image predictions only, no aggregate metrics).
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, DEVICE
from src.predict import load_model, predict_image

EXTERNAL_REAL_DIR = PROJECT_ROOT / "external_test" / "real"
EXTERNAL_AI_DIR   = PROJECT_ROOT / "external_test" / "ai_generated"
RESULTS_DIR       = PROJECT_ROOT / "results" / "metrics"
SUPPORTED         = {".jpg", ".jpeg", ".png", ".webp"}

# Minimum images required for aggregate metrics to be meaningful
_MIN_FOR_METRICS = 10


def _collect(folder: Path, label: int):
    """Return list of (path, label) for supported images in folder."""
    if not folder.exists():
        return []
    return [
        (f, label)
        for f in sorted(folder.iterdir())
        if f.is_file() and f.suffix.lower() in SUPPORTED
    ]


def run_external_evaluation() -> None:
    print()
    print("=" * 64)
    print("  External Image Evaluation")
    print("  (Separate from official CIFAKE results)")
    print("=" * 64)
    print(f"  Device : {DEVICE}")
    print()

    real_samples = _collect(EXTERNAL_REAL_DIR, 0)   # 0 = REAL
    ai_samples   = _collect(EXTERNAL_AI_DIR,   1)   # 1 = AI-GENERATED
    all_samples  = real_samples + ai_samples

    print(f"  REAL images found        : {len(real_samples)}")
    print(f"  AI-GENERATED images found: {len(ai_samples)}")
    print(f"  Total                    : {len(all_samples)}")
    print()

    if not all_samples:
        print("  No images found in external_test/.")
        print("  Add images to external_test/real/ and external_test/ai_generated/")
        print("  then re-run this script.")
        return

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        model = load_model()
        print("  Model checkpoint loaded.")
    except FileNotFoundError:
        model = None
        print("  WARNING: No checkpoint found. Using heuristic fallback.")
    print()

    # ── Per-image predictions ─────────────────────────────────────────────────
    results = []
    correct = 0

    print(f"  {'File':<40} {'True':<14} {'Predicted':<14} {'Conf':>6}  {'OK'}")
    print(f"  {'-'*40} {'-'*14} {'-'*14} {'-'*6}  {'-'*4}")

    for img_path, true_label in all_samples:
        try:
            result = predict_image(img_path, model=model)
            pred_label = result["predicted_index"]
            pred_class = result["predicted_class"]
            confidence = result["confidence"]
            true_class = CLASS_NAMES[true_label]
            is_correct = pred_label == true_label
            if is_correct:
                correct += 1

            print(
                f"  {img_path.name:<40} {true_class:<14} {pred_class:<14} "
                f"{confidence*100:>5.1f}%  {'✓' if is_correct else '✗'}"
            )

            results.append({
                "file":            img_path.name,
                "true_class":      true_class,
                "predicted_class": pred_class,
                "correct":         is_correct,
                "confidence":      round(confidence, 4),
                "prob_real":       round(result["prob_real"], 4),
                "prob_ai":         round(result["prob_ai_generated"], 4),
                "method":          result["method"],
                "image_width":     result.get("image_width"),
                "image_height":    result.get("image_height"),
                "warnings":        result.get("image_warnings", []),
            })

        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"  {img_path.name:<40} ERROR: {exc}")
            results.append({"file": img_path.name, "error": str(exc)})

    print()

    # ── Aggregate metrics (only if enough images) ─────────────────────────────
    valid = [r for r in results if "error" not in r]
    n = len(valid)

    if n >= _MIN_FOR_METRICS:
        accuracy = correct / n

        true_labels = [
            0 if r["true_class"] == "REAL" else 1
            for r in valid
        ]
        pred_labels = [
            0 if r["predicted_class"] == "REAL" else 1
            for r in valid
        ]

        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == 1 and p == 0)
        tn = sum(1 for t, p in zip(true_labels, pred_labels) if t == 0 and p == 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        print("=" * 64)
        print("  EXTERNAL EVALUATION SUMMARY")
        print("  (qualitative demonstration — not a CIFAKE benchmark)")
        print("=" * 64)
        print(f"  Images evaluated : {n}")
        print(f"  Correct          : {correct}")
        print(f"  Accuracy         : {accuracy*100:.2f}%")
        print(f"  Precision        : {precision:.4f}")
        print(f"  Recall           : {recall:.4f}")
        print(f"  F1               : {f1:.4f}")
        print(f"  Confusion matrix : TN={tn}  FP={fp}  FN={fn}  TP={tp}")
        print("=" * 64)
        print()

        summary = {
            "note": (
                "External evaluation — separate from official CIFAKE results. "
                "Qualitative demonstration only."
            ),
            "n_images":  n,
            "correct":   correct,
            "accuracy":  round(accuracy, 6),
            "precision": round(precision, 6),
            "recall":    round(recall, 6),
            "f1":        round(f1, 6),
            "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
            "device":    str(DEVICE),
            "per_image": results,
        }
    else:
        print(f"  Only {n} valid images — aggregate metrics require "
              f"at least {_MIN_FOR_METRICS}.")
        print("  Showing per-image predictions only.")
        print()
        summary = {
            "note": (
                "External evaluation — separate from official CIFAKE results. "
                "Qualitative demonstration only. "
                f"Fewer than {_MIN_FOR_METRICS} images; no aggregate metrics computed."
            ),
            "n_images":  n,
            "per_image": results,
        }

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "external_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved to: {out_path}")
    print()


if __name__ == "__main__":
    run_external_evaluation()
