"""
evaluate.py
Final test-set evaluation for the AI-Generated Image Detector.

Loads the saved best checkpoint and evaluates on the completely untouched
CIFAKE test set (10,000 REAL + 10,000 AI-GENERATED = 20,000 images).

This script:
- Does NOT retrain the model.
- Does NOT use validation images.
- Does NOT modify the dataset.
- Runs entirely under torch.no_grad().
- Saves all metrics and figures to results/.

All reported numbers come from actual execution on the test set.
Nothing is fabricated or estimated.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CFG, DEVICE, SEED,
    BEST_MODEL_PATH, FIGURES_DIR,
    CLASS_NAMES,
)
from src.data_loader import CIFAKEDataset, get_eval_transform
from src.model import create_model
from src.preprocessing import get_test_samples


# ─────────────────────────────────────────────────────────────────────────────
# LOAD CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

def load_checkpoint(model: torch.nn.Module, path: Path) -> dict:
    """Load model weights from checkpoint. Returns checkpoint metadata."""
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Run src/train.py first to generate the checkpoint."
        )
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"  Checkpoint loaded    : {path}")
    print(f"  Saved at epoch       : {ckpt.get('epoch', 'unknown')}")
    print(f"  Val accuracy (saved) : {ckpt.get('val_accuracy', 0)*100:.2f}%")
    print(f"  Val F1 (saved)       : {ckpt.get('val_f1', 0):.4f}")
    return ckpt


# ─────────────────────────────────────────────────────────────────────────────
# RUN INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model: torch.nn.Module, loader: DataLoader):
    """
    Run full inference on the test loader.
    Returns (all_labels, all_preds, all_probs_class1).
    all_probs_class1 contains the softmax probability for class 1 (AI-GENERATED),
    used for ROC-AUC calculation.
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)          # convert logits → probabilities
            preds  = probs.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs[:, 1].cpu().tolist())   # P(AI-GENERATED)

    return all_labels, all_preds, all_probs


# ─────────────────────────────────────────────────────────────────────────────
# SAVE FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def save_confusion_matrix(labels, preds, save_path: Path) -> None:
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    tick_marks = [0, 1]
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=13)

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix     : {save_path}")


def save_roc_curve(labels, probs, roc_auc: float, save_path: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2,
            label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, linestyle="--",
            label="Random classifier")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Test Set (AI-GENERATED class)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ROC curve            : {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate() -> None:
    start_time = time.time()

    print("\n" + "=" * 60)
    print("  Final Test Evaluation")
    print("=" * 60)
    print(f"  Device               : {DEVICE}")
    print(f"  Checkpoint           : {BEST_MODEL_PATH}")
    print(f"  Seed                 : {SEED}")

    # ── Load model and checkpoint ─────────────────────────────────────────────
    model = create_model()
    ckpt  = load_checkpoint(model, BEST_MODEL_PATH)

    # ── Build test DataLoader ─────────────────────────────────────────────────
    print("\n  Loading test set ...")
    test_samples = get_test_samples()
    real_count   = sum(1 for _, l in test_samples if l == 0)
    fake_count   = sum(1 for _, l in test_samples if l == 1)
    print(f"  Test REAL            : {real_count:,}")
    print(f"  Test AI-GENERATED    : {fake_count:,}")
    print(f"  Test total           : {len(test_samples):,}")

    test_ds = CIFAKEDataset(test_samples, get_eval_transform())
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=CFG["training"]["batch_size"],
        shuffle=False,
        num_workers=CFG["data"]["num_workers"],
        pin_memory=True,
    )

    # ── Run inference ─────────────────────────────────────────────────────────
    print("\n  Running inference on test set ...")
    all_labels, all_preds, all_probs = run_inference(model, test_loader)

    eval_time = time.time() - start_time

    # ── Calculate metrics ─────────────────────────────────────────────────────
    accuracy  = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall    = recall_score(all_labels, all_preds, zero_division=0)
    f1        = f1_score(all_labels, all_preds, zero_division=0)
    roc_auc   = roc_auc_score(all_labels, all_probs)

    # Per-class metrics
    prec_per_class = precision_score(
        all_labels, all_preds, average=None, zero_division=0
    )
    rec_per_class  = recall_score(
        all_labels, all_preds, average=None, zero_division=0
    )
    f1_per_class   = f1_score(
        all_labels, all_preds, average=None, zero_division=0
    )

    # Confusion matrix values
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    # Full classification report
    clf_report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES,
        digits=4,
    )

    # ── Print results ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TEST SET RESULTS  (20,000 images — never seen during training)")
    print("=" * 60)
    print(f"  Accuracy             : {accuracy*100:.2f}%")
    print(f"  Precision            : {precision:.4f}")
    print(f"  Recall               : {recall:.4f}")
    print(f"  F1-score             : {f1:.4f}")
    print(f"  ROC-AUC              : {roc_auc:.4f}")
    print()
    print(f"  Confusion Matrix:")
    print(f"    True Negatives  (TN) : {tn:,}   (REAL predicted as REAL)")
    print(f"    False Positives (FP) : {fp:,}   (REAL predicted as AI-GEN)")
    print(f"    False Negatives (FN) : {fn:,}   (AI-GEN predicted as REAL)")
    print(f"    True Positives  (TP) : {tp:,}   (AI-GEN predicted as AI-GEN)")
    print()
    print(f"  Per-class metrics:")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"    {cls:<16}  Precision={prec_per_class[i]:.4f}  "
              f"Recall={rec_per_class[i]:.4f}  F1={f1_per_class[i]:.4f}")
    print()
    print("  Classification Report:")
    print()
    for line in clf_report.splitlines():
        print(f"    {line}")
    print()
    print(f"  Evaluation duration  : {eval_time:.1f}s")
    print(f"  Device               : {DEVICE}")
    print("=" * 60)
    print()
    print("  NOTE: These are TEST metrics on the held-out CIFAKE test set.")
    print("  The model was NOT retrained or modified during this evaluation.")
    print()

    # ── Save figures ──────────────────────────────────────────────────────────
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(
        all_labels, all_preds,
        FIGURES_DIR / "confusion_matrix.png"
    )
    save_roc_curve(
        all_labels, all_probs, roc_auc,
        FIGURES_DIR / "roc_curve.png"
    )

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    test_metrics = {
        "note": "All metrics computed on the held-out CIFAKE test set (20,000 images).",
        "checkpoint_epoch":   ckpt.get("epoch"),
        "checkpoint_val_f1":  ckpt.get("val_f1"),
        "test_accuracy":      round(accuracy,  6),
        "test_precision":     round(precision, 6),
        "test_recall":        round(recall,    6),
        "test_f1":            round(f1,        6),
        "test_roc_auc":       round(roc_auc,   6),
        "confusion_matrix": {
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
        },
        "per_class": {
            CLASS_NAMES[0]: {
                "precision": round(float(prec_per_class[0]), 6),
                "recall":    round(float(rec_per_class[0]),  6),
                "f1":        round(float(f1_per_class[0]),   6),
            },
            CLASS_NAMES[1]: {
                "precision": round(float(prec_per_class[1]), 6),
                "recall":    round(float(rec_per_class[1]),  6),
                "f1":        round(float(f1_per_class[1]),   6),
            },
        },
        "evaluation_duration_s": round(eval_time, 2),
        "device": str(DEVICE),
        "seed":   SEED,
    }

    metrics_path = metrics_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"  Metrics JSON         : {metrics_path}")

    # ── Save classification report text ───────────────────────────────────────
    report_path = metrics_dir / "test_classification_report.txt"
    with open(report_path, "w") as f:
        f.write("Final Test Evaluation — AI-Generated Image Detector\n")
        f.write("=" * 60 + "\n")
        f.write(f"Checkpoint epoch : {ckpt.get('epoch')}\n")
        f.write(f"Val F1 (saved)   : {ckpt.get('val_f1'):.4f}\n")
        f.write(f"Test set size    : {len(test_samples):,} images\n")
        f.write(f"Device           : {DEVICE}\n")
        f.write(f"Seed             : {SEED}\n")
        f.write("=" * 60 + "\n\n")
        f.write(clf_report)
        f.write(f"\nROC-AUC : {roc_auc:.4f}\n")
        f.write(f"\nConfusion Matrix:\n")
        f.write(f"  TN={tn}  FP={fp}\n")
        f.write(f"  FN={fn}  TP={tp}\n")
    print(f"  Classification report: {report_path}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    evaluate()
