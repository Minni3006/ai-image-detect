"""
train.py
Complete training pipeline for the AI-Generated Image Detector.

Execution order:
  1. Resource check  — report device and GPU memory
  2. Data loading    — build train/val splits and DataLoaders
  3. Smoke test      — 3-batch forward/backward pass to catch errors early
  4. Full training   — epoch loop with validation, checkpointing, early stopping
  5. Save artefacts  — training_history.csv, loss/accuracy/f1 curves

All metrics are computed from actual execution.
Nothing is fabricated or estimated.
The test set is never touched here.
"""

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on Windows
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CFG, DEVICE, SEED,
    BEST_MODEL_PATH, FINAL_MODEL_PATH,
    FIGURES_DIR, HISTORY_PATH, MODELS_DIR,
)
from src.data_loader import build_dataloaders
from src.model import create_model, print_model_summary, unfreeze_backbone
from src.preprocessing import (
    check_leakage, get_test_samples,
    make_train_val_split, print_split_statistics,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. RESOURCE CHECK
# ─────────────────────────────────────────────────────────────────────────────

def resource_check() -> None:
    print("\n" + "=" * 56)
    print("  Resource Check")
    print("=" * 56)
    print(f"  Device        : {DEVICE}")
    if DEVICE.type == "cuda":
        idx = DEVICE.index if DEVICE.index is not None else 0
        name = torch.cuda.get_device_name(idx)
        total_mem = torch.cuda.get_device_properties(idx).total_memory / 1024**3
        free_mem  = (torch.cuda.get_device_properties(idx).total_memory
                     - torch.cuda.memory_allocated(idx)) / 1024**3
        print(f"  GPU           : {name}")
        print(f"  Total VRAM    : {total_mem:.2f} GB")
        print(f"  Free VRAM     : {free_mem:.2f} GB")
    else:
        print("  GPU           : Not available — training on CPU")
    print("=" * 56 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 2. METRICS HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _run_epoch_train(model, loader, criterion, optimizer):
    """One training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


def _run_epoch_val(model, loader, criterion):
    """One validation epoch. Returns (avg_loss, accuracy, precision, recall, f1)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits = model(images)
            loss   = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss  = total_loss / total
    accuracy  = correct / total
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall    = recall_score(all_labels, all_preds, zero_division=0)
    f1        = f1_score(all_labels, all_preds, zero_division=0)
    return avg_loss, accuracy, precision, recall, f1


# ─────────────────────────────────────────────────────────────────────────────
# 3. SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────

def smoke_test(model, loader, criterion, optimizer) -> None:
    print("  Running smoke test (3 batches) ...")
    model.train()
    for batch_idx, (images, labels) in enumerate(loader):
        if batch_idx >= 3:
            break
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)

        assert torch.isfinite(loss), f"Smoke test: loss is {loss.item()} at batch {batch_idx}"
        assert torch.isfinite(logits).all(), "Smoke test: logits contain NaN/Inf"

        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), \
                    f"Smoke test: NaN/Inf gradient in {name}"

        optimizer.step()
        print(f"    Batch {batch_idx+1}: loss={loss.item():.4f}  "
              f"logits_range=[{logits.min().item():.3f}, {logits.max().item():.3f}]")

    print("  Smoke test PASSED.\n")


# ─────────────────────────────────────────────────────────────────────────────
# 4. SAVE ARTEFACTS
# ─────────────────────────────────────────────────────────────────────────────

def _save_checkpoint(model, optimizer, epoch, metrics, path, cfg_snapshot):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":            epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss":         metrics["val_loss"],
        "val_accuracy":     metrics["val_accuracy"],
        "val_precision":    metrics["val_precision"],
        "val_recall":       metrics["val_recall"],
        "val_f1":           metrics["val_f1"],
        "config":           cfg_snapshot,
        "seed":             SEED,
    }, path)


def _save_history_csv(history, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def _save_curves(history):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    plt.plot(epochs, [h["val_loss"]   for h in history], label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIGURES_DIR / "loss_curve.png", dpi=150)
    plt.close()

    # Accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_accuracy"] for h in history], label="Train Accuracy")
    plt.plot(epochs, [h["val_accuracy"]   for h in history], label="Val Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIGURES_DIR / "accuracy_curve.png", dpi=150)
    plt.close()

    # F1 curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["val_f1"] for h in history], label="Val F1", color="green")
    plt.xlabel("Epoch"); plt.ylabel("F1 Score")
    plt.title("Validation F1 Score")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIGURES_DIR / "f1_curve.png", dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train() -> None:
    start_time = time.time()

    # ── Resource check ────────────────────────────────────────────────────────
    resource_check()

    # ── Build data splits ─────────────────────────────────────────────────────
    print("Building train/val split ...")
    train_samples, val_samples = make_train_val_split()
    test_samples               = get_test_samples()
    check_leakage(train_samples, val_samples, test_samples)
    print_split_statistics(train_samples, val_samples, test_samples)

    train_loader, val_loader, _ = build_dataloaders(
        train_samples, val_samples, test_samples
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = create_model()
    print_model_summary(model)

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    lr        = CFG["training"]["learning_rate"]
    wd        = CFG["training"]["weight_decay"]

    # Only pass trainable parameters to the optimiser
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=wd
    )

    sched_name = CFG["training"]["scheduler"]
    if sched_name == "step":
        scheduler = StepLR(
            optimizer,
            step_size=CFG["training"]["scheduler_step_size"],
            gamma=CFG["training"]["scheduler_gamma"],
        )
    elif sched_name == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=CFG["training"]["epochs"]
        )
    else:
        scheduler = None

    # ── Smoke test ────────────────────────────────────────────────────────────
    smoke_test(model, train_loader, criterion, optimizer)

    # ── Training config snapshot ──────────────────────────────────────────────
    cfg_snapshot = {
        "model":    CFG["model"],
        "training": CFG["training"],
        "seed":     SEED,
    }

    # ── Training loop ─────────────────────────────────────────────────────────
    epochs          = CFG["training"]["epochs"]
    patience        = CFG["training"]["early_stopping_patience"]
    unfreeze_epoch  = CFG["model"]["unfreeze_after_epoch"]   # int or None

    best_val_f1     = -1.0
    best_epoch      = 0
    best_metrics    = {}
    no_improve      = 0
    history         = []

    print("=" * 56)
    print("  Starting Training")
    print(f"  Epochs          : {epochs}")
    print(f"  Batch size      : {CFG['training']['batch_size']}")
    print(f"  Learning rate   : {lr}")
    print(f"  Optimizer       : AdamW")
    print(f"  Scheduler       : {sched_name}")
    print(f"  Early stopping  : patience={patience}")
    print(f"  Unfreeze epoch  : {unfreeze_epoch}")
    print("=" * 56 + "\n")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # Unfreeze backbone at configured epoch
        if unfreeze_epoch and epoch == unfreeze_epoch:
            unfreeze_backbone(model)
            # Re-create optimiser to include newly unfrozen parameters
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr * 0.1, weight_decay=wd
            )
            print(f"  [Epoch {epoch}] Backbone unfrozen — fine-tuning all layers "
                  f"with lr={lr*0.1:.6f}\n")

        # Train
        train_loss, train_acc = _run_epoch_train(
            model, train_loader, criterion, optimizer
        )

        # Validate
        val_loss, val_acc, val_prec, val_rec, val_f1 = _run_epoch_val(
            model, val_loader, criterion
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler:
            scheduler.step()

        epoch_time = time.time() - epoch_start

        # Print epoch summary
        print(f"Epoch {epoch}/{epochs}  [{epoch_time:.1f}s]  lr={current_lr:.6f}")
        print(f"  [TRAIN]  Loss: {train_loss:.4f}  Accuracy: {train_acc*100:.2f}%")
        print(f"  [VAL]    Loss: {val_loss:.4f}  Accuracy: {val_acc*100:.2f}%  "
              f"Precision: {val_prec:.4f}  Recall: {val_rec:.4f}  F1: {val_f1:.4f}")

        # Record history
        row = {
            "epoch":          epoch,
            "train_loss":     round(train_loss, 6),
            "train_accuracy": round(train_acc,  6),
            "val_loss":       round(val_loss,   6),
            "val_accuracy":   round(val_acc,    6),
            "val_precision":  round(val_prec,   6),
            "val_recall":     round(val_rec,    6),
            "val_f1":         round(val_f1,     6),
            "learning_rate":  current_lr,
            "epoch_time_s":   round(epoch_time, 2),
        }
        history.append(row)

        # Checkpoint if best F1
        metrics_dict = {
            "val_loss": val_loss, "val_accuracy": val_acc,
            "val_precision": val_prec, "val_recall": val_rec, "val_f1": val_f1,
        }
        if val_f1 > best_val_f1:
            best_val_f1  = val_f1
            best_epoch   = epoch
            best_metrics = metrics_dict.copy()
            _save_checkpoint(model, optimizer, epoch, metrics_dict,
                             BEST_MODEL_PATH, cfg_snapshot)
            print(f"  --> Best model saved (val_f1={val_f1:.4f})\n")
            no_improve = 0
        else:
            no_improve += 1
            print(f"  No improvement ({no_improve}/{patience})\n")
            if no_improve >= patience:
                print(f"  Early stopping triggered at epoch {epoch}.\n")
                break

    # Save final checkpoint
    _save_checkpoint(model, optimizer, epoch, metrics_dict,
                     FINAL_MODEL_PATH, cfg_snapshot)

    # Save history CSV
    history_csv = PROJECT_ROOT / "results" / "metrics" / "training_history.csv"
    _save_history_csv(history, history_csv)

    # Save curves
    _save_curves(history)

    total_time = time.time() - start_time

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 56)
    print("  Training Complete")
    print("=" * 56)
    print(f"  Epochs completed      : {epoch}")
    print(f"  Best epoch            : {best_epoch}")
    print(f"  [VAL] Best Accuracy   : {best_metrics.get('val_accuracy',0)*100:.2f}%")
    print(f"  [VAL] Best Precision  : {best_metrics.get('val_precision',0):.4f}")
    print(f"  [VAL] Best Recall     : {best_metrics.get('val_recall',0):.4f}")
    print(f"  [VAL] Best F1         : {best_metrics.get('val_f1',0):.4f}")
    print(f"  Final train loss      : {history[-1]['train_loss']:.4f}")
    print(f"  Final val loss        : {history[-1]['val_loss']:.4f}")
    print(f"  Training duration     : {total_time/60:.1f} min")
    print(f"  Device                : {DEVICE}")
    print(f"  Best model saved to   : {BEST_MODEL_PATH}")
    print(f"  Final model saved to  : {FINAL_MODEL_PATH}")
    print(f"  Training CSV          : {history_csv}")
    print(f"  Figures               : {FIGURES_DIR}")
    print("=" * 56)
    print("\n  NOTE: These are VALIDATION metrics.")
    print("  The test set has NOT been evaluated.")
    print("  Run src/evaluate.py for final test evaluation.\n")

    # Save summary JSON
    summary = {
        "epochs_completed":  epoch,
        "best_epoch":        best_epoch,
        "val_best_accuracy": best_metrics.get("val_accuracy"),
        "val_best_precision":best_metrics.get("val_precision"),
        "val_best_recall":   best_metrics.get("val_recall"),
        "val_best_f1":       best_metrics.get("val_f1"),
        "final_train_loss":  history[-1]["train_loss"],
        "final_val_loss":    history[-1]["val_loss"],
        "training_duration_min": round(total_time / 60, 2),
        "device":            str(DEVICE),
        "seed":              SEED,
        "note":              "All metrics are VALIDATION metrics. Test set not evaluated here.",
    }
    summary_path = PROJECT_ROOT / "results" / "metrics" / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Training summary JSON : {summary_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
