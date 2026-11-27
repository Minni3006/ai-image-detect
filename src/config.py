"""
config.py — Loads config.yaml and provides project-wide settings.
All other modules import from here. No paths are hard-coded anywhere else.
"""

import os
import random
import tempfile
from pathlib import Path

# Ensure Matplotlib has a writable config directory
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ai_detector_mpl"))

import numpy as np
import torch
import yaml

# Project root is one level above this file (src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path = None) -> dict:
    """Load config.yaml from the project root."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Return CUDA if a GPU is actually visible, otherwise CPU.
    (is_available() alone can be True with zero devices, e.g. CUDA_VISIBLE_DEVICES="".)"""
    usable = torch.cuda.is_available() and torch.cuda.device_count() > 0
    return torch.device("cuda" if usable else "cpu")


def resolve_path(relative_path: str) -> Path:
    """Convert a path relative to the project root into an absolute Path."""
    return PROJECT_ROOT / relative_path


# ── Load once at import time ──────────────────────────────────────────────────
CFG = load_config()
set_seed(CFG["project"]["seed"])

# ── Convenience constants used across all modules ─────────────────────────────
DEVICE      = get_device()
SEED        = CFG["project"]["seed"]

# Classes — index 0 = REAL, index 1 = AI-GENERATED
CLASS_NAMES = CFG["data"]["class_names"]
NUM_CLASSES = CFG["model"]["num_classes"]

# Image settings
IMG_SIZE    = CFG["image"]["input_size"]
MEAN        = CFG["image"]["mean"]
STD         = CFG["image"]["std"]

# CIFAKE source paths (absolute — original dataset, never modified).
# The environment override keeps the checked-in config portable across machines.
CIFAKE_ROOT       = Path(os.environ.get("CIFAKE_ROOT", CFG["data"]["cifake_root"])).expanduser()
CIFAKE_TRAIN_REAL = CIFAKE_ROOT / "train" / CFG["data"]["cifake_real"]
CIFAKE_TRAIN_FAKE = CIFAKE_ROOT / "train" / CFG["data"]["cifake_fake"]
CIFAKE_TEST_REAL  = CIFAKE_ROOT / "test"  / CFG["data"]["cifake_real"]
CIFAKE_TEST_FAKE  = CIFAKE_ROOT / "test"  / CFG["data"]["cifake_fake"]

# Project output paths (all relative to PROJECT_ROOT)
TRAIN_DIR         = resolve_path(CFG["data"]["train_dir"])
VAL_DIR           = resolve_path(CFG["data"]["val_dir"])
TEST_DIR          = resolve_path(CFG["data"]["test_dir"])
RAW_DIR           = resolve_path(CFG["data"]["raw_dir"])

MODELS_DIR        = resolve_path(CFG["output"]["models_dir"])
BEST_MODEL_PATH   = resolve_path(CFG["output"]["best_model_path"])
FINAL_MODEL_PATH  = resolve_path(CFG["output"]["final_model_path"])
FIGURES_DIR       = resolve_path(CFG["output"]["figures_dir"])
METRICS_PATH      = resolve_path(CFG["output"]["metrics_path"])
HISTORY_PATH      = resolve_path(CFG["output"]["history_path"])
PREDICTIONS_DIR   = resolve_path(CFG["output"]["predictions_dir"])
