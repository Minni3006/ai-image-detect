"""
utils.py
Shared utility helpers for the AI-Generated Image Detector.

Provides:
  - JSON / CSV metric saving
  - Consistent logging helpers
  - Safe directory creation
"""

import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to stdout with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# FILE I/O
# ─────────────────────────────────────────────────────────────────────────────

def save_json(data: Dict[str, Any], path: Path) -> None:
    """Save a dictionary as a formatted JSON file. Creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file and return as a dictionary."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows: List[Dict], path: Path) -> None:
    """Save a list of dicts as a CSV file. Creates parent dirs."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist. Returns path."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)
