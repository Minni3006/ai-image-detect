"""
history.py
Local prediction history for the dashboard.

Only prediction metadata is stored (never the image itself), in a CSV file
under results/predictions/. Nothing leaves the local machine.
"""

import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from src.config import PREDICTIONS_DIR

HISTORY_PATH = PREDICTIONS_DIR / "prediction_history.csv"
FIELDS = ["timestamp", "image_name", "prediction", "real_probability",
          "ai_generated_probability", "device"]


def load_history(path: Path = HISTORY_PATH) -> List[Dict]:
    if not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return [row for row in csv.DictReader(f)]
    except (OSError, csv.Error):
        return []


def append_history(entry: Dict, path: Path = HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(entry)


def make_entry(image_name: str, result: Dict) -> Dict:
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_name": image_name,
        "prediction": result["predicted_class"],
        "real_probability": f"{result['prob_real']:.6f}",
        "ai_generated_probability": f"{result['prob_ai_generated']:.6f}",
        "device": result.get("device", ""),
    }


def clear_history(path: Path = HISTORY_PATH) -> None:
    if path.exists():
        path.unlink()


def history_csv_bytes(rows: List[Dict]) -> bytes:
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")
