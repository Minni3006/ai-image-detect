"""
batch_processor.py
High-throughput batch screening and audit processor for multiple images.

Enables automated screening of folders, archives, or multi-file uploads:
  - Validates and normalises each image
  - Runs batch or sequential inference through the loaded ResNet-18 detector
  - Aggregates forensic summary statistics (% AI, average confidence, high-risk flags)
  - Exports standardized CSV and JSON audit summaries
"""

import io
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
from PIL import Image

from src.inference import InvalidImageError, LoadedModel, check_image_bytes, predict


def process_batch(
    detector: LoadedModel,
    items: List[Tuple[str, bytes]],
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Process a list of (filename, file_bytes) pairs through the detector.

    Args:
        detector: LoadedModel instance
        items: List of (filename, image_bytes)
        progress_callback: Optional callback(current_index, total_items, current_filename)

    Returns:
        dict with:
          - 'records': list of detailed prediction dicts
          - 'summary': aggregated metrics (counts, percentages, throughput)
          - 'df': pandas DataFrame of results
    """
    total = len(items)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, (name, raw_bytes) in enumerate(items, 1):
        if progress_callback:
            progress_callback(idx, total, name)

        entry: Dict[str, Any] = {
            "index": idx,
            "filename": name,
            "status": "success",
            "error": None,
            "prediction": None,
            "confidence": 0.0,
            "prob_real": 0.0,
            "prob_ai_generated": 0.0,
            "high_risk": False,
            "low_confidence": False,
            "inference_time_ms": 0.0,
        }

        try:
            chk = check_image_bytes(raw_bytes, name)
            t_inf0 = time.perf_counter()
            pred = predict(detector, chk.image)
            inf_ms = (time.perf_counter() - t_inf0) * 1000

            prob_ai = pred["prob_ai_generated"]
            conf = pred["confidence"]
            pred_class = pred["predicted_class"]

            entry.update({
                "prediction": pred_class,
                "confidence": conf,
                "prob_real": pred["prob_real"],
                "prob_ai_generated": prob_ai,
                "high_risk": prob_ai >= 0.85,
                "low_confidence": conf < 0.60,
                "inference_time_ms": round(inf_ms, 2),
                "resolution": f"{chk.width}x{chk.height}",
                "file_size_kb": round(chk.file_size_kb, 1),
            })
        except (InvalidImageError, Exception) as exc:
            entry.update({
                "status": "error",
                "error": str(exc),
                "prediction": "ERROR",
            })

        records.append(entry)

    total_time = max(0.001, time.perf_counter() - t0)
    valid_records = [r for r in records if r["status"] == "success"]

    count_real = sum(1 for r in valid_records if r["prediction"] == "REAL")
    count_ai = sum(1 for r in valid_records if r["prediction"] == "AI-GENERATED")
    count_errors = total - len(valid_records)
    count_high_risk = sum(1 for r in valid_records if r["high_risk"])
    count_low_conf = sum(1 for r in valid_records if r["low_confidence"])

    avg_conf = (
        float(sum(r["confidence"] for r in valid_records) / len(valid_records))
        if valid_records else 0.0
    )

    summary = {
        "total_processed": total,
        "successful": len(valid_records),
        "failed": count_errors,
        "count_real": count_real,
        "count_ai": count_ai,
        "percent_ai": (count_ai / len(valid_records) * 100) if valid_records else 0.0,
        "count_high_risk": count_high_risk,
        "count_low_confidence": count_low_conf,
        "avg_confidence": avg_conf,
        "total_time_seconds": round(total_time, 2),
        "throughput_fps": round(total / total_time, 2),
    }

    df = pd.DataFrame(records)

    return {
        "records": records,
        "summary": summary,
        "df": df,
    }


def batch_to_csv_bytes(records: List[Dict[str, Any]]) -> bytes:
    """Format batch records as downloadable CSV bytes."""
    df = pd.DataFrame(records)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
