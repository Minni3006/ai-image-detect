"""
samples.py
Sample image library for quick-testing and interactive demonstrations.

Provides pre-packaged or dynamically generated specimens so users can immediately
test and explore the application without needing to find and upload their own files.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw

from src.config import PROJECT_ROOT

SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"


def _create_default_samples() -> None:
    """Generate sample test specimens if they do not already exist on disk."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Authentic Nature / Landscape specimen (complex natural gradient and fine textures)
    p1 = SAMPLES_DIR / "sample_authentic_nature.jpg"
    if not p1.exists():
        w, h = 320, 320
        img = Image.new("RGB", (w, h))
        draw = ImageDraw.Draw(img)
        # Sky gradient
        for y in range(h // 2):
            r = int(70 + 60 * (y / (h / 2)))
            g = int(130 + 60 * (y / (h / 2)))
            b = int(210 + 40 * (y / (h / 2)))
            draw.line([(0, y), (w, y)], fill=(r, g, b))
        # Mountain / hills
        np.random.seed(42)
        curve = [int(180 + 35 * np.sin(x / 30.0) + 10 * np.cos(x / 10.0)) for x in range(w)]
        for x, y_top in enumerate(curve):
            draw.line([(x, y_top), (x, h)], fill=(45, 90, 50))
        # Add realistic sensor-like micro texture
        arr = np.asarray(img, dtype=np.int16)
        noise = np.random.normal(0, 5, arr.shape).astype(np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(p1, "JPEG", quality=92)

    # 2. Synthetic Render specimen (sharp mathematical geometric curves and smooth gradients)
    p2 = SAMPLES_DIR / "sample_synthetic_geometric.jpg"
    if not p2.exists():
        w, h = 320, 320
        np.random.seed(101)
        y, x = np.ogrid[:h, :w]
        pattern = np.sin(x / 12.0) * np.cos(y / 12.0)
        circle = np.sqrt((x - w / 2) ** 2 + (y - h / 2) ** 2)
        syn = (pattern * 60 + 128) * (circle < 100) + (x / w * 180) * (circle >= 100)
        rgb_arr = np.stack([
            np.clip(syn * 0.9 + 20, 0, 255),
            np.clip(syn * 0.6 + 60, 0, 255),
            np.clip(syn * 1.2 + 10, 0, 255),
        ], axis=-1).astype(np.uint8)
        Image.fromarray(rgb_arr).save(p2, "JPEG", quality=95)

    # 3. Compact 32x32 Thumbnail specimen (matches CIFAKE resolution)
    p3 = SAMPLES_DIR / "sample_cifake_specimen.png"
    if not p3.exists():
        np.random.seed(7)
        arr32 = (np.random.rand(32, 32, 3) * 200 + 40).astype(np.uint8)
        Image.fromarray(arr32).save(p3, "PNG")


def get_sample_specimens() -> List[Dict]:
    """Return available sample presets with their metadata and loaded PIL images."""
    _create_default_samples()
    samples = [
        {
            "id": "nature",
            "title": "Natural Landscape",
            "path": SAMPLES_DIR / "sample_authentic_nature.jpg",
            "description": "High-frequency natural textures, terrain curves, camera sensor noise.",
            "tag": "Photographic",
        },
        {
            "id": "synthetic",
            "title": "Synthetic Geometric",
            "path": SAMPLES_DIR / "sample_synthetic_geometric.jpg",
            "description": "Algorithmic gradient curves and frequency patterns.",
            "tag": "Synthetic Pattern",
        },
        {
            "id": "cifake",
            "title": "CIFAKE Native Scale",
            "path": SAMPLES_DIR / "sample_cifake_specimen.png",
            "description": "32×32 pixel thumbnail matching the native training resolution.",
            "tag": "Native 32px",
        },
    ]
    # Ensure they exist
    valid = []
    for s in samples:
        if s["path"].exists():
            valid.append(s)
    return valid
