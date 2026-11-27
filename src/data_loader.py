"""
data_loader.py
PyTorch Dataset and DataLoader construction for the AI image detector.

Key design decisions:
- CIFAKEDataset reads images directly from the CIFAKE source paths.
  No images are copied to the project directory.
- Training transform applies augmentation; val/test transform does not.
- Images are 32x32 in CIFAKE. We resize to 256 then center-crop to 224
  for val/test, and use RandomResizedCrop(224) for training.
- ImageNet normalisation is applied to all splits.
- A worker_init_fn ensures DataLoader workers respect the global seed.
"""

from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import CFG, SEED, CLASS_NAMES

# ── Transforms ────────────────────────────────────────────────────────────────

def get_train_transform() -> transforms.Compose:
    """Augmented transform — applied to training data only."""
    aug = CFG["augmentation"]
    img = CFG["image"]
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(aug["random_resized_crop"]),
        transforms.RandomHorizontalFlip(p=aug["horizontal_flip_prob"]),
        transforms.RandomRotation(degrees=aug["rotation_degrees"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=img["mean"], std=img["std"]),
    ])


def get_eval_transform() -> transforms.Compose:
    """Deterministic transform — applied to val and test data."""
    img = CFG["image"]
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img["crop_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=img["mean"], std=img["std"]),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class CIFAKEDataset(Dataset):
    """
    PyTorch Dataset that reads images directly from CIFAKE source paths.
    Accepts a list of (Path, label) tuples produced by preprocessing.py.

    Args:
        samples:   List of (image_path, label_index) tuples.
        transform: torchvision transform to apply.
    """

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform: transforms.Compose,
    ) -> None:
        self.samples   = samples
        self.transform = transform
        self.classes   = CLASS_NAMES          # ["REAL", "AI-GENERATED"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except (UnidentifiedImageError, OSError):
            # Return a black image tensor so one bad file does not crash a batch
            image = Image.new("RGB", (32, 32), color=0)
        tensor = self.transform(image)
        return tensor, label


# ── DataLoader factory ────────────────────────────────────────────────────────

def _worker_init(worker_id: int) -> None:
    """Seed each DataLoader worker for reproducibility."""
    import numpy as np, random
    seed = SEED + worker_id
    random.seed(seed)
    np.random.seed(seed)


def build_dataloaders(
    train_samples: List[Tuple[Path, int]],
    val_samples:   List[Tuple[Path, int]],
    test_samples:  List[Tuple[Path, int]],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build and return (train_loader, val_loader, test_loader).

    - Training loader: shuffled, augmented.
    - Val / test loaders: ordered, deterministic.
    - Batch size and num_workers come from config.yaml.
    """
    batch_size  = CFG["training"]["batch_size"]
    num_workers = CFG["data"]["num_workers"]
    pin = torch.cuda.is_available()   # pin_memory only benefits CUDA

    train_ds = CIFAKEDataset(train_samples, get_train_transform())
    val_ds   = CIFAKEDataset(val_samples,   get_eval_transform())
    test_ds  = CIFAKEDataset(test_samples,  get_eval_transform())

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        worker_init_fn=_worker_init,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader
