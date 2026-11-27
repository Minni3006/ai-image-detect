"""
model.py
ResNet-18 transfer learning model for binary image classification.

Research context:
    ResNet-18 is a well-established convolutional neural network pretrained on
    ImageNet (1.2 million images, 1000 classes). We adapt it for binary
    classification (REAL vs AI-GENERATED) by replacing its final fully connected
    layer with a new 2-class linear layer and fine-tuning on the CIFAKE dataset.

    This is our baseline transfer-learning experiment. The research contribution
    lies in the experimental setup, evaluation methodology, and analysis —
    not in a novel architecture.

Design decisions:
    - Returns raw logits from forward(). Softmax is applied only at inference
      time (predict.py) so CrossEntropyLoss can be used directly during training.
    - Backbone freezing is configurable: start frozen (train head only), then
      optionally unfreeze for full fine-tuning after N epochs.
    - Pretrained weights use the current torchvision IMAGENET1K_V1 API.
    - Unsupported model names raise a clear ValueError rather than silently
      falling back to random initialisation.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from src.config import CFG, NUM_CLASSES, DEVICE


# ── Supported model registry ──────────────────────────────────────────────────
# Add entries here when comparing additional backbones in future experiments.
_SUPPORTED_MODELS = {"resnet18"}


# ── Model factory ─────────────────────────────────────────────────────────────

def create_model(
    model_name: str = None,
    num_classes: int = None,
    pretrained: bool = None,
    freeze_backbone: bool = None,
) -> nn.Module:
    """
    Build and return a ResNet-18 model adapted for binary classification.

    All arguments default to values in config.yaml when not supplied.

    Args:
        model_name:      Architecture name. Currently only "resnet18" is supported.
        num_classes:     Number of output classes (default: 2).
        pretrained:      If True, load ImageNet weights. If False, random init.
        freeze_backbone: If True, freeze all layers except the final classifier.

    Returns:
        nn.Module on the configured device (CUDA or CPU).

    Raises:
        ValueError: If model_name is not in the supported registry.
        RuntimeError: If pretrained weights cannot be loaded (network issue).
    """
    # ── Resolve arguments from config when not explicitly provided ────────────
    model_name      = model_name      or CFG["model"]["name"]
    num_classes     = num_classes     or CFG["model"]["num_classes"]
    pretrained      = pretrained      if pretrained      is not None else CFG["model"]["pretrained"]
    freeze_backbone = freeze_backbone if freeze_backbone is not None else CFG["model"]["freeze_backbone"]

    # ── Validate model name ───────────────────────────────────────────────────
    if model_name not in _SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. "
            f"Supported models: {sorted(_SUPPORTED_MODELS)}"
        )

    # ── Load backbone ─────────────────────────────────────────────────────────
    if pretrained:
        try:
            weights = ResNet18_Weights.IMAGENET1K_V1
            backbone = models.resnet18(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load ImageNet pretrained weights for ResNet-18. "
                "Check your internet connection or torchvision installation. "
                f"Original error: {exc}"
            ) from exc
    else:
        backbone = models.resnet18(weights=None)

    # ── Freeze backbone parameters ────────────────────────────────────────────
    if freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad = False

    # ── Replace the final fully connected layer ───────────────────────────────
    # ResNet-18's original fc layer: Linear(512, 1000)
    # We replace it with:            Linear(512, num_classes)
    # The new layer is always trainable regardless of freeze_backbone.
    in_features = backbone.fc.in_features          # 512 for ResNet-18
    backbone.fc = nn.Linear(in_features, num_classes)
    # backbone.fc is a new layer — its parameters have requires_grad=True by default

    backbone = backbone.to(DEVICE)
    return backbone


# ── Unfreeze backbone ─────────────────────────────────────────────────────────

def unfreeze_backbone(model: nn.Module) -> None:
    """
    Unfreeze all backbone parameters for full fine-tuning.
    Call this after the initial head-only training phase.
    The final fc layer is already trainable; this enables the rest.
    """
    for param in model.parameters():
        param.requires_grad = True


# ── Model summary ─────────────────────────────────────────────────────────────

def model_summary(model: nn.Module) -> dict:
    """
    Calculate and return model statistics.
    All counts come from the actual model — nothing is hard-coded.

    Returns:
        dict with keys: model_name, total_params, trainable_params,
                        frozen_params, pretrained, freeze_backbone,
                        num_classes, output_features
    """
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params    = total_params - trainable_params

    summary = {
        "model_name":       CFG["model"]["name"],
        "pretrained":       CFG["model"]["pretrained"],
        "freeze_backbone":  CFG["model"]["freeze_backbone"],
        "num_classes":      model.fc.out_features,
        "output_features":  model.fc.out_features,
        "total_params":     total_params,
        "trainable_params": trainable_params,
        "frozen_params":    frozen_params,
        "device":           str(next(model.parameters()).device),
    }
    return summary


def print_model_summary(model: nn.Module) -> None:
    """Print a formatted model summary to stdout."""
    s = model_summary(model)
    print()
    print("=" * 52)
    print("  Model Summary")
    print("=" * 52)
    print(f"  Architecture     : {s['model_name']}")
    print(f"  Pretrained       : ImageNet (IMAGENET1K_V1)" if s["pretrained"]
          else f"  Pretrained       : No (random initialisation)")
    print(f"  Output classes   : {s['num_classes']}  (0=REAL, 1=AI-GENERATED)")
    print(f"  Device           : {s['device']}")
    print(f"  Backbone frozen  : {s['freeze_backbone']}")
    print(f"  -----------------------------------------")
    print(f"  Total params     : {s['total_params']:>12,}")
    print(f"  Trainable params : {s['trainable_params']:>12,}")
    print(f"  Frozen params    : {s['frozen_params']:>12,}")
    print("=" * 52)
    print()
