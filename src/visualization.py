"""
visualization.py
Grad-CAM explainability for the trained ResNet-18.

Grad-CAM (Selvaraju et al., 2017) weights the feature maps of the last
convolutional block (layer4) by the gradient of the chosen class score
with respect to those feature maps. The result highlights regions that
contributed more strongly to the model's score for that class.

The heatmap is computed from the actual model's activations and gradients.
It is an explanation aid only: it does not prove that any region was
manipulated or generated.
"""

from typing import Dict, Optional

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def grad_cam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_index: Optional[int] = None,
    target_layer: Optional[torch.nn.Module] = None,
) -> Dict:
    """
    Compute a Grad-CAM map for one image.

    Args:
        model:        Trained model in eval mode (weights are not modified).
        input_tensor: Preprocessed (1, 3, H, W) tensor.
        target_index: Class to explain; defaults to the predicted class.
        target_layer: Layer whose activations are used; defaults to model.layer4.

    Returns:
        dict with 'cam' (H×W float array in [0, 1]), 'target_index',
        and 'probs' (softmax from this same forward pass, used as a sanity check).
    """
    layer = target_layer if target_layer is not None else model.layer4
    device = next(model.parameters()).device
    store = {}

    def _hook(_module, _inp, out):
        # The backbone may be frozen (requires_grad=False), so make the
        # activation a graph node we can differentiate with respect to.
        if not out.requires_grad:
            out = out.detach().requires_grad_(True)
        store["act"] = out
        return out

    handle = layer.register_forward_hook(_hook)
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(input_tensor.to(device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
            idx = int(probs.argmax()) if target_index is None else int(target_index)
            act = store["act"]
            grads = torch.autograd.grad(logits[0, idx], act)[0]
    finally:
        handle.remove()

    weights = grads.mean(dim=(2, 3), keepdim=True)              # (1, C, 1, 1)
    cam = torch.relu((weights * act).sum(dim=1))[0].detach()    # (h, w)
    cam = cam.cpu().numpy()
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h, w = input_tensor.shape[-2:]
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((w, h), Image.BILINEAR)
    return {
        "cam": np.asarray(cam_img, dtype=np.float32) / 255.0,
        "target_index": idx,
        "probs": [float(p) for p in probs],
        "raw_resolution": tuple(act.shape[-2:]),
    }


def overlay_heatmap(base: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0, 1] CAM onto an RGB image of the same size."""
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    heat_img = Image.fromarray(heat).resize(base.size, Image.BILINEAR)
    return Image.blend(base.convert("RGB"), heat_img, alpha)


def heatmap_image(cam: np.ndarray) -> Image.Image:
    """Colour-mapped CAM on its own."""
    return Image.fromarray((colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8))


def generate_forensic_evidence_sheet(
    original: Image.Image,
    cam_overlay: Image.Image,
    fft_spectrum: Image.Image,
    ela_image: Image.Image,
    tile_size: int = 300,
) -> Image.Image:
    """
    Combine all 4 forensic visual modalities into a single high-resolution 2x2 evidence sheet.
    """
    from PIL import ImageDraw

    sheet = Image.new("RGB", (tile_size * 2 + 30, tile_size * 2 + 80), color=(15, 23, 42))
    draw = ImageDraw.Draw(sheet)

    tiles = [
        (original, "Original Image", (10, 35)),
        (cam_overlay, "Grad-CAM Activation", (tile_size + 20, 35)),
        (fft_spectrum, "2D FFT Frequency Spectrum", (10, tile_size + 65)),
        (ela_image, "Error Level Analysis (ELA)", (tile_size + 20, tile_size + 65)),
    ]

    # Title
    draw.text((15, 10), "AI DETECTOR · MULTI-MODAL FORENSIC EVIDENCE SHEET", fill=(240, 245, 255))

    for img, label, (x, y) in tiles:
        resized = img.convert("RGB").resize((tile_size, tile_size), Image.BILINEAR)
        sheet.paste(resized, (x, y))
        draw.text((x + 6, y - 18), label, fill=(160, 175, 200))

    return sheet

