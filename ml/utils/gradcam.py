"""Grad-CAM heatmap generation for ResNet18 image classifiers."""

import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _jet_colormap(normalized: np.ndarray) -> np.ndarray:
    """Map a [0, 1] 2D float array to uint8 RGB colors using a Jet-like ramp."""
    x = np.clip(normalized, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _resize_for_overlay(image: Image.Image, max_side: int = 512) -> Image.Image:
    width, height = image.size
    largest = max(width, height)
    if largest <= max_side:
        return image
    scale = max_side / float(largest)
    target_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(target_size, Image.Resampling.BILINEAR)


def _overlay_heatmap(
    rgb_image: Image.Image,
    cam_map: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    base_image = _resize_for_overlay(rgb_image.convert("RGB"))
    width, height = base_image.size

    cam_tensor = torch.from_numpy(cam_map).unsqueeze(0).unsqueeze(0).float()
    upsampled = (
        F.interpolate(cam_tensor, size=(height, width), mode="bilinear", align_corners=False)
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )
    max_val = float(upsampled.max())
    min_val = float(upsampled.min())
    if max_val > min_val:
        normalized = (upsampled - min_val) / (max_val - min_val)
    else:
        normalized = np.zeros_like(upsampled)

    heatmap_rgb = _jet_colormap(normalized).astype(np.float32)
    base_rgb = np.asarray(base_image, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * heatmap_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def generate_gradcam_overlay(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_tensor: torch.Tensor,
    rgb_image: Image.Image,
    target_class: int | None = None,
) -> tuple[torch.Tensor, str]:
    """Run a single forward+backward pass and return (logits, base64 PNG data URI)."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _forward_hook(_module: torch.nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad.detach()))

    handle = target_layer.register_forward_hook(_forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        tensor = input_tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(tensor)
            if not activations:
                raise RuntimeError("Target layer did not produce activations for Grad-CAM.")
            class_idx = int(torch.argmax(logits, dim=1).item()) if target_class is None else int(target_class)
            score = logits[0, class_idx]
            score.backward()

        if not gradients:
            raise RuntimeError("Grad-CAM backward pass did not capture target-layer gradients.")

        act = activations[0].detach()[0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    overlay = _overlay_heatmap(rgb_image, cam)
    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return logits.detach(), f"data:image/png;base64,{encoded}"
