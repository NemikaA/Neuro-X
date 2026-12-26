"""3D Grad-CAM visual explainability module for Neuro-X."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM3D:
    """Computes 3D Grad-CAM attention heatmaps from a target 3D convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles: list = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module, _inputs, output):
            self._activations = output.detach()

        def backward_hook(_module, _grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM3D":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Generate a normalized 3D Grad-CAM heatmap in [0, 1].

        Args:
            input_tensor: Tensor of shape (1, 1, D, H, W).
            target_class: Class index (0=CN, 1=MCI, 2=AD). Uses argmax if None.

        Returns:
            heatmap: 3D numpy array of shape (D, H, W) in [0.0, 1.0].
            pred_class: Predicted or requested class index.
            probs: Softmax probabilities array of shape (num_classes,).
        """
        if input_tensor.ndim != 5 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected input shape (1, 1, D, H, W), got {tuple(input_tensor.shape)}")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

        class_idx = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
        score = logits[0, class_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Global-average pool gradients over spatial dims (D, H, W) -> (1, C, 1, 1, 1)
        weights = self._gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))

        # Trilinear upsampling back to MRI spatial resolution (96, 96, 96)
        cam_upsampled = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        heatmap = cam_upsampled.squeeze().cpu().numpy().astype(np.float32)

        h_min, h_max = float(heatmap.min()), float(heatmap.max())
        if h_max - h_min > 1e-8:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        return heatmap, class_idx, probs


def extract_peak_slices(volume: np.ndarray, heatmap: np.ndarray) -> dict[str, dict]:
    """Extract sagittal, coronal, and axial 2D slices centered on peak Grad-CAM activation."""
    peak_x, peak_y, peak_z = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    return {
        "peak_coords": {"x": int(peak_x), "y": int(peak_y), "z": int(peak_z)},
        "sagittal": {"mri": volume[peak_x, :, :], "cam": heatmap[peak_x, :, :]},
        "coronal": {"mri": volume[:, peak_y, :], "cam": heatmap[:, peak_y, :]},
        "axial": {"mri": volume[:, :, peak_z], "cam": heatmap[:, :, peak_z]},
    }