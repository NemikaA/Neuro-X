"""3D Grad-CAM visual explainability module for Neuro-X."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Self

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import nn

from src.neuroimaging.manifest import CLASS_NAMES

CLINICAL_DISCLAIMER = (
    "Clinical Decision-Support Notice: Neuro-X AI predictions and Grad-CAM "
    "attention overlays are intended strictly to support—and do not replace—"
    "qualified clinical judgment, radiological review, or formal diagnosis."
)


class GradCAM3D:
    """Computes 3D Grad-CAM attention heatmaps from a target 3D convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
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

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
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
            raise ValueError(
                f"Expected input shape (1, 1, D, H, W), got {tuple(input_tensor.shape)}"
            )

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


def _render_overlay_png_base64(mri_slice: np.ndarray, cam_slice: np.ndarray) -> str:
    """Render a 2D MRI slice with a semi-transparent Grad-CAM heatmap as base64 PNG."""
    fig = Figure(figsize=(3.2, 3.2), dpi=100, facecolor="black")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")

    ax.imshow(np.rot90(mri_slice), cmap="gray", origin="lower")
    ax.imshow(np.rot90(cam_slice), cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0, origin="lower")

    buf = io.BytesIO()
    canvas.print_png(buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_explainability_payload(
    model: nn.Module,
    volume_3d: np.ndarray | str | Path,
    target_class: int | None = None,
    device: str = "cpu",
    save_heatmap_npy: str | Path | None = None,
    save_heatmap_nifti: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a FastAPI/Cornerstone.js-ready JSON-serializable Grad-CAM payload.

    Args:
        model: Trained 3D CNN model exposing ``target_layer`` (e.g. ``NeuroX3DCNN``).
        volume_3d: Normalized ``(96, 96, 96)`` numpy array or path to a ``.npy`` volume.
        target_class: Optional class index (0=CN, 1=MCI, 2=AD); defaults to argmax.
        device: Inference device (defaults to ``"cpu"`` for hospital workstations).
        save_heatmap_npy: Optional output path to save the raw 3D heatmap ``.npy``.
        save_heatmap_nifti: Optional output path to save the 3D heatmap ``.nii.gz``
            for volumetric Cornerstone.js rendering.

    Returns:
        JSON-serializable dictionary with ``predicted_class``, ``probabilities``,
        ``peak_coords``, ``disclaimer``, ``overlays`` (base64 PNGs for ``axial``,
        ``coronal``, and ``sagittal``), and optional saved heatmap paths.
    """
    if isinstance(volume_3d, (str, Path)):
        vol_path = Path(volume_3d)
        if not vol_path.exists():
            raise FileNotFoundError(f"Normalized MRI volume not found: {vol_path}")
        volume = np.load(vol_path).astype(np.float32)
    else:
        volume = np.asarray(volume_3d, dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume (D, H, W), got shape {volume.shape}")

    torch_device = torch.device(device)
    model = model.to(torch_device).eval()
    input_tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).to(torch_device)

    with GradCAM3D(model) as cam:
        heatmap, pred_idx, probs = cam.generate(input_tensor, target_class=target_class)

    slices = extract_peak_slices(volume, heatmap)
    overlays = {
        plane: _render_overlay_png_base64(slices[plane]["mri"], slices[plane]["cam"])
        for plane in ("axial", "coronal", "sagittal")
    }

    saved_npy: str | None = None
    if save_heatmap_npy is not None:
        npy_dest = Path(save_heatmap_npy)
        npy_dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_dest, heatmap.astype(np.float32))
        saved_npy = str(npy_dest)

    saved_nifti: str | None = None
    if save_heatmap_nifti is not None:
        nii_dest = Path(save_heatmap_nifti)
        nii_dest.parent.mkdir(parents=True, exist_ok=True)
        affine = np.diag([2.0, 2.0, 2.0, 1.0]).astype(np.float32)
        nib.save(nib.Nifti1Image(heatmap.astype(np.float32), affine), str(nii_dest))
        saved_nifti = str(nii_dest)

    return {
        "predicted_class": CLASS_NAMES[pred_idx],
        "probabilities": {
            CLASS_NAMES[i]: round(float(probs[i]), 6) for i in range(len(CLASS_NAMES))
        },
        "peak_coords": slices["peak_coords"],
        "disclaimer": CLINICAL_DISCLAIMER,
        "overlays": overlays,
        "heatmap_npy_path": saved_npy,
        "heatmap_nifti_path": saved_nifti,
    }
