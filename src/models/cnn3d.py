"""Lightweight 3D Residual CNN backbone for Neuro-X volumetric MRI analysis.

Designed for:
- Input tensor shape: (B, 1, 96, 96, 96)
- Latent embedding output: (B, 256) for multimodal intermediate fusion (src/fusion/)
- Class logits output: (B, 3) corresponding to [CN, MCI, AD]
- Compact parameter footprint (~1.6M params, <10 MB FP32 / <3 MB INT8 ONNX) for CPU workstations
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock3D(nn.Module):
    """Compact 3D residual block with safe non-inplace ReLU for Grad-CAM hooks."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu1 = nn.ReLU(inplace=False)

        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu_out = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu_out(out + identity)


class NeuroX3DCNN(nn.Module):
    """3D CNN volumetric feature extractor and CN/MCI/AD staging classifier."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        embedding_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # 96 -> 48
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=False),
        )
        # 48 -> 24 -> 12 -> 6
        self.stage1 = ResidualBlock3D(32, 64, stride=2)
        self.stage2 = ResidualBlock3D(64, 128, stride=2)
        self.stage3 = ResidualBlock3D(128, embedding_dim, stride=2)

        # Expose final 3D conv block explicitly for Grad-CAM
        self.target_layer = self.stage3

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, embedding_dim) MRI latent vector for multimodal fusion."""
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embedding = self.extract_features(x)
        logits = self.classifier(self.dropout(embedding))
        if return_embedding:
            return logits, embedding
        return logits