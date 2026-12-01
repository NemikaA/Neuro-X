from __future__ import annotations

from typing import Any

import torch


def extract_sample_roi_features(
    muse_seg: torch.Tensor,
    brain_mask: torch.Tensor | None = None,
    num_classes: int = 208,
    voxel_volume_mm3: float = 1.0,
) -> dict[str, torch.Tensor]:
    seg = muse_seg.squeeze(0).to(dtype=torch.int64)
    clamped = seg.clamp(min=0, max=num_classes - 1)
    flat_seg = clamped.reshape(-1)

    roi_voxel_counts = torch.bincount(flat_seg, minlength=num_classes).to(dtype=torch.float32)
    roi_volume_mm3 = roi_voxel_counts * voxel_volume_mm3

    total_seg_voxels = roi_voxel_counts[1:].sum()

    if brain_mask is not None:
        mask = brain_mask.squeeze(0) > 0.5
        brain_voxels = mask.sum().to(dtype=torch.float32)
        brain_volume_mm3 = brain_voxels * voxel_volume_mm3
        inside_mask_seg_voxels = ((seg > 0) & mask).sum().to(dtype=torch.float32)
        mask_overlap_ratio = inside_mask_seg_voxels / total_seg_voxels.clamp(min=1.0)
        denom = brain_voxels.clamp(min=1.0)
    else:
        brain_voxels = total_seg_voxels
        brain_volume_mm3 = total_seg_voxels * voxel_volume_mm3
        mask_overlap_ratio = torch.tensor(1.0, dtype=torch.float32)
        denom = total_seg_voxels.clamp(min=1.0)

    roi_relative_volume = roi_voxel_counts / denom

    return {
        "roi_voxel_counts": roi_voxel_counts,
        "roi_volume_mm3": roi_volume_mm3,
        "roi_relative_volume": roi_relative_volume,
        "brain_voxels": brain_voxels,
        "brain_volume_mm3": brain_volume_mm3,
        "total_seg_voxels": total_seg_voxels,
        "mask_overlap_ratio": mask_overlap_ratio,
    }


def extract_batch_roi_features(
    batch: dict[str, Any],
    num_classes: int = 208,
    voxel_volume_mm3: float = 1.0,
) -> dict[str, torch.Tensor]:
    muse_batch = batch["muse_seg"]
    mask_batch = batch.get("brain_mask")

    per_sample: list[dict[str, torch.Tensor]] = []
    for idx in range(muse_batch.shape[0]):
        single_mask = mask_batch[idx] if mask_batch is not None else None
        per_sample.append(
            extract_sample_roi_features(
                muse_seg=muse_batch[idx],
                brain_mask=single_mask,
                num_classes=num_classes,
                voxel_volume_mm3=voxel_volume_mm3,
            )
        )

    keys = per_sample[0].keys()
    return {key: torch.stack([item[key] for item in per_sample], dim=0) for key in keys}