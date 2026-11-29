from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    ResizeWithPadOrCropd,
    ToTensord,
)
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class NeuroimagingSample:
    subject_id: str
    visit: str
    brain_mask_path: Path | None
    muse_seg_path: Path | None


def discover_adni_samples(root_dir: str | Path) -> list[NeuroimagingSample]:
    base_path = Path(root_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {base_path}")

    grouped: dict[tuple[str, str], dict[str, Path]] = {}

    for file_path in sorted(base_path.rglob("*")):
        if not file_path.is_file():
            continue
        name_lower = file_path.name.lower()
        if not (name_lower.endswith(".nii") or name_lower.endswith(".nii.gz")):
            continue

        parts = file_path.relative_to(base_path).parts
        subject_id = _extract_subject_id(parts, file_path.stem)
        visit = _extract_visit(parts)
        modality = _classify_modality(file_path)

        if modality is None:
            continue

        key = (subject_id, visit)
        grouped.setdefault(key, {})[modality] = file_path

    samples: list[NeuroimagingSample] = []
    for (subject_id, visit), modalities in sorted(grouped.items()):
        samples.append(
            NeuroimagingSample(
                subject_id=subject_id,
                visit=visit,
                brain_mask_path=modalities.get("brain_mask"),
                muse_seg_path=modalities.get("muse_seg"),
            )
        )
    return samples


def _extract_subject_id(parts: tuple[str, ...], stem: str) -> str:
    for part in parts:
        if len(part) >= 10 and part[3] == "_" and part[5] == "_":
            return part
    tokens = stem.split("_")
    for idx in range(len(tokens) - 2):
        if len(tokens[idx]) == 3 and len(tokens[idx + 1]) == 1 and len(tokens[idx + 2]) >= 4:
            return f"{tokens[idx]}_{tokens[idx + 1]}_{tokens[idx + 2]}"
    return parts[1] if len(parts) > 1 else stem


def _extract_visit(parts: tuple[str, ...]) -> str:
    for part in parts:
        if len(part) >= 19 and part[4] == "-" and part[7] == "-" and part[10] == "_":
            return part
    return "unknown_visit"


def _classify_modality(path: Path) -> str | None:
    full_str = str(path).lower()
    if "brain_mask" in full_str or "brainmask" in full_str:
        return "brain_mask"
    if "muse_segmentation" in full_str or "muse" in full_str:
        return "muse_seg"
    return None


def build_neuroimaging_transforms(
    spatial_size: tuple[int, int, int] = (208, 256, 256),
    keys: tuple[str, ...] = ("brain_mask", "muse_seg"),
    modes: tuple[str, ...] = ("nearest", "nearest"),
) -> Compose:
    return Compose(
        [
            LoadImaged(keys=list(keys), image_only=True, allow_missing_keys=True),
            EnsureChannelFirstd(keys=list(keys), channel_dim="no_channel", allow_missing_keys=True),
            ResizeWithPadOrCropd(
                keys=list(keys),
                spatial_size=spatial_size,
                mode=list(modes),
                allow_missing_keys=True,
            ),
            ToTensord(keys=list(keys), allow_missing_keys=True),
        ]
    )


class AdniNeuroimagingDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        root_dir: str | Path,
        spatial_size: tuple[int, int, int] = (208, 256, 256),
        require_both: bool = True,
        transforms: Compose | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.spatial_size = spatial_size
        self.samples = [
            s
            for s in discover_adni_samples(self.root_dir)
            if not require_both or (s.brain_mask_path is not None and s.muse_seg_path is not None)
        ]
        if not self.samples:
            raise ValueError(f"No valid neuroimaging samples found under {self.root_dir}")

        keys: list[str] = []
        modes: list[str] = []
        if any(s.brain_mask_path is not None for s in self.samples):
            keys.append("brain_mask")
            modes.append("nearest")
        if any(s.muse_seg_path is not None for s in self.samples):
            keys.append("muse_seg")
            modes.append("nearest")

        self.transforms = transforms or build_neuroimaging_transforms(
            spatial_size=spatial_size,
            keys=tuple(keys),
            modes=tuple(modes),
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        item: dict[str, Any] = {
            "subject_id": sample.subject_id,
            "visit": sample.visit,
        }
        if sample.brain_mask_path is not None:
            item["brain_mask"] = str(sample.brain_mask_path)
        if sample.muse_seg_path is not None:
            item["muse_seg"] = str(sample.muse_seg_path)

        transformed = self.transforms(item)

        if "brain_mask" in transformed:
            transformed["brain_mask"] = transformed["brain_mask"].to(dtype=torch.float32)
        if "muse_seg" in transformed:
            transformed["muse_seg"] = transformed["muse_seg"].to(dtype=torch.int64)

        return transformed


def inspect_nifti_header(path: str | Path) -> dict[str, Any]:
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj)
    return {
        "path": str(path),
        "shape": tuple(int(x) for x in arr.shape),
        "voxel_spacing_mm": tuple(round(float(z), 4) for z in img.header.get_zooms()[:3]),
        "dtype": str(arr.dtype),
    }


def create_neuroimaging_dataloader(
    root_dir: str | Path,
    batch_size: int = 2,
    shuffle: bool = False,
    num_workers: int = 0,
    spatial_size: tuple[int, int, int] = (208, 256, 256),
    require_both: bool = True,
) -> DataLoader[dict[str, Any]]:
    dataset = AdniNeuroimagingDataset(
        root_dir=root_dir,
        spatial_size=spatial_size,
        require_both=require_both,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )