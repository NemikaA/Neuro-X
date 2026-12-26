"""Reusable 3D T1-weighted MRI pre-processing pipeline for Neuro-X.

Pipeline order:
1. RAS canonical reorientation (nibabel)
2. Optional N4 bias-field correction (SimpleITK; skip for ADNI pre-processed scans)
3. Deep-learning skull stripping (HD-BET)
4. Affine spatial registration to MNI152 template (ANTsPy + nilearn)
5. 2mm isotropic resampling, CropOrPad to (96, 96, 96), and brain-only Z-score normalization
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torchio as tio
from tqdm import tqdm

logger = logging.getLogger(__name__)

TARGET_SHAPE = (96, 96, 96)
TARGET_SPACING_MM = 2.0


def build_torchio_transform(
    spacing: float = TARGET_SPACING_MM,
    target_shape: tuple[int, int, int] = TARGET_SHAPE,
) -> tio.Compose:
    """Create the deterministic spatial + intensity normalization pipeline."""
    return tio.Compose(
        [
            tio.Resample(spacing),
            tio.CropOrPad(target_shape),
            tio.ZNormalization(masking_method=lambda x: x > 0),
        ]
    )


def apply_n4_bias_correction(input_path: str, output_path: str) -> str:
    """Run SimpleITK N4 bias-field correction (for raw/non-ADNI clinical scans)."""
    import SimpleITK as sitk

    img = sitk.ReadImage(input_path, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrected = corrector.Execute(img, mask)
    sitk.WriteImage(corrected, output_path)
    return output_path


def load_mni152_template():
    """Fetch and load the standard ICBM 152 T1 template via nilearn & ANTsPy."""
    import ants
    from nilearn import datasets

    template_path = datasets.fetch_icbm152_2009()["t1"]
    return ants.image_read(template_path)


def preprocess_single_mri(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    mni_template=None,
    run_n4: bool = False,
    run_skull_strip: bool = True,
    run_registration: bool = True,
    device: str = "cuda",
) -> np.ndarray:
    """Pre-process a single 3D T1-weighted NIfTI MRI into a (96, 96, 96) float32 array.

    Args:
        input_path: Path to raw or ADNI pre-processed .nii / .nii.gz scan.
        output_path: Optional path to save the resulting .npy array.
        mni_template: Pre-loaded ANTs MNI152 template (avoids reloading in loops).
        run_n4: Enable N4 bias correction (set True for raw hospital uploads, False for ADNI pre-processed).
        run_skull_strip: Enable HD-BET skull stripping.
        run_registration: Enable ANTs affine registration to MNI152.
        device: 'cuda' or 'cpu' for HD-BET.

    Returns:
        Normalized 3D numpy array of shape (96, 96, 96) with dtype float32.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"MRI file not found: {input_path}")

    transform = build_torchio_transform()

    with tempfile.TemporaryDirectory() as tmp_dir:
        current_path = os.path.join(tmp_dir, "01_ras.nii.gz")

        # 1. Reorient to canonical RAS
        ras_img = nib.as_closest_canonical(nib.load(str(input_path)))
        nib.save(ras_img, current_path)

        # 2. Optional N4 bias-field correction
        if run_n4:
            n4_path = os.path.join(tmp_dir, "02_n4.nii.gz")
            current_path = apply_n4_bias_correction(current_path, n4_path)

        # 3. Skull stripping via HD-BET
        if run_skull_strip:
            bet_path = os.path.join(tmp_dir, "03_bet.nii.gz")
            cmd = ["hd-bet", "-i", current_path, "-o", bet_path, "-device", device]
            if device == "cpu":
                cmd.append("--disable_tta")
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            current_path = bet_path

        # 4. Affine spatial registration to MNI152
        if run_registration:
            import ants

            template = mni_template if mni_template is not None else load_mni152_template()
            reg = ants.registration(
                fixed=template,
                moving=ants.image_read(current_path),
                type_of_transform="Affine",
            )
            reg_path = os.path.join(tmp_dir, "04_mni_reg.nii.gz")
            ants.image_write(reg["warpedmovout"], reg_path)
            current_path = reg_path

        # 5. Resample (2mm), CropOrPad (96,96,96), brain-only Z-score normalization
        subject = tio.Subject(mri=tio.ScalarImage(current_path))
        processed = transform(subject)
        volume = processed.mri.data.squeeze(0).numpy().astype(np.float32)

    if volume.shape != TARGET_SHAPE:
        raise ValueError(f"Unexpected output volume shape {volume.shape}; expected {TARGET_SHAPE}")

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_p, volume)

    return volume


def preprocess_zip_batch(
    zip_path: str | Path,
    out_dir: str | Path,
    limit: Optional[int] = None,
    run_n4: bool = False,
    device: str = "cuda",
) -> dict[str, int]:
    """Auto-resuming batch pre-processing directly from an ADNI .zip archive."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mni_template = load_mni152_template()

    stats = {"processed": 0, "skipped": 0, "failed": 0}

    with zipfile.ZipFile(zip_path, "r") as zf:
        nii_entries = [f for f in zf.namelist() if f.endswith((".nii", ".nii.gz"))]
        if limit is not None:
            nii_entries = nii_entries[:limit]

        logger.info("Found %d NIfTI scans in %s", len(nii_entries), zip_path)

        for entry in tqdm(nii_entries, desc="Pre-processing ADNI MRIs"):
            base_name = os.path.basename(entry).replace(".nii.gz", "").replace(".nii", "")
            out_path = out_dir / f"{base_name}.npy"

            if out_path.exists():
                stats["skipped"] += 1
                continue

            with tempfile.TemporaryDirectory() as extract_dir:
                try:
                    raw_path = zf.extract(entry, path=extract_dir)
                    preprocess_single_mri(
                        input_path=raw_path,
                        output_path=out_path,
                        mni_template=mni_template,
                        run_n4=run_n4,
                        run_skull_strip=True,
                        run_registration=True,
                        device=device,
                    )
                    stats["processed"] += 1
                except Exception as exc:
                    stats["failed"] += 1
                    logger.warning("Failed on %s: %s", base_name, exc)

    return stats


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Neuro-X 3D MRI Pre-processing CLI")
    parser.add_argument("--zip-path", type=str, help="Path to local ADNI .zip archive")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for .npy tensors")
    parser.add_argument("--limit", type=int, default=None, help="Optional scan count limit for testing")
    parser.add_argument("--run-n4", action="store_true", help="Enable N4 bias-field correction")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    summary = preprocess_zip_batch(
        zip_path=args.zip_path,
        out_dir=args.out_dir,
        limit=args.limit,
        run_n4=args.run_n4,
        device=args.device,
    )
    print("Pre-processing complete:", summary)