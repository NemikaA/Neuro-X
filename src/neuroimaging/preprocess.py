"""Reusable 3D T1-weighted MRI pre-processing pipeline for Neuro-X.

Pipeline order:
0. Optional DICOM series conversion to NIfTI (SimpleITK ImageSeriesReader / dcm2niix)
1. Format & integrity validation + RAS canonical reorientation (nibabel)
2. Optional N4 bias-field correction (SimpleITK; skip for ADNI pre-processed scans)
3. Deep-learning skull stripping (HD-BET)
4. Affine spatial registration to MNI152 template (ANTsPy + nilearn)
5. 2mm isotropic resampling, CropOrPad to (96, 96, 96), and brain-only Z-score normalization
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torchio as tio
from tqdm import tqdm

from src.neuroimaging.manifest import build_adni_metadata_manifest

logger = logging.getLogger(__name__)

TARGET_SHAPE = (96, 96, 96)
TARGET_SPACING_MM = 2.0
SUPPORTED_NIFTI_SUFFIXES = (".nii", ".nii.gz")

__all__ = [
    "TARGET_SHAPE",
    "TARGET_SPACING_MM",
    "apply_n4_bias_correction",
    "build_adni_metadata_manifest",
    "build_torchio_transform",
    "dicom_dir_to_nifti",
    "load_mni152_template",
    "preprocess_single_mri",
    "preprocess_zip_batch",
    "validate_nifti_volume",
]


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


def dicom_dir_to_nifti(dicom_dir: str | Path, out_nii_path: str | Path) -> Path:
    """Convert a hospital DICOM series directory to a 3D NIfTI (.nii.gz) file.

    Uses ``SimpleITK.ImageSeriesReader`` first and falls back to ``dcm2niix``
    if available on ``PATH``.

    Raises:
        FileNotFoundError: If ``dicom_dir`` does not exist.
        ValueError: If ``dicom_dir`` is not a directory or contains no readable 3D DICOM series.
    """
    src_dir = Path(dicom_dir)
    if not src_dir.exists():
        raise FileNotFoundError(f"DICOM directory not found: {src_dir}")
    if not src_dir.is_dir():
        raise ValueError(f"Expected a DICOM directory, got file: {src_dir}")

    out_path = Path(out_nii_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sitk_error: str | None = None
    try:
        import SimpleITK as sitk

        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(src_dir))
        if series_ids:
            # Pick the series with the largest number of slices (typically the 3D T1 volume)
            best_files: tuple[str, ...] = ()
            for sid in series_ids:
                files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(src_dir), sid)
                if len(files) > len(best_files):
                    best_files = files

            if best_files:
                reader = sitk.ImageSeriesReader()
                reader.SetFileNames(best_files)
                image = reader.Execute()
                if image.GetDimension() != 3:
                    raise ValueError(
                        f"Unsupported DICOM modality dimension ({image.GetDimension()}D); "
                        "expected a 3D T1-weighted MRI series."
                    )
                sitk.WriteImage(image, str(out_path))
                return out_path
        sitk_error = "SimpleITK found no readable GDCM DICOM series in directory."
    except (ImportError, OSError, RuntimeError) as exc:
        sitk_error = str(exc)

    # Fallback: dcm2niix CLI if installed
    dcm2niix_bin = shutil.which("dcm2niix")
    if dcm2niix_bin is not None:
        with tempfile.TemporaryDirectory() as tmp_out:
            stem = out_path.name.replace(".nii.gz", "").replace(".nii", "")
            cmd = [
                dcm2niix_bin,
                "-z",
                "y",
                "-f",
                stem,
                "-o",
                tmp_out,
                str(src_dir),
            ]
            try:
                subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise ValueError(
                    f"Failed to convert DICOM directory '{src_dir}' via SimpleITK "
                    f"({sitk_error}) and dcm2niix ({exc})."
                ) from exc

            generated = sorted(Path(tmp_out).glob("*.nii.gz")) or sorted(
                Path(tmp_out).glob("*.nii")
            )
            if generated:
                shutil.copy2(generated[0], out_path)
                return out_path

    raise ValueError(
        f"No valid 3D DICOM MRI series could be read from '{src_dir}'. "
        f"Details: {sitk_error or 'dcm2niix unavailable'}"
    )


def validate_nifti_volume(nifti_path: str | Path) -> nib.Nifti1Image:
    """Validate NIfTI file extension, readability, 3D modality shape, and finite voxels.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format is unsupported, corrupted, or not a valid 3D structural MRI.
    """
    path = Path(nifti_path)
    if not path.exists():
        raise FileNotFoundError(f"MRI file not found: {path}")

    lower_name = path.name.lower()
    if not lower_name.endswith(SUPPORTED_NIFTI_SUFFIXES):
        raise ValueError(
            f"Unsupported MRI file format '{path.name}'. "
            "Provide a 3D T1-weighted NIfTI (.nii / .nii.gz) file or a DICOM directory."
        )

    try:
        img = nib.load(str(path))
        data = np.asarray(img.dataobj, dtype=np.float32)
    except (
        nib.filebasedimages.ImageFileError,
        OSError,
        EOFError,
        ValueError,
        RuntimeError,
    ) as exc:
        raise ValueError(f"Corrupted or unreadable NIfTI file '{path}': {exc}") from exc

    # Allow 4D arrays only if the trailing time/channel axis is singleton (e.g. (D, H, W, 1))
    if data.ndim == 4 and data.shape[-1] == 1:
        data = np.squeeze(data, axis=-1)
        img = nib.Nifti1Image(data, img.affine, img.header)
    elif data.ndim != 3:
        raise ValueError(
            f"Unsupported MRI dimensionality {data.shape} in '{path.name}'. "
            "Neuro-X requires 3D structural T1-weighted MRI volumes (4D fMRI/DTI and 2D slices "
            "are not supported)."
        )

    if data.size == 0 or min(data.shape) < 4:
        raise ValueError(
            f"Invalid MRI volume shape {data.shape} in '{path.name}': volume is too small or empty."
        )

    if not np.isfinite(data).any():
        raise ValueError(f"Corrupted MRI volume in '{path.name}': contains no finite voxel values.")

    if float(np.nanmax(np.abs(data))) == 0.0:
        raise ValueError(f"Invalid MRI volume in '{path.name}': all voxel intensities are zero.")

    return img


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
    output_path: str | Path | None = None,
    mni_template=None,
    run_n4: bool = False,
    run_skull_strip: bool = True,
    run_registration: bool = True,
    device: str = "cuda",
) -> np.ndarray:
    """Pre-process a single 3D T1-weighted NIfTI file or DICOM folder into (96, 96, 96) float32.

    Args:
        input_path: Path to a ``.nii``/``.nii.gz`` scan OR a hospital DICOM series directory.
        output_path: Optional path to save the resulting ``.npy`` array.
        mni_template: Pre-loaded ANTs MNI152 template (avoids reloading in loops).
        run_n4: Enable N4 bias correction (True for raw hospital scans, False for ADNI pre-processed).
        run_skull_strip: Enable HD-BET skull stripping.
        run_registration: Enable ANTs affine registration to MNI152.
        device: ``'cuda'`` or ``'cpu'`` for HD-BET.

    Returns:
        Normalized 3D numpy array of shape ``(96, 96, 96)`` with dtype ``float32``.
    """
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"MRI input not found: {src_path}")

    transform = build_torchio_transform()

    with tempfile.TemporaryDirectory() as tmp_dir:
        if src_path.is_dir():
            nifti_source = dicom_dir_to_nifti(
                src_path, os.path.join(tmp_dir, "00_from_dicom.nii.gz")
            )
        else:
            nifti_source = src_path

        validated_img = validate_nifti_volume(nifti_source)
        current_path = os.path.join(tmp_dir, "01_ras.nii.gz")

        # 1. Reorient to canonical RAS
        ras_img = nib.as_closest_canonical(validated_img)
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
    limit: int | None = None,
    run_n4: bool = False,
    device: str = "cuda",
) -> dict[str, int]:
    """Auto-resuming batch pre-processing directly from an ADNI .zip archive."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mni_template = load_mni152_template()

    stats = {"processed": 0, "skipped": 0, "failed": 0}

    with zipfile.ZipFile(zip_path, "r") as zf:
        nii_entries = [f for f in zf.namelist() if f.endswith(SUPPORTED_NIFTI_SUFFIXES)]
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
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    subprocess.CalledProcessError,
                    zipfile.BadZipFile,
                ) as exc:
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
