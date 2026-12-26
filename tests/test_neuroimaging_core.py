"""Unit tests for Neuro-X Step 1 (3D CNN, Grad-CAM, preprocessing, manifest, splits, ONNX)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
import torchio as tio

from src.models.cnn3d import NeuroX3DCNN
from src.models.export_onnx import export_and_quantize
from src.neuroimaging.gradcam import (
    GradCAM3D,
    extract_peak_slices,
    generate_explainability_payload,
)
from src.neuroimaging.manifest import build_adni_metadata_manifest
from src.neuroimaging.preprocess import (
    TARGET_SHAPE,
    build_torchio_transform,
    dicom_dir_to_nifti,
    preprocess_single_mri,
    validate_nifti_volume,
)
from src.train import patient_level_split


def test_cnn3d_forward_and_embedding_shapes():
    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256).eval()
    x = torch.randn(2, 1, 96, 96, 96)
    logits, emb = model(x, return_embedding=True)

    assert logits.shape == (2, 3)
    assert emb.shape == (2, 256)
    assert torch.allclose(model.extract_features(x), emb, atol=1e-5)


def test_gradcam3d_output_shape_and_range():
    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256).eval()
    x = torch.randn(1, 1, 96, 96, 96)

    with GradCAM3D(model) as cam:
        heatmap, pred_class, probs = cam.generate(x)

    assert heatmap.shape == (96, 96, 96)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0 + 1e-6
    assert pred_class in (0, 1, 2)
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)

    slices = extract_peak_slices(x.squeeze().numpy(), heatmap)
    assert slices["axial"]["cam"].shape == (96, 96)
    assert slices["coronal"]["cam"].shape == (96, 96)
    assert slices["sagittal"]["cam"].shape == (96, 96)


def test_gradcam_explainability_payload_json_and_files(tmp_path: Path):
    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256).eval()
    rng = np.random.default_rng(7)
    vol = rng.standard_normal(TARGET_SHAPE).astype(np.float32)
    vol_path = tmp_path / "sample_mri.npy"
    np.save(vol_path, vol)

    npy_out = tmp_path / "heatmap.npy"
    nii_out = tmp_path / "heatmap.nii.gz"
    payload = generate_explainability_payload(
        model=model,
        volume_3d=vol_path,
        device="cpu",
        save_heatmap_npy=npy_out,
        save_heatmap_nifti=nii_out,
    )

    # Must be strictly JSON-serializable for FastAPI responses
    serialized = json.dumps(payload)
    assert isinstance(serialized, str)

    assert payload["predicted_class"] in {"CN", "MCI", "AD"}
    assert set(payload["probabilities"].keys()) == {"CN", "MCI", "AD"}
    assert np.isclose(sum(payload["probabilities"].values()), 1.0, atol=1e-3)
    assert set(payload["peak_coords"].keys()) == {"x", "y", "z"}
    assert "do not replace" in payload["disclaimer"].lower()

    for plane in ("axial", "coronal", "sagittal"):
        raw_png = base64.b64decode(payload["overlays"][plane])
        assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    assert npy_out.exists()
    assert np.load(npy_out).shape == TARGET_SHAPE
    assert nii_out.exists()
    assert nib.load(str(nii_out)).shape == TARGET_SHAPE


def test_patient_level_split_zero_leakage():
    # 30 unique patients, 2 scans each (60 scans total across 3 balanced classes)
    rows = []
    for i in range(30):
        subj = f"001_S_{1000 + i:04d}"
        label = i % 3
        for visit in ("bl", "m12"):
            rows.append(
                {
                    "scan_id": f"{subj}_{visit}",
                    "subject_id": subj,
                    "path": f"{subj}_{visit}.npy",
                    "label": label,
                }
            )
    manifest = pd.DataFrame(rows)

    train_df, val_df, test_df = patient_level_split(manifest, seed=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(manifest)
    assert set(train_df["subject_id"]).isdisjoint(set(val_df["subject_id"]))
    assert set(train_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))
    assert set(val_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))


def test_onnx_export_and_cpu_parity(tmp_path: Path):
    res = export_and_quantize(
        checkpoint_path=None,
        out_dir=tmp_path / "unpruned",
        prune_amount=0.0,
        num_benchmark_runs=2,
    )
    assert res["fp32_max_logit_diff"] < 1e-4
    assert res["fp32_size_mb"] < 250.0
    assert res["int8_size_mb"] < 250.0
    assert res["int8_cpu_latency_ms"] < 120_000.0
    assert Path(res["benchmark_path"]).exists()

    pruned_res = export_and_quantize(
        checkpoint_path=None,
        out_dir=tmp_path / "pruned",
        prune_amount=0.2,
        export_gcnn=True,
        num_benchmark_runs=2,
    )
    assert pruned_res["fp32_max_logit_diff"] < 1e-4
    assert pruned_res["weight_sparsity"] >= 0.18
    assert pruned_res["int8_size_mb"] < 250.0
    assert "gcnn" in pruned_res
    assert pruned_res["gcnn"]["fp32_max_logit_diff"] < 1e-4


def test_preprocess_torchio_transform_and_validation(tmp_path: Path):
    # Synthetic brain-like foreground sphere inside a 64x64x64 2mm NIfTI volume
    grid = np.zeros((64, 64, 64), dtype=np.float32)
    rng = np.random.default_rng(123)
    grid[16:48, 16:48, 16:48] = rng.uniform(50.0, 200.0, size=(32, 32, 32)).astype(np.float32)

    affine = np.diag([2.0, 2.0, 2.0, 1.0]).astype(np.float32)
    valid_nii = tmp_path / "synthetic_t1.nii.gz"
    nib.save(nib.Nifti1Image(grid, affine), str(valid_nii))

    # Direct TorchIO transform check (brain foreground centered at 32:64 after 64->96 pad)
    transform = build_torchio_transform()
    subject = transform(tio.Subject(mri=tio.ScalarImage(str(valid_nii))))
    arr = subject.mri.data.squeeze(0).numpy()
    assert arr.shape == TARGET_SHAPE
    brain_foreground = arr[32:64, 32:64, 32:64]
    assert abs(float(brain_foreground.mean())) < 0.05
    assert abs(float(brain_foreground.std()) - 1.0) < 0.05

    # End-to-end single-file preprocessing without optional GPU HD-BET/ANTs
    out_npy = tmp_path / "processed.npy"
    vol = preprocess_single_mri(
        input_path=valid_nii,
        output_path=out_npy,
        run_n4=False,
        run_skull_strip=False,
        run_registration=False,
    )
    assert vol.shape == TARGET_SHAPE
    assert vol.dtype == np.float32
    assert out_npy.exists()

    # Error handling: missing file, unsupported extension, corrupted NIfTI, 4D fMRI, empty DICOM dir
    with pytest.raises(FileNotFoundError):
        preprocess_single_mri(tmp_path / "missing.nii.gz")

    bad_ext = tmp_path / "scan.txt"
    bad_ext.write_text("not a nifti", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported MRI file format"):
        validate_nifti_volume(bad_ext)

    corrupted = tmp_path / "corrupted.nii.gz"
    corrupted.write_bytes(b"corrupt-bytes")
    with pytest.raises(ValueError, match="Corrupted or unreadable"):
        validate_nifti_volume(corrupted)

    fmri_4d = tmp_path / "fmri_4d.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((16, 16, 16, 5), dtype=np.float32), affine), str(fmri_4d))
    with pytest.raises(ValueError, match="Unsupported MRI dimensionality"):
        validate_nifti_volume(fmri_4d)

    empty_dicom = tmp_path / "empty_dicom"
    empty_dicom.mkdir()
    with pytest.raises(ValueError, match="No valid 3D DICOM"):
        dicom_dir_to_nifti(empty_dicom, tmp_path / "out.nii.gz")


def test_adni_manifest_builder_mapping_and_filtering(tmp_path: Path):
    csv_path = tmp_path / "adni_meta.csv"
    df_in = pd.DataFrame(
        [
            {"Subject": "001_S_0001", "Group": "CN", "Visit": "bl"},
            {"Subject": "001_S_0001", "Group": "CN", "Visit": "m12"},
            {"Subject": "001_S_0002", "Group": "SMC", "Visit": "sc"},
            {"Subject": "001_S_0003", "Group": "EMCI", "Visit": "v01"},
            {"Subject": "001_S_0004", "Group": "LMCI", "Visit": "m00"},
            {"Subject": "001_S_0005", "Group": "MCI", "Visit": "m24"},
            {"Subject": "001_S_0006", "Group": "AD", "Visit": "bl"},
            {"Subject": "001_S_0007", "Group": "UNKNOWN", "Visit": "bl"},
        ]
    )
    df_in.to_csv(csv_path, index=False)

    out_csv = tmp_path / "normalized_manifest.csv"
    manifest = build_adni_metadata_manifest(
        csv_path=csv_path,
        baseline_only=True,
        deduplicate_subjects=True,
        out_path=out_csv,
    )

    assert out_csv.exists()
    # Subject 0005 (m24) filtered out by baseline_only; 0007 dropped as unknown group; 0001 deduped
    assert set(manifest["subject_id"]) == {
        "001_S_0001",
        "001_S_0002",
        "001_S_0003",
        "001_S_0004",
        "001_S_0006",
    }
    label_map = dict(zip(manifest["subject_id"], manifest["label"], strict=True))
    assert label_map["001_S_0001"] == 0
    assert label_map["001_S_0002"] == 0
    assert label_map["001_S_0003"] == 1
    assert label_map["001_S_0004"] == 1
    assert label_map["001_S_0006"] == 2
