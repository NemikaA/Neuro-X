"""Unit tests for Neuro-X Step 1 (3D CNN, Grad-CAM, patient-level splits, ONNX)."""

import numpy as np
import pandas as pd
import torch

from src.models.cnn3d import NeuroX3DCNN
from src.models.export_onnx import export_and_quantize
from src.neuroimaging.gradcam import GradCAM3D, extract_peak_slices
from src.train import patient_level_split


def test_cnn3d_forward_and_embedding_shapes():
    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256).eval()
    x = torch.randn(2, 1, 96, 96, 96)
    logits, emb = model(x, return_embedding=True)

    assert logits.shape == (2, 3)
    assert emb.shape == (2, 256)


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


def test_patient_level_split_zero_leakage():
    # 30 unique patients, 2 scans each (60 scans total across 3 balanced classes)
    rows = []
    for i in range(30):
        subj = f"001_S_{1000 + i:04d}"
        label = i % 3
        for visit in ("bl", "m12"):
            rows.append(
                {"scan_id": f"{subj}_{visit}", "subject_id": subj, "path": f"{subj}_{visit}.npy", "label": label}
            )
    manifest = pd.DataFrame(rows)

    train_df, val_df, test_df = patient_level_split(manifest, seed=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(manifest)
    assert set(train_df["subject_id"]).isdisjoint(set(val_df["subject_id"]))
    assert set(train_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))
    assert set(val_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))


def test_onnx_export_and_cpu_parity(tmp_path):
    res = export_and_quantize(checkpoint_path=None, out_dir=tmp_path)
    assert res["fp32_max_logit_diff"] < 1e-4
    assert res["int8_size_mb"] < 25.0