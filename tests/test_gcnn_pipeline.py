"""Unit tests for Neuro-X Brain GCNN pipeline and unified dual-branch training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models import BrainGCNEncoder, NeuroX3DCNN, NeuroXGCNN
from src.models.export_onnx import export_gcnn_to_onnx
from src.neuroimaging.features import extract_batch_roi_features
from src.neuroimaging.graph import build_brain_graph_spec, build_node_feature_matrix
from src.train import train_model


def test_gcnn_roi_graph_pipeline_forward_and_embeddings():
    # Synthetic MUSE segmentation batch: (B=2, C=1, D=16, H=16, W=16) with 12 ROI labels
    batch_size = 2
    num_classes = 12
    spatial = (16, 16, 16)

    muse_seg = torch.zeros((batch_size, 1, *spatial), dtype=torch.int64)
    brain_mask = torch.zeros((batch_size, 1, *spatial), dtype=torch.float32)
    for roi_id in range(1, num_classes):
        z0 = (roi_id * 1) % 12
        y0 = (roi_id * 2) % 12
        x0 = (roi_id * 3) % 12
        muse_seg[:, :, z0 : z0 + 3, y0 : y0 + 3, x0 : x0 + 3] = roi_id
        brain_mask[:, :, z0 : z0 + 3, y0 : y0 + 3, x0 : x0 + 3] = 1.0

    batch = {"muse_seg": muse_seg, "brain_mask": brain_mask}
    feats = extract_batch_roi_features(batch, num_classes=num_classes, voxel_volume_mm3=1.0)
    assert feats["roi_voxel_counts"].shape == (batch_size, num_classes)
    assert feats["roi_relative_volume"].shape == (batch_size, num_classes)

    graph_spec = build_brain_graph_spec(
        reference_muse_seg_batch=muse_seg,
        spatial_size=spatial,
        num_classes=num_classes,
        k=4,
    )
    assert graph_spec.reference_centroids.shape == (num_classes, 3)
    assert graph_spec.edge_index.shape[0] == 2
    assert graph_spec.edge_index.shape[1] > 0

    node_x = build_node_feature_matrix(
        roi_voxel_counts=feats["roi_voxel_counts"],
        roi_volume_mm3=feats["roi_volume_mm3"],
        roi_relative_volume=feats["roi_relative_volume"],
        reference_centroids=graph_spec.reference_centroids,
    )
    assert node_x.shape == (batch_size, num_classes, 6)

    assert NeuroXGCNN is BrainGCNEncoder
    model = BrainGCNEncoder(
        in_features=6,
        hidden_dim=32,
        out_dim=128,
        num_layers=2,
        dropout=0.1,
        num_classes=3,
    ).eval()

    logits_only = model(node_x, graph_spec.edge_index, graph_spec.edge_attr)
    logits, emb = model(
        node_x,
        graph_spec.edge_index,
        graph_spec.edge_attr,
        return_embedding=True,
    )
    extracted = model.extract_features(node_x, graph_spec.edge_index, graph_spec.edge_attr)

    assert logits_only.shape == (batch_size, 3)
    assert logits.shape == (batch_size, 3)
    assert emb.shape == (batch_size, 128)
    assert torch.allclose(logits_only, logits, atol=1e-5)
    assert torch.allclose(extracted, emb, atol=1e-5)


def test_gcnn_onnx_export_parity(tmp_path: Path):
    res = export_gcnn_to_onnx(
        checkpoint_path=None,
        out_dir=tmp_path,
        num_nodes=16,
        in_features=6,
        num_benchmark_runs=2,
    )
    assert res["fp32_max_logit_diff"] < 1e-4
    assert res["fp32_max_embedding_diff"] < 1e-4
    assert res["fp32_size_mb"] < 250.0
    assert Path(res["fp32_path"]).exists()


def test_dual_branch_training_shared_splits_and_handoff(tmp_path: Path):
    processed_dir = tmp_path / "processed_mri"
    processed_dir.mkdir()
    out_dir = tmp_path / "artifacts"

    # 21 unique subjects (7 per class -> >=5 per class in inner 5-fold split), fast 1-epoch smoke run
    rng = np.random.default_rng(42)
    meta_rows = []
    groups = ["CN", "MCI", "AD"]
    for i in range(21):
        subj = f"002_S_{2000 + i:04d}"
        grp = groups[i % 3]
        meta_rows.append({"Subject": subj, "Group": grp})
        vol = rng.standard_normal((96, 96, 96)).astype(np.float32) * 0.1
        np.save(processed_dir / f"ADNI_{subj}_T1.npy", vol)

    meta_csv = tmp_path / "metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    summary = train_model(
        processed_dir=processed_dir,
        metadata_csv=meta_csv,
        output_dir=out_dir,
        epochs=1,
        batch_size=7,
        lr=1e-3,
        seed=42,
        model_type="both",
        num_workers=0,
    )

    assert summary["model"] == "both"
    for key in ("accuracy", "macro_f1", "mci_precision", "mci_recall", "mci_f1", "confusion_matrix"):
        assert key in summary
        assert key in summary["cnn3d"]
        assert key in summary["gcnn"]

    # Verify shared zero-leakage split CSVs
    train_s = set(pd.read_csv(out_dir / "split_train.csv")["subject_id"])
    val_s = set(pd.read_csv(out_dir / "split_val.csv")["subject_id"])
    test_s = set(pd.read_csv(out_dir / "split_test.csv")["subject_id"])
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)
    assert len(train_s) + len(val_s) + len(test_s) == 21

    # Verify unified fusion handoff artifacts (.npz and .pt)
    npz_data = np.load(out_dir / "imaging_embeddings.npz", allow_pickle=False)
    assert set(npz_data.files) == {
        "subject_id",
        "scan_id",
        "label",
        "split",
        "cnn3d_embeddings",
        "gcnn_embeddings",
    }
    assert npz_data["cnn3d_embeddings"].shape == (21, 256)
    assert npz_data["gcnn_embeddings"].shape == (21, 128)
    assert set(npz_data["split"].tolist()) == {"train", "val", "test"}

    pt_data = torch.load(out_dir / "imaging_embeddings.pt", map_location="cpu", weights_only=True)
    assert pt_data["cnn3d_embeddings"].shape == (21, 256)
    assert pt_data["gcnn_embeddings"].shape == (21, 128)

    # Verify saved JSON metrics & model checkpoints
    assert (out_dir / "neurox_cnn3d_best.pt").exists()
    assert (out_dir / "neurox_gcnn_best.pt").exists()
    loaded_metrics = json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert "mci_f1" in loaded_metrics
    assert NeuroX3DCNN is not None
