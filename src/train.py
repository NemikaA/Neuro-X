"""Patient-level training, evaluation, and unified embedding export for Neuro-X.

Supports training the volumetric ``NeuroX3DCNN`` branch, the structural brain-graph
``BrainGCNEncoder`` (GCNN) branch, or ``both`` on the exact same patient-level
train/val/test splits with zero subject leakage.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torchio as tio
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.models.cnn3d import NeuroX3DCNN
from src.models.gcnn import BrainGCNEncoder, build_normalized_adjacency
from src.neuroimaging.graph import BrainGraphSpec, build_spatial_knn_graph
from src.neuroimaging.manifest import CLASS_NAMES, GROUP_TO_LABEL

logger = logging.getLogger(__name__)

SUBJECT_PATTERN = re.compile(r"(\d{3}_S_\d{4})")
DEFAULT_GRID_SIZE = (4, 4, 4)


def extract_subject_id(filename: str) -> str | None:
    """Extract standard ADNI Subject ID (e.g., 031_S_1209) from a scan filename."""
    match = SUBJECT_PATTERN.search(filename)
    return match.group(1) if match else None


def build_manifest(processed_dir: str | Path, metadata_csv: str | Path) -> pd.DataFrame:
    """Match processed .npy scans to patient labels in the ADNI metadata CSV."""
    meta = pd.read_csv(metadata_csv)
    subject_col = "Subject" if "Subject" in meta.columns else (
        "subject_id" if "subject_id" in meta.columns else (
            "PTID" if "PTID" in meta.columns else None
        )
    )
    group_col = "Group" if "Group" in meta.columns else (
        "diagnosis" if "diagnosis" in meta.columns else (
            "DX_bl" if "DX_bl" in meta.columns else None
        )
    )
    if subject_col is None or group_col is None:
        raise ValueError(
            "Metadata CSV must contain 'Subject' (or 'subject_id'/'PTID') and "
            "'Group' (or 'diagnosis'/'DX_bl') columns."
        )

    meta["label"] = meta[group_col].astype(str).str.strip().str.upper().map(GROUP_TO_LABEL)
    subject_labels = (
        meta.dropna(subset=["label"])
        .drop_duplicates(subset=[subject_col])
        .set_index(subject_col)["label"]
        .astype(int)
        .to_dict()
    )

    rows = []
    for npy_path in sorted(Path(processed_dir).glob("*.npy")):
        subject_id = extract_subject_id(npy_path.name)
        if subject_id in subject_labels:
            rows.append(
                {
                    "scan_id": npy_path.stem,
                    "subject_id": subject_id,
                    "path": str(npy_path),
                    "label": subject_labels[subject_id],
                }
            )

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError(f"No matching .npy scans found in {processed_dir} for {metadata_csv}")
    return manifest


def patient_level_split(
    manifest: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split manifest into train (~64-70%), val (~15-16%), test (~15-20%) with ZERO patient leakage."""
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(
        sgkf_outer.split(manifest, manifest["label"], groups=manifest["subject_id"])
    )
    train_val_df = manifest.iloc[train_val_idx].reset_index(drop=True)
    test_df = manifest.iloc[test_idx].reset_index(drop=True)

    sgkf_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    train_idx, val_idx = next(
        sgkf_inner.split(train_val_df, train_val_df["label"], groups=train_val_df["subject_id"])
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Hard leakage assertion (NFR3 / SRS validation requirement)
    train_s = set(train_df["subject_id"])
    val_s = set(val_df["subject_id"])
    test_s = set(test_df["subject_id"])
    assert train_s.isdisjoint(val_s), "Patient leakage detected between train and val!"
    assert train_s.isdisjoint(test_s), "Patient leakage detected between train and test!"
    assert val_s.isdisjoint(test_s), "Patient leakage detected between val and test!"

    return train_df, val_df, test_df


def build_volumetric_brain_graph_spec(
    grid_size: tuple[int, int, int] = DEFAULT_GRID_SIZE,
    k: int = 6,
) -> BrainGraphSpec:
    """Build a deterministic 3D spatial kNN ROI graph over a regular MNI parcellation grid."""
    gx, gy, gz = grid_size
    xs = torch.linspace(0.5 / gx, 1.0 - 0.5 / gx, steps=gx, dtype=torch.float32)
    ys = torch.linspace(0.5 / gy, 1.0 - 0.5 / gy, steps=gy, dtype=torch.float32)
    zs = torch.linspace(0.5 / gz, 1.0 - 0.5 / gz, steps=gz, dtype=torch.float32)
    xx, yy, zz = torch.meshgrid(xs, ys, zs, indexing="ij")
    centroids = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
    edge_index, edge_attr = build_spatial_knn_graph(centroids=centroids, k=k, include_self_loops=False)
    return BrainGraphSpec(
        edge_index=edge_index,
        edge_attr=edge_attr,
        reference_centroids=centroids,
    )


def extract_volume_roi_node_features(
    volume: np.ndarray,
    reference_centroids: torch.Tensor,
    grid_size: tuple[int, int, int] = DEFAULT_GRID_SIZE,
) -> torch.Tensor:
    """Parcellate a (96, 96, 96) MNI MRI volume into ROI node features of shape (N_nodes, 6).

    Per-ROI features: ``[active_voxel_ratio, mean_intensity, std_intensity, cx, cy, cz]``.
    """
    gx, gy, gz = grid_size
    d, h, w = volume.shape
    bd, bh, bw = d // gx, h // gy, w // gz
    cropped = volume[: bd * gx, : bh * gy, : bw * gz].astype(np.float32)
    blocks = cropped.reshape(gx, bd, gy, bh, gz, bw).transpose(0, 2, 4, 1, 3, 5).reshape(-1, bd * bh * bw)

    active_ratio = (blocks != 0.0).mean(axis=1)
    mean_val = blocks.mean(axis=1)
    std_val = blocks.std(axis=1)

    roi_stats = torch.from_numpy(
        np.stack([active_ratio, mean_val, std_val], axis=-1).astype(np.float32)
    )
    return torch.cat([roi_stats, reference_centroids.to(dtype=torch.float32)], dim=-1)


class MRIVolumeDataset(Dataset):
    """Loads pre-processed (96, 96, 96) float32 .npy volumes with optional 3D augmentation."""

    def __init__(self, df: pd.DataFrame, augment: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = (
            tio.Compose(
                [
                    tio.RandomFlip(axes=(0,), p=0.5),
                    tio.RandomAffine(scales=(0.95, 1.05), degrees=8, translation=4, p=0.5),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        vol = np.load(row["path"]).astype(np.float32)  # (96, 96, 96)
        tensor = torch.from_numpy(vol).unsqueeze(0)  # (1, 96, 96, 96)

        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor, int(row["label"]), row["subject_id"], row["scan_id"]


class MRIGraphDataset(Dataset):
    """Extracts deterministic 6-feature ROI graph node matrices from pre-processed .npy scans."""

    def __init__(
        self,
        df: pd.DataFrame,
        graph_spec: BrainGraphSpec,
        grid_size: tuple[int, int, int] = DEFAULT_GRID_SIZE,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.graph_spec = graph_spec
        self.grid_size = grid_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        vol = np.load(row["path"]).astype(np.float32)
        node_feats = extract_volume_roi_node_features(
            vol,
            reference_centroids=self.graph_spec.reference_centroids,
            grid_size=self.grid_size,
        )
        return node_feats, int(row["label"]), row["subject_id"], row["scan_id"]


def compute_classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute standardized CN/MCI/AD metrics with explicit MCI precision/recall/F1."""
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mci_precision": float(report["MCI"]["precision"]),
        "mci_recall": float(report["MCI"]["recall"]),
        "mci_f1": float(report["MCI"]["f1-score"]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "per_class": report,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    """Evaluate 3D CNN overall CN/MCI/AD performance AND separate MCI metrics."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(y.numpy().tolist())

    return compute_classification_metrics(y_true, y_pred)


@torch.no_grad()
def evaluate_gcnn(
    model: BrainGCNEncoder,
    loader: DataLoader,
    norm_adj: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate GCNN overall CN/MCI/AD performance AND separate MCI metrics."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x, norm_adj=norm_adj)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(y.numpy().tolist())

    return compute_classification_metrics(y_true, y_pred)


@torch.no_grad()
def extract_cnn3d_embeddings(
    model: NeuroX3DCNN,
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (N, 256) 3D CNN embeddings aligned to ``df`` order."""
    model.eval()
    loader = DataLoader(MRIVolumeDataset(df, augment=False), batch_size=batch_size, shuffle=False)

    all_embs, all_labels, all_subjects, all_scans = [], [], [], []
    for x, y, subj_ids, scan_ids in loader:
        x = x.to(device, non_blocking=True)
        emb = model.extract_features(x).cpu().numpy()
        all_embs.append(emb)
        all_labels.extend(y.numpy().tolist())
        all_subjects.extend(list(subj_ids))
        all_scans.extend(list(scan_ids))

    return (
        np.concatenate(all_embs, axis=0).astype(np.float32),
        np.array(all_labels, dtype=np.int64),
        np.array(all_subjects),
        np.array(all_scans),
    )


@torch.no_grad()
def extract_gcnn_embeddings(
    model: BrainGCNEncoder,
    df: pd.DataFrame,
    graph_spec: BrainGraphSpec,
    norm_adj: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (N, out_dim) GCNN embeddings aligned to ``df`` order."""
    model.eval()
    loader = DataLoader(MRIGraphDataset(df, graph_spec=graph_spec), batch_size=batch_size, shuffle=False)

    all_embs, all_labels, all_subjects, all_scans = [], [], [], []
    for x, y, subj_ids, scan_ids in loader:
        x = x.to(device, non_blocking=True)
        emb = model.extract_features(x, norm_adj=norm_adj).cpu().numpy()
        all_embs.append(emb)
        all_labels.extend(y.numpy().tolist())
        all_subjects.extend(list(subj_ids))
        all_scans.extend(list(scan_ids))

    return (
        np.concatenate(all_embs, axis=0).astype(np.float32),
        np.array(all_labels, dtype=np.int64),
        np.array(all_subjects),
        np.array(all_scans),
    )


@torch.no_grad()
def export_embeddings(
    model: NeuroX3DCNN,
    df: pd.DataFrame,
    out_npz: str | Path,
    device: torch.device,
    batch_size: int = 8,
) -> None:
    """Export (N, 256) MRI latent vectors indexed by subject_id for src/fusion/."""
    embs, labels, subjects, scans = extract_cnn3d_embeddings(
        model=model,
        df=df,
        device=device,
        batch_size=batch_size,
    )
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        embeddings=embs,
        cnn3d_embeddings=embs,
        labels=labels,
        label=labels,
        subject_ids=subjects,
        subject_id=subjects,
        scan_ids=scans,
        scan_id=scans,
    )


def export_unified_embeddings(
    df: pd.DataFrame,
    out_dir: str | Path,
    cnn3d_embeddings: np.ndarray | None = None,
    gcnn_embeddings: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Save unified patient-indexed imaging embeddings to ``.npz`` and ``.pt`` for ``src/fusion/``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    subject_id = np.asarray(df["subject_id"].astype(str).tolist(), dtype=str)
    scan_id = np.asarray(df["scan_id"].astype(str).tolist(), dtype=str)
    label = np.asarray(df["label"].to_numpy(copy=True), dtype=np.int64)
    split = np.asarray(df["split"].astype(str).tolist(), dtype=str)

    npz_payload: dict[str, np.ndarray] = {
        "subject_id": subject_id,
        "scan_id": scan_id,
        "label": label,
        "split": split,
    }
    pt_payload: dict[str, Any] = {
        "subject_id": subject_id.tolist(),
        "scan_id": scan_id.tolist(),
        "label": torch.from_numpy(label),
        "split": split.tolist(),
    }

    if cnn3d_embeddings is not None:
        npz_payload["cnn3d_embeddings"] = cnn3d_embeddings.astype(np.float32)
        pt_payload["cnn3d_embeddings"] = torch.from_numpy(cnn3d_embeddings.astype(np.float32))
    if gcnn_embeddings is not None:
        npz_payload["gcnn_embeddings"] = gcnn_embeddings.astype(np.float32)
        pt_payload["gcnn_embeddings"] = torch.from_numpy(gcnn_embeddings.astype(np.float32))

    npz_path = out_path / "imaging_embeddings.npz"
    pt_path = out_path / "imaging_embeddings.pt"
    np.savez_compressed(npz_path, **npz_payload)
    torch.save(pt_payload, pt_path)
    return npz_path, pt_path


def _init_wandb(use_wandb: bool, project: str, config: dict[str, Any]):
    if not use_wandb:
        return None
    try:
        import wandb
    except ImportError:
        logger.warning("--wandb requested, but 'wandb' is not installed. Continuing without W&B.")
        return None
    return wandb.init(project=project, config=config)


def _compute_class_weights(train_df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = np.bincount(train_df["label"].to_numpy(), minlength=3).astype(np.float32)
    return torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1.0)), device=device)


def _train_cnn3d_branch(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    out_path: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    wandb_run: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    train_loader = DataLoader(
        MRIVolumeDataset(train_df, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        MRIVolumeDataset(val_df, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        MRIVolumeDataset(test_df, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    weights = _compute_class_weights(train_df, device)
    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_macro_f1 = -1.0
    best_ckpt = out_path / "neurox_cnn3d_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y, _, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(len(train_df), 1)
        print(
            f"[CNN3D] Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_mci_f1={val_metrics['mci_f1']:.4f}"
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "cnn3d/epoch": epoch,
                    "cnn3d/train_loss": avg_loss,
                    "cnn3d/val_accuracy": val_metrics["accuracy"],
                    "cnn3d/val_macro_f1": val_metrics["macro_f1"],
                    "cnn3d/val_mci_f1": val_metrics["mci_f1"],
                }
            )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_metrics = evaluate(model, test_loader, device)
    with open(out_path / "cnn3d_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    export_embeddings(model, full_df, out_path / "mri_embeddings.npz", device, batch_size=batch_size)
    embs, _, _, _ = extract_cnn3d_embeddings(model, full_df, device=device, batch_size=batch_size)
    print(f"Saved best CNN3D model -> {best_ckpt}")
    return test_metrics, embs


def _train_gcnn_branch(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
    out_path: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    wandb_run: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    graph_spec = build_volumetric_brain_graph_spec(grid_size=DEFAULT_GRID_SIZE, k=6)
    num_nodes = graph_spec.reference_centroids.shape[0]
    norm_adj = build_normalized_adjacency(
        num_nodes=num_nodes,
        edge_index=graph_spec.edge_index,
        edge_attr=graph_spec.edge_attr,
        add_self_loops=True,
        device=device,
    )

    train_loader = DataLoader(
        MRIGraphDataset(train_df, graph_spec=graph_spec),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        MRIGraphDataset(val_df, graph_spec=graph_spec),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        MRIGraphDataset(test_df, graph_spec=graph_spec),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    weights = _compute_class_weights(train_df, device)
    model = BrainGCNEncoder(
        in_features=6,
        hidden_dim=64,
        out_dim=128,
        num_layers=2,
        dropout=0.1,
        num_classes=3,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_macro_f1 = -1.0
    best_ckpt = out_path / "neurox_gcnn_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y, _, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, norm_adj=norm_adj)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        val_metrics = evaluate_gcnn(model, val_loader, norm_adj=norm_adj, device=device)
        avg_loss = running_loss / max(len(train_df), 1)
        print(
            f"[GCNN ] Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_mci_f1={val_metrics['mci_f1']:.4f}"
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "gcnn/epoch": epoch,
                    "gcnn/train_loss": avg_loss,
                    "gcnn/val_accuracy": val_metrics["accuracy"],
                    "gcnn/val_macro_f1": val_metrics["macro_f1"],
                    "gcnn/val_mci_f1": val_metrics["mci_f1"],
                }
            )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_metrics = evaluate_gcnn(model, test_loader, norm_adj=norm_adj, device=device)
    with open(out_path / "gcnn_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    embs, _, _, _ = extract_gcnn_embeddings(
        model,
        full_df,
        graph_spec=graph_spec,
        norm_adj=norm_adj,
        device=device,
        batch_size=batch_size,
    )
    print(f"Saved best GCNN model -> {best_ckpt}")
    return test_metrics, embs


def train_model(
    processed_dir: str | Path,
    metadata_csv: str | Path,
    output_dir: str | Path = "artifacts/cnn3d",
    epochs: int = 25,
    batch_size: int = 4,
    lr: float = 1e-4,
    seed: int = 42,
    model_type: str = "cnn3d",
    num_workers: int = 0,
    use_wandb: bool = False,
    wandb_project: str = "neuro-x",
) -> dict[str, Any]:
    """Train 3D CNN, GCNN, or both on identical zero-leakage patient-level splits."""
    if model_type not in {"cnn3d", "gcnn", "both"}:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose 'cnn3d', 'gcnn', or 'both'.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(processed_dir, metadata_csv)
    train_df, val_df, test_df = patient_level_split(manifest, seed=seed)
    train_df.to_csv(out_path / "split_train.csv", index=False)
    val_df.to_csv(out_path / "split_val.csv", index=False)
    test_df.to_csv(out_path / "split_test.csv", index=False)

    train_tagged = train_df.assign(split="train")
    val_tagged = val_df.assign(split="val")
    test_tagged = test_df.assign(split="test")
    full_tagged = pd.concat([train_tagged, val_tagged, test_tagged], ignore_index=True)

    wandb_run = _init_wandb(
        use_wandb=use_wandb,
        project=wandb_project,
        config={
            "model_type": model_type,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
        },
    )

    cnn3d_metrics: dict[str, Any] | None = None
    gcnn_metrics: dict[str, Any] | None = None
    cnn3d_embs: np.ndarray | None = None
    gcnn_embs: np.ndarray | None = None

    try:
        if model_type in {"cnn3d", "both"}:
            cnn3d_metrics, cnn3d_embs = _train_cnn3d_branch(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                full_df=full_tagged,
                out_path=out_path,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                num_workers=num_workers,
                wandb_run=wandb_run,
            )

        if model_type in {"gcnn", "both"}:
            gcnn_metrics, gcnn_embs = _train_gcnn_branch(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                full_df=full_tagged,
                out_path=out_path,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                num_workers=num_workers,
                wandb_run=wandb_run,
            )
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    npz_path, pt_path = export_unified_embeddings(
        df=full_tagged,
        out_dir=out_path,
        cnn3d_embeddings=cnn3d_embs,
        gcnn_embeddings=gcnn_embs,
    )

    if model_type == "both":
        assert cnn3d_metrics is not None and gcnn_metrics is not None
        summary: dict[str, Any] = {
            **cnn3d_metrics,
            "model": "both",
            "cnn3d": cnn3d_metrics,
            "gcnn": gcnn_metrics,
        }
    elif model_type == "cnn3d":
        assert cnn3d_metrics is not None
        summary = {"model": "cnn3d", **cnn3d_metrics}
    else:
        assert gcnn_metrics is not None
        summary = {"model": "gcnn", **gcnn_metrics}

    with open(out_path / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved unified fusion embeddings -> {npz_path} & {pt_path}")
    print(
        f"Patient-Level Test ({model_type}) | acc={summary['accuracy']:.4f} | "
        f"macro_f1={summary['macro_f1']:.4f} | mci_f1={summary['mci_f1']:.4f}"
    )
    return summary


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Train Neuro-X 3D CNN and/or GCNN with patient-level splits"
    )
    parser.add_argument("--processed-dir", required=True, help="Folder of pre-processed .npy scans")
    parser.add_argument("--metadata-csv", required=True, help="ADNI metadata CSV (Subject, Group)")
    parser.add_argument("--output-dir", default="artifacts/cnn3d")
    parser.add_argument(
        "--model",
        dest="model_type",
        default="cnn3d",
        choices=["cnn3d", "gcnn", "both"],
        help="Imaging branch to train on shared patient-level splits",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging")
    parser.add_argument("--wandb-project", default="neuro-x", help="W&B project name")
    args = parser.parse_args()

    train_model(
        processed_dir=args.processed_dir,
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        model_type=args.model_type,
        num_workers=args.num_workers,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
    )
