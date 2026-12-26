"""Patient-level training, evaluation, and embedding export for NeuroX3DCNN."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchio as tio
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from src.models.cnn3d import NeuroX3DCNN

CLASS_NAMES = ["CN", "MCI", "AD"]
GROUP_TO_LABEL = {
    "CN": 0,
    "SMC": 0,
    "MCI": 1,
    "EMCI": 1,
    "LMCI": 1,
    "AD": 2,
}
SUBJECT_PATTERN = re.compile(r"(\d{3}_S_\d{4})")


def extract_subject_id(filename: str) -> Optional[str]:
    """Extract standard ADNI Subject ID (e.g., 031_S_1209) from a scan filename."""
    match = SUBJECT_PATTERN.search(filename)
    return match.group(1) if match else None


def build_manifest(processed_dir: str | Path, metadata_csv: str | Path) -> pd.DataFrame:
    """Match processed .npy scans to patient labels in the ADNI metadata CSV."""
    meta = pd.read_csv(metadata_csv)
    if "Subject" not in meta.columns or "Group" not in meta.columns:
        raise ValueError("Metadata CSV must contain 'Subject' and 'Group' columns.")

    meta["label"] = meta["Group"].map(GROUP_TO_LABEL)
    subject_labels = (
        meta.dropna(subset=["label"])
        .drop_duplicates(subset=["Subject"])
        .set_index("Subject")["label"]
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
    """Split manifest into train (70%), val (15%), test (15%) with ZERO patient leakage."""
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


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Evaluate overall CN/MCI/AD performance AND separate MCI metrics."""
    model.eval()
    y_true, y_pred = [], []

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(y.numpy().tolist())

    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True, zero_division=0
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
def export_embeddings(
    model: NeuroX3DCNN,
    df: pd.DataFrame,
    out_npz: str | Path,
    device: torch.device,
    batch_size: int = 8,
) -> None:
    """Export (N, 256) MRI latent vectors indexed by subject_id for src/fusion/."""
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

    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        embeddings=np.concatenate(all_embs, axis=0).astype(np.float32),
        labels=np.array(all_labels, dtype=np.int64),
        subject_ids=np.array(all_subjects),
        scan_ids=np.array(all_scans),
    )


def train_model(
    processed_dir: str,
    metadata_csv: str,
    output_dir: str = "artifacts/cnn3d",
    epochs: int = 25,
    batch_size: int = 4,
    lr: float = 1e-4,
    seed: int = 42,
) -> None:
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

    train_loader = DataLoader(
        MRIVolumeDataset(train_df, augment=True), batch_size=batch_size, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        MRIVolumeDataset(val_df, augment=False), batch_size=batch_size, shuffle=False, num_workers=2
    )
    test_loader = DataLoader(
        MRIVolumeDataset(test_df, augment=False), batch_size=batch_size, shuffle=False, num_workers=2
    )

    # Inverse-frequency class weights to handle CN/MCI/AD imbalance
    counts = np.bincount(train_df["label"].values, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1.0)), device=device)

    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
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
            f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_mci_f1={val_metrics['mci_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), best_ckpt)

    # Load best checkpoint, run patient-level test evaluation, and export embeddings for Najah
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    with open(out_path / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    export_embeddings(model, manifest, out_path / "mri_embeddings.npz", device, batch_size=batch_size)
    print(f"Saved best model -> {best_ckpt}")
    print(f"Saved fusion embeddings -> {out_path / 'mri_embeddings.npz'}")
    print(
        f"Patient-Level Test | acc={test_metrics['accuracy']:.4f} | "
        f"macro_f1={test_metrics['macro_f1']:.4f} | mci_f1={test_metrics['mci_f1']:.4f}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Neuro-X 3D CNN with patient-level splits")
    parser.add_argument("--processed-dir", required=True, help="Folder of pre-processed .npy scans")
    parser.add_argument("--metadata-csv", required=True, help="ADNI metadata CSV (Subject, Group)")
    parser.add_argument("--output-dir", default="artifacts/cnn3d")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train_model(
        processed_dir=args.processed_dir,
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )