# Neuro-X

Multimodal AI platform for pre-symptomatic Alzheimer's disease prediction, combining 3D structural MRI neuroimaging (MUSE parcellation + Brain GCNN), clinical/tabular feature fusion, and a web-based DICOM diagnostic viewer.

---

## Repository Structure

```text
Neuro-X/
├── .github/
│   ├── CODEOWNERS                  # Module ownership for PR reviews
│   └── workflows/ci.yml            # Ruff linting, notebook output check, data/size guard
├── notebooks/
│   └── Neuro_X.ipynb               # Colab setup, Drive mount, dataset inspection & GCNN demo
├── src/
│   ├── neuroimaging/
│   │   ├── dataset.py              # ADNI NIfTI discovery, MONAI transforms & DataLoader
│   │   ├── features.py             # 208-class MUSE ROI volumetric feature extraction
│   │   └── graph.py                # 3D ROI centroids, spatial k-NN graph & node feature matrix
│   ├── models/
│   │   └── gcnn.py                 # Normalized adjacency, DenseGCNLayer & BrainGCNEncoder
│   └── fusion/                     # Multimodal feature fusion (Scikit-Learn, XGBoost, ONNX)
├── backend/
│   ├── main.py                     # FastAPI application (/ and /health endpoints)
│   └── requirements.txt            # Backend API dependencies
├── frontend/                       # React.js UI & Cornerstone.js DICOM viewer (in progress)
├── requirements.txt                # Core ML & neuroimaging dependencies
└── README.md
```

## Team & Module Ownership

| Member | GitHub | Focus Area | Primary Stack | Ownership |
| :--- | :--- | :--- | :--- | :--- |
| **Nemika** | `@NemikaA` | Neuroimaging AI & GCNN | PyTorch, MONAI, NiBabel | `src/neuroimaging/`, `src/models/`, `notebooks/`, `.github/` |
| **Najah** | `@mrphreaker` | Multimodal Fusion & Optimization | Scikit-Learn, XGBoost, ONNX | `src/fusion/` |
| **Kavinu** | `@kavisandewmith-7002` | Full-Stack Web & Viewer | FastAPI, React.js, PostgreSQL, Cornerstone.js | `backend/`, `frontend/` |

---

## Neuroimaging & Brain GCNN Pipeline

The implemented neuroimaging branch converts 3D ADNI NIfTI volumes (`brain_mask` and `muse_seg`) into fixed-dimensional graph embeddings:

1. **Discovery & Preprocessing (`src/neuroimaging/dataset.py`)**
   - `discover_adni_samples` pairs `.nii` / `.nii.gz` brain masks and MUSE segmentations by `(subject_id, visit)`.
   - `AdniNeuroimagingDataset` and `create_neuroimaging_dataloader` apply MONAI transforms (`LoadImaged`, `EnsureChannelFirstd`, `ResizeWithPadOrCropd` to `(208, 256, 256)`, `ToTensord`).
2. **ROI Volumetric Features (`src/neuroimaging/features.py`)**
   - `extract_sample_roi_features` and `extract_batch_roi_features` compute per-ROI voxel counts, volumes ($\text{mm}^3$), brain-normalized relative volumes, and mask overlap across 208 MUSE anatomical labels.
3. **Spatial Brain Graph (`src/neuroimaging/graph.py`)**
   - `build_brain_graph_spec` computes normalized 3D reference centroids per ROI and builds a symmetric spatial $k$-NN graph ($k = 6$ by default) with inverse-distance edge weights $1 / (1 + d)$.
   - `build_node_feature_matrix` builds 6-feature node representations: `[relative_volume, log1p(volume), presence, z, y, x]`.
4. **Graph Convolutional Encoder (`src/models/gcnn.py`)**
   - `BrainGCNEncoder` applies symmetrically normalized adjacency propagation through stacked `DenseGCNLayer` blocks (`Linear → MatMul → LayerNorm → GELU → Dropout`), then projects concatenated mean + max pooled node features into a 128-d graph embedding.

### Quick Example

```python
from src.neuroimaging.dataset import create_neuroimaging_dataloader
from src.neuroimaging.features import extract_batch_roi_features
from src.neuroimaging.graph import build_brain_graph_spec, build_node_feature_matrix
from src.models.gcnn import BrainGCNEncoder

loader = create_neuroimaging_dataloader(
    root_dir="/content/local_dataset/sampleee_dataset",
    batch_size=2,
    shuffle=False,
)
batch = next(iter(loader))

feats = extract_batch_roi_features(batch)
graph_spec = build_brain_graph_spec(batch["muse_seg"], k=6)
x = build_node_feature_matrix(
    roi_voxel_counts=feats["roi_voxel_counts"],
    roi_volume_mm3=feats["roi_volume_mm3"],
    roi_relative_volume=feats["roi_relative_volume"],
    reference_centroids=graph_spec.reference_centroids,
)

encoder = BrainGCNEncoder(in_features=x.shape[-1], hidden_dim=64, out_dim=128, num_layers=2)
graph_emb = encoder(x, graph_spec.edge_index, graph_spec.edge_attr)  # shape: (batch_size, 128)
```

---

## Local Setup

### Core ML Environment

```bash
pip install -r requirements.txt
```

### Backend API (FastAPI)

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Available endpoints:
- `GET /` — API status message
- `GET /health` — Health check (`{"status": "ok"}`)

---

## Dataset Setup (Google Drive)

Datasets and model checkpoints live in Google Drive—**never commit raw scans, `.zip` archives, or model weights to GitHub**.

1. Open Google Drive and go to **Shared with me**.
2. Locate the shared `Neuro-X_Data` folder:
   - `Dataset/` — **Viewer** access (read-only raw archives).
   - `Checkpoints/` — **Editor** access (shared model weights and experiment logs).
3. Right-click `Neuro-X_Data` and select **Organize > Add shortcut > My Drive** (place it in the root of **My Drive**).

Mounted paths inside Colab:
- **Dataset:** `/content/drive/MyDrive/Neuro-X_Data/Dataset`
- **Checkpoints:** `/content/drive/MyDrive/Neuro-X_Data/Checkpoints`

### Available Archives

| File | Size | Purpose |
| :--- | :--- | :--- |
| `sampleee_dataset.zip` | ~1.4 MB | Fast pipeline testing and debugging (`USE_FULL_DATASET = False`) |
| `samplee.zip` | ~24.43 GB | Full training dataset (`USE_FULL_DATASET = True`) |

> Always extract archives into Colab's temporary local SSD (`/content/local_dataset`). Never unzip directly inside `/content/drive/MyDrive/`.

---

## Running in Google Colab

### 1. Configure Your GitHub Token (One-Time)
1. On GitHub, go to **Settings > Developer settings > Personal access tokens > Fine-grained tokens** and create a token scoped to `NemikaA/Neuro-X` with **Contents: Read and write**.
2. In Google Colab, open **Secrets (key icon)** in the left sidebar, add `GITHUB_TOKEN`, and enable **Notebook access**.

### 2. Start a Session
1. In Colab, go to **File > Open notebook > GitHub**, select `NemikaA/Neuro-X`, choose your branch, and open `notebooks/Neuro_X.ipynb`.
2. Update `GITHUB_USER` and `BRANCH_NAME` in Cell 2 to match your username and branch.
3. Keep the runtime on **CPU** while debugging preprocessing; switch to **Runtime > Change runtime type > T4 GPU** for training.
4. Run the setup cells in order to mount Drive, sync the repo to `/content/Neuro-X`, extract the dataset to `/content/local_dataset`, and run the neuroimaging + `BrainGCNEncoder` pipeline.

---

## Git Workflow & CI Checks

Every push and pull request to `main` runs `.github/workflows/ci.yml`, which enforces:
- **Linting:** `ruff check --extend-exclude *.ipynb` across all Python source files.
- **Clean notebooks:** All `.ipynb` cells must have cleared outputs (**Edit > Clear all outputs** in Colab before committing).
- **Data & size guard:** Blocks `.zip`, `.tar`, `.tar.gz`, `.nii`, `.nii.gz`, `.dcm`, `.pt`, `.pth`, `.onnx`, `.ckpt`, and any file larger than 10 MB.

### Conventions
- Work on feature branches (e.g., `feature/mri-preprocessing`, `feature/xgboost-fusion`, `feature/dicom-viewer`) and open a Pull Request into `main`.
- Keep reusable code in `src/` `.py` modules and import it from `notebooks/Neuro_X.ipynb` to avoid notebook merge conflicts.
