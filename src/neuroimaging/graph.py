from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BrainGraphSpec:
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    reference_centroids: torch.Tensor


def compute_reference_centroids(
    muse_seg_batch: torch.Tensor,
    spatial_size: tuple[int, int, int] = (208, 256, 256),
    num_classes: int = 208,
) -> torch.Tensor:
    depth, height, width = spatial_size
    z_grid = torch.linspace(0.0, 1.0, steps=depth, dtype=torch.float32)
    y_grid = torch.linspace(0.0, 1.0, steps=height, dtype=torch.float32)
    x_grid = torch.linspace(0.0, 1.0, steps=width, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(z_grid, y_grid, x_grid, indexing="ij")
    coords = torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)

    weighted_sums = torch.zeros((num_classes, 3), dtype=torch.float32)
    total_weights = torch.zeros((num_classes,), dtype=torch.float32)

    device = coords.device
    for idx in range(muse_seg_batch.shape[0]):
        seg = muse_seg_batch[idx].squeeze(0).to(dtype=torch.int64).clamp(0, num_classes - 1).reshape(-1)
        counts = torch.bincount(seg, minlength=num_classes).to(dtype=torch.float32)
        for c in range(num_classes):
            if counts[c] > 0:
                pts = coords[seg == c].to(device)
                weighted_sums[c] += pts.sum(dim=0)
                total_weights[c] += counts[c]

    centroids = torch.zeros((num_classes, 3), dtype=torch.float32)
    valid = total_weights > 0
    centroids[valid] = weighted_sums[valid] / total_weights[valid].unsqueeze(-1)
    return centroids


def build_spatial_knn_graph(
    centroids: torch.Tensor,
    k: int = 6,
    include_self_loops: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_nodes = centroids.shape[0]
    active_mask = centroids.abs().sum(dim=-1) > 0
    active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)

    if active_indices.numel() == 0:
        return (
            torch.zeros((2, 0), dtype=torch.int64),
            torch.zeros((0, 1), dtype=torch.float32),
        )

    active_centroids = centroids[active_indices]
    dist_matrix = torch.cdist(active_centroids, active_centroids, p=2.0)

    effective_k = min(k, max(active_indices.numel() - 1, 0))
    edges: set[tuple[int, int]] = set()

    if effective_k > 0:
        dist_for_knn = dist_matrix.clone()
        dist_for_knn.fill_diagonal_(float("inf"))
        _, knn_idx = torch.topk(dist_for_knn, k=effective_k, dim=-1, largest=False)

        for i_pos, u_node in enumerate(active_indices.tolist()):
            for j_pos in knn_idx[i_pos].tolist():
                v_node = int(active_indices[j_pos].item())
                edges.add((u_node, v_node))
                edges.add((v_node, u_node))

    if include_self_loops:
        for u_node in active_indices.tolist():
            edges.add((int(u_node), int(u_node)))

    if not edges:
        return (
            torch.zeros((2, 0), dtype=torch.int64),
            torch.zeros((0, 1), dtype=torch.float32),
        )

    sorted_edges = sorted(edges)
    src = [u for u, _ in sorted_edges]
    dst = [v for _, v in sorted_edges]
    edge_index = torch.tensor([src, dst], dtype=torch.int64)

    full_dist = torch.cdist(centroids, centroids, p=2.0)
    edge_dists = full_dist[edge_index[0], edge_index[1]]
    edge_attr = (1.0 / (1.0 + edge_dists)).unsqueeze(-1).to(dtype=torch.float32)

    _ = num_nodes
    return edge_index, edge_attr


def build_brain_graph_spec(
    reference_muse_seg_batch: torch.Tensor,
    spatial_size: tuple[int, int, int] = (208, 256, 256),
    num_classes: int = 208,
    k: int = 6,
    include_self_loops: bool = False,
) -> BrainGraphSpec:
    centroids = compute_reference_centroids(
        muse_seg_batch=reference_muse_seg_batch,
        spatial_size=spatial_size,
        num_classes=num_classes,
    )
    edge_index, edge_attr = build_spatial_knn_graph(
        centroids=centroids,
        k=k,
        include_self_loops=include_self_loops,
    )
    return BrainGraphSpec(
        edge_index=edge_index,
        edge_attr=edge_attr,
        reference_centroids=centroids,
    )


def build_node_feature_matrix(
    roi_voxel_counts: torch.Tensor,
    roi_volume_mm3: torch.Tensor,
    roi_relative_volume: torch.Tensor,
    reference_centroids: torch.Tensor,
) -> torch.Tensor:
    log_vol = torch.log1p(roi_volume_mm3.clamp(min=0.0))
    present = (roi_voxel_counts > 0.0).to(dtype=torch.float32)

    if roi_relative_volume.ndim == 1:
        centroids = reference_centroids
        feats = torch.stack(
            [
                roi_relative_volume.to(dtype=torch.float32),
                log_vol.to(dtype=torch.float32),
                present,
                centroids[:, 0],
                centroids[:, 1],
                centroids[:, 2],
            ],
            dim=-1,
        )
        return feats

    batch_size, num_nodes = roi_relative_volume.shape
    centroids_batched = reference_centroids.unsqueeze(0).expand(batch_size, num_nodes, 3)
    return torch.stack(
        [
            roi_relative_volume.to(dtype=torch.float32),
            log_vol.to(dtype=torch.float32),
            present,
            centroids_batched[..., 0],
            centroids_batched[..., 1],
            centroids_batched[..., 2],
        ],
        dim=-1,
    )