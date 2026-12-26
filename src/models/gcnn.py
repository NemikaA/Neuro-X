"""Graph Convolutional Network (GCNN) branch for Neuro-X ROI structural brain graphs.

Exposes the same dual-output interface as ``NeuroX3DCNN``:
- ``extract_features(...)`` returns a fixed-size patient latent embedding ``(B, out_dim)``.
- ``forward(..., return_embedding=False)`` returns ``logits`` of shape ``(B, 3)`` or
  ``(logits, embedding)`` when ``return_embedding=True``.
"""

from __future__ import annotations

import torch
from torch import nn


def build_normalized_adjacency(
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None = None,
    add_self_loops: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    target_device = device if device is not None else edge_index.device
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=target_device)

    if edge_index.numel() > 0:
        src = edge_index[0].to(device=target_device, dtype=torch.long)
        dst = edge_index[1].to(device=target_device, dtype=torch.long)
        if edge_attr is not None and edge_attr.numel() > 0:
            weights = edge_attr.squeeze(-1).to(device=target_device, dtype=torch.float32)
        else:
            weights = torch.ones((src.shape[0],), dtype=torch.float32, device=target_device)
        adj.index_put_((src, dst), weights, accumulate=True)
        adj = torch.maximum(adj, adj.transpose(0, 1))

    if add_self_loops:
        adj.fill_diagonal_(1.0)

    deg = adj.sum(dim=-1).clamp(min=1e-6)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    return deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(0)


class DenseGCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self.norm = nn.LayerNorm(out_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        h = torch.matmul(norm_adj.unsqueeze(0), h)
        h = self.norm(h)
        h = self.act(h)
        return self.dropout(h)


class BrainGCNEncoder(nn.Module):
    """ROI Graph Convolutional Network encoder and CN/MCI/AD staging classifier."""

    def __init__(
        self,
        in_features: int = 6,
        hidden_dim: int = 64,
        out_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.embedding_dim = out_dim
        self.num_classes = num_classes

        layers: list[DenseGCNLayer] = []
        current_dim = in_features
        for _ in range(num_layers):
            layers.append(DenseGCNLayer(current_dim, hidden_dim, dropout=dropout))
            current_dim = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.head_dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(out_dim, num_classes)

    def extract_features(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        *,
        norm_adj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``(B, out_dim)`` patient graph latent vector for multimodal fusion."""
        if norm_adj is None:
            if edge_index is None:
                raise ValueError("Either 'edge_index' or precomputed 'norm_adj' must be provided.")
            norm_adj = build_normalized_adjacency(
                num_nodes=x.shape[1],
                edge_index=edge_index,
                edge_attr=edge_attr,
                add_self_loops=True,
                device=x.device,
            )

        h = x
        for layer in self.layers:
            h = layer(h, norm_adj)

        mean_pool = h.mean(dim=1)
        max_pool = h.amax(dim=1)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.proj(pooled)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        *,
        norm_adj: torch.Tensor | None = None,
        return_embedding: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embedding = self.extract_features(
            x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            norm_adj=norm_adj,
        )
        logits = self.classifier(self.head_dropout(embedding))
        if return_embedding:
            return logits, embedding
        return logits


NeuroXGCNN = BrainGCNEncoder
