"""Export NeuroX3DCNN (and BrainGCNEncoder) to ONNX + INT8 quantized ONNX and benchmark CPU inference.

Enforces SRS CPU-only hospital deployment targets (FR10, NFR5, NFR6):
- FP32 PyTorch vs ONNX numerical parity: max absolute logit diff < 1e-4
- Model footprint: < 250 MB on disk
- CPU-only inference latency: well under 120,000 ms (2 minutes) per scan
"""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from torch.nn.utils import prune

from src.models.cnn3d import NeuroX3DCNN
from src.models.gcnn import BrainGCNEncoder

MAX_MODEL_SIZE_MB = 250.0
MAX_CPU_LATENCY_MS = 120_000.0
MAX_PARITY_DIFF = 1e-4


class DualOutputWrapper(nn.Module):
    """Wraps NeuroX3DCNN so ONNX Runtime returns (logits, embedding) in one pass."""

    def __init__(self, model: NeuroX3DCNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(x, return_embedding=True)


class GCNNDualOutputWrapper(nn.Module):
    """Wraps BrainGCNEncoder with explicit normalized adjacency for static ONNX export."""

    def __init__(self, model: BrainGCNEncoder) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        node_features: torch.Tensor,
        norm_adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(node_features, norm_adj=norm_adj, return_embedding=True)


def prune_model_l1(model: nn.Module, amount: float) -> float:
    """Apply L1 unstructured magnitude pruning to Conv3d/Linear layers and bake masks permanently.

    Args:
        model: PyTorch module to prune in place.
        amount: Fraction of weights to zero out in ``[0.0, 1.0)``.

    Returns:
        Global measured sparsity ratio across pruned weight tensors.
    """
    if not 0.0 <= amount < 1.0:
        raise ValueError(f"prune_amount must be in [0.0, 1.0), got {amount}")

    pruned_modules: list[nn.Module] = []
    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            if amount > 0.0:
                prune.l1_unstructured(module, name="weight", amount=amount)
                prune.remove(module, "weight")
            pruned_modules.append(module)

    total_params = 0
    zero_params = 0
    for module in pruned_modules:
        weight = module.weight.detach()
        total_params += weight.numel()
        zero_params += int((weight == 0).sum().item())

    return float(zero_params / max(total_params, 1))


def _onnx_export_kwargs(opset: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"opset_version": opset}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # Use single-file TorchScript exporter so quantize_dynamic operates cleanly across PyTorch 2.x
        kwargs["dynamo"] = False
    return kwargs


def export_gcnn_to_onnx(
    checkpoint_path: str | Path | None = None,
    out_dir: str | Path = "artifacts/onnx",
    num_nodes: int = 64,
    in_features: int = 6,
    opset: int = 17,
    num_benchmark_runs: int = 5,
) -> dict[str, Any]:
    """Export ``BrainGCNEncoder`` to FP32 ONNX returning ``(logits, embedding)`` and benchmark CPU."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = BrainGCNEncoder(
        in_features=in_features,
        hidden_dim=64,
        out_dim=128,
        num_layers=2,
        dropout=0.1,
        num_classes=3,
    )
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()

    wrapper = GCNNDualOutputWrapper(model).eval()
    dummy_x = torch.randn(1, num_nodes, in_features, dtype=torch.float32)
    dummy_adj = torch.eye(num_nodes, dtype=torch.float32)

    fp32_path = out_path / "neurox_gcnn_fp32.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_adj),
        str(fp32_path),
        input_names=["node_features", "norm_adj"],
        output_names=["logits", "embedding"],
        dynamic_axes={
            "node_features": {0: "batch"},
            "logits": {0: "batch"},
            "embedding": {0: "batch"},
        },
        **_onnx_export_kwargs(opset),
    )

    with torch.no_grad():
        pt_logits, pt_emb = wrapper(dummy_x, dummy_adj)

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    inputs = {"node_features": dummy_x.numpy(), "norm_adj": dummy_adj.numpy()}
    ort_logits, ort_emb = sess.run(None, inputs)

    max_logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    max_emb_diff = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))

    runs = max(num_benchmark_runs, 1)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, inputs)
    avg_cpu_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    size_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    assert max_logit_diff < MAX_PARITY_DIFF, f"GCNN ONNX logit diff {max_logit_diff} >= {MAX_PARITY_DIFF}"
    assert size_mb < MAX_MODEL_SIZE_MB, f"GCNN ONNX size {size_mb:.2f} MB >= {MAX_MODEL_SIZE_MB} MB"
    assert avg_cpu_ms < MAX_CPU_LATENCY_MS, f"GCNN CPU latency {avg_cpu_ms:.2f} ms >= {MAX_CPU_LATENCY_MS} ms"

    return {
        "fp32_path": str(fp32_path),
        "fp32_size_mb": round(size_mb, 3),
        "fp32_max_logit_diff": round(max_logit_diff, 6),
        "fp32_max_embedding_diff": round(max_emb_diff, 6),
        "fp32_cpu_latency_ms": round(avg_cpu_ms, 2),
    }


def export_and_quantize(
    checkpoint_path: str | Path | None = None,
    out_dir: str | Path = "artifacts/onnx",
    opset: int = 17,
    prune_amount: float = 0.0,
    export_gcnn: bool = False,
    gcnn_checkpoint_path: str | Path | None = None,
    gcnn_num_nodes: int = 64,
    num_benchmark_runs: int = 5,
) -> dict[str, Any]:
    """Prune (optional), export FP32 & INT8 ONNX, benchmark on CPU, and save ``benchmark_cpu.json``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256)
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()

    weight_sparsity = prune_model_l1(model, amount=prune_amount)

    wrapper = DualOutputWrapper(model).eval()
    dummy = torch.randn(1, 1, 96, 96, 96, dtype=torch.float32)

    fp32_path = out_path / "neurox_cnn3d_fp32.onnx"
    int8_path = out_path / "neurox_cnn3d_int8.onnx"

    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["mri_volume"],
        output_names=["logits", "embedding"],
        dynamic_axes={
            "mri_volume": {0: "batch"},
            "logits": {0: "batch"},
            "embedding": {0: "batch"},
        },
        **_onnx_export_kwargs(opset),
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    # Verify numerical parity (FP32 ONNX vs PyTorch) and benchmark CPU latency
    with torch.no_grad():
        pt_logits, _pt_emb = wrapper(dummy)

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_logits, _ort_emb = sess_fp32.run(None, {"mri_volume": dummy.numpy()})
    max_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))

    runs = max(num_benchmark_runs, 1)
    t_fp32 = time.perf_counter()
    for _ in range(runs):
        sess_fp32.run(None, {"mri_volume": dummy.numpy()})
    avg_fp32_ms = ((time.perf_counter() - t_fp32) / runs) * 1000.0

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(runs):
        sess_int8.run(None, {"mri_volume": dummy.numpy()})
    avg_cpu_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    fp32_size_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    int8_size_mb = os.path.getsize(int8_path) / (1024 * 1024)

    # Enforce SRS deployment constraints
    assert max_diff < MAX_PARITY_DIFF, f"FP32 ONNX max logit diff {max_diff} >= {MAX_PARITY_DIFF}"
    assert fp32_size_mb < MAX_MODEL_SIZE_MB, f"FP32 size {fp32_size_mb:.2f} MB >= {MAX_MODEL_SIZE_MB} MB"
    assert int8_size_mb < MAX_MODEL_SIZE_MB, f"INT8 size {int8_size_mb:.2f} MB >= {MAX_MODEL_SIZE_MB} MB"
    assert avg_cpu_ms < MAX_CPU_LATENCY_MS, f"INT8 CPU latency {avg_cpu_ms:.2f} ms >= {MAX_CPU_LATENCY_MS} ms"

    results: dict[str, Any] = {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(int8_size_mb, 2),
        "fp32_max_logit_diff": round(max_diff, 6),
        "fp32_cpu_latency_ms": round(avg_fp32_ms, 2),
        "int8_cpu_latency_ms": round(avg_cpu_ms, 2),
        "prune_amount": float(prune_amount),
        "weight_sparsity": round(weight_sparsity, 4),
        "parity_passed": max_diff < MAX_PARITY_DIFF,
        "size_under_250mb": fp32_size_mb < MAX_MODEL_SIZE_MB and int8_size_mb < MAX_MODEL_SIZE_MB,
        "latency_under_120s": avg_cpu_ms < MAX_CPU_LATENCY_MS,
    }

    if export_gcnn:
        results["gcnn"] = export_gcnn_to_onnx(
            checkpoint_path=gcnn_checkpoint_path,
            out_dir=out_path,
            num_nodes=gcnn_num_nodes,
            opset=opset,
            num_benchmark_runs=runs,
        )

    benchmark_path = out_path / "benchmark_cpu.json"
    with open(benchmark_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    results["benchmark_path"] = str(benchmark_path)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export and quantize NeuroX models to ONNX")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained CNN3D .pt weights")
    parser.add_argument("--out-dir", type=str, default="artifacts/onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--prune-amount",
        type=float,
        default=0.0,
        help="Optional L1 magnitude pruning fraction in [0.0, 1.0), e.g. 0.2",
    )
    parser.add_argument(
        "--export-gcnn",
        action="store_true",
        help="Also export BrainGCNEncoder to ONNX and include CPU benchmark",
    )
    parser.add_argument("--gcnn-checkpoint", type=str, default=None, help="Optional GCNN .pt weights")
    parser.add_argument("--gcnn-num-nodes", type=int, default=64)
    args = parser.parse_args()

    print(
        json.dumps(
            export_and_quantize(
                checkpoint_path=args.checkpoint,
                out_dir=args.out_dir,
                opset=args.opset,
                prune_amount=args.prune_amount,
                export_gcnn=args.export_gcnn,
                gcnn_checkpoint_path=args.gcnn_checkpoint,
                gcnn_num_nodes=args.gcnn_num_nodes,
            ),
            indent=2,
        )
    )
