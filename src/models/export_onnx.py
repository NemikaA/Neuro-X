"""Export NeuroX3DCNN to ONNX + INT8 quantized ONNX and benchmark CPU inference."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.models.cnn3d import NeuroX3DCNN


class DualOutputWrapper(nn.Module):
    """Wraps NeuroX3DCNN so ONNX Runtime returns (logits, embedding) in one pass."""

    def __init__(self, model: NeuroX3DCNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(x, return_embedding=True)


def export_and_quantize(
    checkpoint_path: Optional[str | Path] = None,
    out_dir: str | Path = "artifacts/onnx",
    opset: int = 17,
) -> dict[str, float | str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = NeuroX3DCNN(in_channels=1, num_classes=3, embedding_dim=256)
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    wrapper = DualOutputWrapper(model).eval()
    dummy = torch.randn(1, 1, 96, 96, 96, dtype=torch.float32)

    fp32_path = out_dir / "neurox_cnn3d_fp32.onnx"
    int8_path = out_dir / "neurox_cnn3d_int8.onnx"

    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["mri_volume"],
        output_names=["logits", "embedding"],
        dynamic_axes={"mri_volume": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=opset,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    # Verify numerical parity (FP32 ONNX vs PyTorch) and benchmark CPU latency
    with torch.no_grad():
        pt_logits, pt_emb = wrapper(dummy)

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_emb = sess_fp32.run(None, {"mri_volume": dummy.numpy()})
    max_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for _ in range(5):
        sess_int8.run(None, {"mri_volume": dummy.numpy()})
    avg_cpu_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0

    results = {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_size_mb": round(os.path.getsize(fp32_path) / (1024 * 1024), 2),
        "int8_size_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 2),
        "fp32_max_logit_diff": round(max_diff, 6),
        "int8_cpu_latency_ms": round(avg_cpu_ms, 2),
    }
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export and quantize NeuroX3DCNN to ONNX")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt weights")
    parser.add_argument("--out-dir", type=str, default="artifacts/onnx")
    args = parser.parse_args()

    print(export_and_quantize(checkpoint_path=args.checkpoint, out_dir=args.out_dir))