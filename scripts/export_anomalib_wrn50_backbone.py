"""One-time export of Anomalib's wide_resnet50_2 PatchCore backbone to ONNX."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Prevent OpenVINO telemetry from writing to user AppData in sandboxed/CI runs.
os.environ.setdefault("CI", "true")

DEFAULT_OUTPUT_PATH = Path("models/onnx/patchcore_backbone_wrn50.onnx")


class PatchcoreBackboneWrapper(nn.Module):
    """Wraps Anomalib Patchcore's feature_extractor + pooler + generate_embedding.

    Expects ImageNet-normalized float32 input of shape (B, 3, 256, 256) and
    outputs raw unnormalized patch embeddings of shape (B, 1024, 1536).
    """

    def __init__(self, patchcore_inner: Any) -> None:
        super().__init__()
        self.feature_extractor = patchcore_inner.feature_extractor
        self.feature_pooler = patchcore_inner.feature_pooler
        self.generate_embedding = patchcore_inner.generate_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        pooled = {layer: self.feature_pooler(feat) for layer, feat in features.items()}
        embedding = self.generate_embedding(pooled)  # (B, 1536, 32, 32)
        batch_size, channels, _, _ = embedding.shape
        return embedding.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)


def _ensure_anomalib_patchcore_importable() -> Any:
    """Import Anomalib Patchcore, bypassing broken openvino.runtime if needed."""
    import sys
    import types

    try:
        from anomalib.models import Patchcore

        return Patchcore
    except Exception:
        pass

    # Stub anomalib.deploy.inferencers.openvino_inferencer when openvino.runtime is absent.
    stub_name = "anomalib.deploy.inferencers.openvino_inferencer"
    if stub_name not in sys.modules:
        stub = types.ModuleType(stub_name)
        stub.OpenVINOInferencer = object  # type: ignore[attr-defined]
        sys.modules[stub_name] = stub
    from anomalib.models import Patchcore

    return Patchcore


def export_backbone(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    pre_trained: bool = True,
    opset: int = 17,
) -> Path:
    """Instantiate Anomalib Patchcore, export backbone to single-file ONNX, and verify."""
    import onnxruntime as ort

    Patchcore = _ensure_anomalib_patchcore_importable()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lightning_model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=pre_trained,
        pre_processor=False,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )
    wrapper = PatchcoreBackboneWrapper(lightning_model.model).eval()

    dummy_input = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    with torch.inference_mode():
        torch_out = wrapper(dummy_input).cpu().numpy()

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["patch_embeddings"],
        "dynamic_axes": {"input": {0: "batch_size"}, "patch_embeddings": {0: "batch_size"}},
    }
    try:
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(output_path),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(wrapper, dummy_input, str(output_path), **export_kwargs)

    # Ensure single self-contained .onnx file (no external data sidecar).
    try:
        import onnx

        onnx_model = onnx.load(str(output_path))
        onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
    except Exception:
        pass

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy_input.numpy()})[0]
    if ort_out.shape != (1, 1024, 1536):
        raise RuntimeError(f"Unexpected ONNX output shape {ort_out.shape}; expected (1, 1024, 1536)")
    if not np.isfinite(ort_out).all():
        raise RuntimeError("ONNX output contains non-finite values")
    if not np.allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4):
        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        raise RuntimeError(f"ONNX verification mismatch: max_abs_diff={max_diff:.6f}")

    size_mb = output_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported & verified {output_path} ({size_mb:.2f} MB), output shape={ort_out.shape}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Anomalib PatchCore wide_resnet50_2 backbone to ONNX.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output ONNX file path.")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading/loading ImageNet weights.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    args = parser.parse_args()
    export_backbone(output_path=args.output, pre_trained=not args.no_pretrained, opset=args.opset)


if __name__ == "__main__":
    main()
