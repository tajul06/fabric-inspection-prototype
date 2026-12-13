"""Batch .ckpt to .npz PatchCore memory bank extractor."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch


def _inject_precision_type_compatibility() -> None:
    """Provide legacy anomalib.PrecisionType enum for older .ckpt unpickling."""
    try:
        import anomalib
    except Exception:
        return
    if hasattr(anomalib, "PrecisionType"):
        return

    class PrecisionType(Enum):
        FLOAT16 = "float16"
        FLOAT32 = "float32"
        BFLOAT16 = "bfloat16"
        MIXED = "mixed"

    anomalib.PrecisionType = PrecisionType  # type: ignore[attr-defined]

_PATTERN_DIR_RE = re.compile(r"^(woven|knitted|knitten|knit)_(.+)$", re.IGNORECASE)
_VERSION_DIR_RE = re.compile(r"^v(\d+)$", re.IGNORECASE)

_POST_PROCESSOR_KEY_MAP: dict[str, str] = {
    "post_processor._image_threshold": "image_threshold",
    "post_processor.image_threshold": "image_threshold",
    "image_threshold.value": "image_threshold",
    "image_threshold": "image_threshold",
    "post_processor._pixel_threshold": "pixel_threshold",
    "post_processor.pixel_threshold": "pixel_threshold",
    "pixel_threshold.value": "pixel_threshold",
    "pixel_threshold": "pixel_threshold",
    "post_processor.image_min": "image_min",
    "image_min": "image_min",
    "post_processor.image_max": "image_max",
    "image_max": "image_max",
    "post_processor.pixel_min": "pixel_min",
    "pixel_min": "pixel_min",
    "post_processor.pixel_max": "pixel_max",
    "pixel_max": "pixel_max",
    "post_processor.min": "min",
    "normalization_metrics.min": "min",
    "min": "min",
    "post_processor.max": "max",
    "normalization_metrics.max": "max",
    "max": "max",
}


def _canonicalize_pattern_id(raw_name: str) -> str:
    """Normalize pattern folder/name to match MLModelManager._build_pattern_key."""
    cleaned = raw_name.strip().lower()
    match = _PATTERN_DIR_RE.match(cleaned)
    if match:
        fabric, pattern = match.group(1), match.group(2).strip()
        if fabric in {"knit", "knitted", "knitten"}:
            fabric = "knitten"
        return f"{fabric}_{pattern}"
    return cleaned


def derive_pattern_id(ckpt_path: Path, ckpt_root: Path) -> str:
    """Derive a clean pattern_id from a nested .ckpt path under ckpt_root."""
    rel_parts = ckpt_path.relative_to(ckpt_root).parts[:-1]
    for part in rel_parts:
        if _PATTERN_DIR_RE.match(part.strip()):
            return _canonicalize_pattern_id(part)
    if rel_parts:
        return _canonicalize_pattern_id(rel_parts[0])
    return _canonicalize_pattern_id(ckpt_path.stem)


def _ckpt_priority(ckpt_path: Path) -> tuple[int, int, str]:
    """Rank checkpoints within the same pattern folder (higher is better)."""
    name = ckpt_path.name.lower()
    if "best" in name:
        return (3, 0, name)
    version = 0
    for part in ckpt_path.parts:
        m = _VERSION_DIR_RE.match(part)
        if m:
            version = max(version, int(m.group(1)))
    if name == "model.ckpt":
        return (2, version, name)
    if name == "last.ckpt":
        return (1, version, name)
    return (0, version, name)


def discover_pattern_ckpts(ckpt_dir: Path) -> dict[str, Path]:
    """Recursively discover .ckpt files under ckpt_dir and pick the best per pattern_id."""
    ckpt_dir = Path(ckpt_dir)
    best_by_pattern: dict[str, Path] = {}
    for ckpt_path in sorted(ckpt_dir.rglob("*.ckpt")):
        if not ckpt_path.is_file():
            continue
        pattern_id = derive_pattern_id(ckpt_path, ckpt_dir)
        existing = best_by_pattern.get(pattern_id)
        if existing is None or _ckpt_priority(ckpt_path) > _ckpt_priority(existing):
            best_by_pattern[pattern_id] = ckpt_path
    return best_by_pattern


def extract_bank_from_ckpt(ckpt_path: Path, output_path: Path) -> dict[str, Any]:
    """Load a PatchCore .ckpt and save float16 memory_bank + finite post_processor stats to .npz."""
    ckpt_path = Path(ckpt_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _inject_precision_type_compatibility()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = raw_ckpt.get("state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unexpected checkpoint format in {ckpt_path}")

    bank_tensor = state_dict.get("model.memory_bank")
    if bank_tensor is None:
        bank_tensor = state_dict.get("memory_bank")
    if bank_tensor is None:
        raise KeyError(f"model.memory_bank not found in {ckpt_path}")

    bank_fp16 = bank_tensor.detach().cpu().numpy().astype(np.float16)
    payload: dict[str, np.ndarray] = {"memory_bank": bank_fp16}

    for src_key, dst_key in _POST_PROCESSOR_KEY_MAP.items():
        if src_key not in state_dict or dst_key in payload:
            continue
        raw_val = state_dict[src_key]
        val = float(raw_val.detach().cpu().reshape(-1)[0].item()) if torch.is_tensor(raw_val) else float(raw_val)
        if np.isfinite(val):
            payload[dst_key] = np.array(val, dtype=np.float32)

    np.savez(output_path, **payload)
    size_bytes = output_path.stat().st_size
    return {
        "pattern_id": output_path.stem,
        "ckpt_path": ckpt_path,
        "output_path": output_path,
        "shape": tuple(bank_fp16.shape),
        "size_bytes": size_bytes,
        "stats": sorted(k for k in payload if k != "memory_bank"),
    }


def extract_bank_from_onnx(onnx_path: Path, output_path: Path) -> dict[str, Any]:
    """Extract model.memory_bank from an exported PatchCore .onnx file to float16 .npz."""
    import onnx
    from onnx import numpy_helper

    onnx_path = Path(onnx_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(onnx_path))
    bank_arr: np.ndarray | None = None
    for init in model.graph.initializer:
        if init.name == "model.memory_bank" or init.name.endswith("memory_bank"):
            bank_arr = numpy_helper.to_array(init)
            break
    if bank_arr is None:
        raise KeyError(f"memory_bank initializer not found in {onnx_path}")

    bank_fp16 = bank_arr.astype(np.float16)
    np.savez(output_path, memory_bank=bank_fp16)
    size_bytes = output_path.stat().st_size
    return {
        "pattern_id": output_path.stem,
        "ckpt_path": onnx_path,
        "output_path": output_path,
        "shape": tuple(bank_fp16.shape),
        "size_bytes": size_bytes,
        "stats": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PatchCore memory banks from .ckpt files to .npz.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt-dir", type=Path, help="Root folder containing nested pattern .ckpt files.")
    group.add_argument("--ckpt", type=Path, help="Single .ckpt file to extract.")
    parser.add_argument("--pattern", type=str, default=None, help="Pattern ID when using --ckpt.")
    parser.add_argument("--output-dir", type=Path, default=Path("models/banks"), help="Output directory for .npz banks.")
    args = parser.parse_args()

    if args.ckpt is not None:
        pattern_id = _canonicalize_pattern_id(args.pattern or args.ckpt.stem)
        targets = {pattern_id: args.ckpt}
    else:
        targets = discover_pattern_ckpts(args.ckpt_dir)

    if not targets:
        print("No .ckpt files found.")
        return

    for pattern_id, ckpt_path in sorted(targets.items()):
        out_path = args.output_dir / f"{pattern_id}.npz"
        try:
            if ckpt_path.suffix.lower() == ".onnx":
                info = extract_bank_from_onnx(ckpt_path, out_path)
            else:
                info = extract_bank_from_ckpt(ckpt_path, out_path)
            size_kb = info["size_bytes"] / 1024.0
            print(f"{pattern_id}: shape={info['shape']}, size={size_kb:.1f} KB, stats={info['stats']}")
        except Exception as exc:
            print(f"{pattern_id}: FAILED ({exc})")


if __name__ == "__main__":
    main()
