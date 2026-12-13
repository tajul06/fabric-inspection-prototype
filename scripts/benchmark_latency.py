"""Benchmark end-to-end and per-stage PatchCore + ProtoNet inference latency."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.onnx_runner import SharedPatchCoreRunner
from app.utils import compute_four_point_score


def compute_percentile_stats(samples_ms: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95, and max (in ms) for a list of timing samples."""
    if not samples_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def format_latency_report(
    stage_timings: dict[str, list[float]],
    *,
    cold_bank_ms: float,
    warm_bank_ms: float,
    stride_budget_ms: float,
    boxes_classified: int,
    pattern_id: str,
    warmup: int,
    runs: int,
) -> str:
    """Format a human-readable stage-by-stage latency summary table and verdict."""
    lines = [
        f"Latency Benchmark (pattern={pattern_id}, warmup={warmup}, runs={runs}, boxes/frame={boxes_classified})",
        f"Bank Load: cold={cold_bank_ms:.2f} ms | warm={warm_bank_ms:.2f} ms",
        "-" * 74,
        f"{'Stage':<34} {'mean':>8} {'p50':>8} {'p95':>8} {'max':>8}",
        "-" * 74,
    ]
    total_stats: dict[str, float] | None = None
    for stage_name, samples in stage_timings.items():
        stats = compute_percentile_stats(samples)
        if stage_name == "Total Pipeline":
            total_stats = stats
        lines.append(
            f"{stage_name:<34} {stats['mean']:>8.2f} {stats['p50']:>8.2f} {stats['p95']:>8.2f} {stats['max']:>8.2f}"
        )
    lines.append("-" * 74)

    if total_stats is None:
        total_stats = compute_percentile_stats(stage_timings.get("Total Pipeline", []))
    fps = (1000.0 / total_stats["mean"]) if total_stats["mean"] > 0.0 else 0.0
    verdict = "PASS" if total_stats["p95"] <= stride_budget_ms else "OVER BUDGET"
    lines.append(
        f"Throughput: {fps:.2f} FPS | Total p95={total_stats['p95']:.2f} ms vs budget={stride_budget_ms:.2f} ms -> {verdict}"
    )
    return "\n".join(lines)


def _post_http_inspect(url: str, image_path: Path) -> float:
    import httpx

    raw_bytes = image_path.read_bytes()
    t0 = time.perf_counter()
    resp = httpx.post(
        url,
        files={"image": (image_path.name, raw_bytes, "image/jpeg")},
        timeout=30.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    return elapsed_ms


_VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _load_benchmark_images(image_path: Path) -> list[tuple[Path, np.ndarray]]:
    image_path = Path(image_path)
    if image_path.is_dir():
        paths = sorted(
            p for p in image_path.rglob("*") if p.is_file() and p.suffix.lower() in _VALID_SUFFIXES
        )
        if not paths:
            raise ValueError(f"No valid images found in directory: {image_path}")
    else:
        paths = [image_path]

    loaded: list[tuple[Path, np.ndarray]] = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is not None:
            loaded.append((p, bgr))
    if not loaded:
        raise ValueError(f"Could not decode any images from: {image_path}")
    return loaded


def run_benchmark(
    *,
    image_path: Path,
    pattern_id: str = "knitted_plain",
    warmup: int = 5,
    runs: int = 30,
    stride_budget_ms: float = 1275.0,
    url: str | None = None,
    backbone_onnx: Path = Path("models/onnx/patchcore_backbone_wrn50.onnx"),
    banks_dir: Path = Path("models/banks"),
    model_dir: Path = Path("models"),
) -> dict[str, Any]:
    """Run cold/warm bank load and stage-by-stage timing benchmark."""
    images = _load_benchmark_images(image_path)

    runner = SharedPatchCoreRunner(backbone_onnx=backbone_onnx, banks_dir=banks_dir)
    fabric_type = "knitted" if pattern_id.startswith(("knitted_", "knitten_", "knit_")) else "woven"

    proto_manager: Any = None
    try:
        from app.ml_models import MLModelManager

        proto_manager = MLModelManager(model_dir=model_dir)
    except Exception:
        proto_manager = None

    t0 = time.perf_counter()
    runner.load_bank(pattern_id)
    cold_bank_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    runner.load_bank(pattern_id)
    warm_bank_ms = (time.perf_counter() - t0) * 1000.0

    def _run_once(img_bgr: np.ndarray) -> tuple[float, float, float, float, float, int]:
        t_ext = time.perf_counter()
        runner.extract_patches(img_bgr)
        extract_ms = (time.perf_counter() - t_ext) * 1000.0

        t_pred = time.perf_counter()
        _, anomaly_map = runner.predict(img_bgr, pattern_id=pattern_id)
        predict_ms = (time.perf_counter() - t_pred) * 1000.0
        scoring_ms = max(0.0, predict_ms - extract_ms)

        t_fp = time.perf_counter()
        _, _, defects = compute_four_point_score(anomaly_map, mask_threshold=0.55, min_component_area=0.001)
        four_point_ms = (time.perf_counter() - t_fp) * 1000.0

        t_proto = time.perf_counter()
        if proto_manager is not None and defects:
            proto_manager.classify_defect_boxes(img_bgr, defects, fabric_type=fabric_type)
        proto_ms = (time.perf_counter() - t_proto) * 1000.0

        total_ms = extract_ms + scoring_ms + four_point_ms + proto_ms
        return extract_ms, scoring_ms, four_point_ms, proto_ms, total_ms, len(defects)

    for i in range(max(0, warmup)):
        cur_path, cur_bgr = images[i % len(images)]
        _run_once(cur_bgr)
        if url:
            _post_http_inspect(url, cur_path)

    extract_times: list[float] = []
    scoring_times: list[float] = []
    four_point_times: list[float] = []
    proto_times: list[float] = []
    total_times: list[float] = []
    http_times: list[float] = []
    last_boxes = 0

    for i in range(max(1, runs)):
        cur_path, cur_bgr = images[i % len(images)]
        ext_ms, scr_ms, fp_ms, prt_ms, tot_ms, n_boxes = _run_once(cur_bgr)
        extract_times.append(ext_ms)
        scoring_times.append(scr_ms)
        four_point_times.append(fp_ms)
        proto_times.append(prt_ms)
        total_times.append(tot_ms)
        last_boxes = n_boxes
        if url:
            http_times.append(_post_http_inspect(url, cur_path))

    stage_timings: dict[str, list[float]] = {
        "Backbone ONNX Extraction": extract_times,
        "9-NN Scoring + Map Gen": scoring_times,
        "Hysteresis + 4-Point Scoring": four_point_times,
        "Per-Box ProtoNet Classify": proto_times,
        "Total Pipeline": total_times,
    }
    if url:
        stage_timings["HTTP /inspect Round-Trip"] = http_times

    report = format_latency_report(
        stage_timings,
        cold_bank_ms=cold_bank_ms,
        warm_bank_ms=warm_bank_ms,
        stride_budget_ms=stride_budget_ms,
        boxes_classified=last_boxes,
        pattern_id=pattern_id,
        warmup=warmup,
        runs=runs,
    )
    return {
        "cold_bank_ms": cold_bank_ms,
        "warm_bank_ms": warm_bank_ms,
        "boxes_classified": last_boxes,
        "stage_timings": stage_timings,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PatchCore + ProtoNet inference latency.")
    parser.add_argument("--image", type=Path, required=True, help="Test fabric image path.")
    parser.add_argument("--pattern", type=str, default="knitted_plain", help="Pattern bank ID to benchmark.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations.")
    parser.add_argument("--runs", type=int, default=30, help="Measured iterations.")
    parser.add_argument("--stride-budget-ms", type=float, default=1275.0, help="Target stride budget in ms.")
    parser.add_argument("--url", type=str, default=None, help="Optional live HTTP endpoint (e.g. http://127.0.0.1:5000/inspect).")
    parser.add_argument("--backbone", type=Path, default=Path("models/onnx/patchcore_backbone_wrn50.onnx"))
    parser.add_argument("--banks-dir", type=Path, default=Path("models/banks"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    result = run_benchmark(
        image_path=args.image,
        pattern_id=args.pattern,
        warmup=args.warmup,
        runs=args.runs,
        stride_budget_ms=args.stride_budget_ms,
        url=args.url,
        backbone_onnx=args.backbone,
        banks_dir=args.banks_dir,
        model_dir=args.model_dir,
    )
    print(result["report"])


if __name__ == "__main__":
    main()
