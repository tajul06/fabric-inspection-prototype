import cv2
import numpy as np

from scripts.benchmark_latency import (
    compute_percentile_stats,
    format_latency_report,
    run_benchmark,
)


def test_percentile_stats_and_report_verdicts():
    stats = compute_percentile_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert np.isclose(stats["mean"], 40.0)
    assert np.isclose(stats["p50"], 30.0)
    assert stats["p95"] >= 80.0
    assert np.isclose(stats["max"], 100.0)

    timings = {
        "Backbone ONNX Extraction": [50.0, 55.0, 60.0],
        "9-NN Scoring + Map Gen": [20.0, 22.0, 25.0],
        "Hysteresis + 4-Point Scoring": [2.0, 2.5, 3.0],
        "Per-Box ProtoNet Classify": [5.0, 6.0, 7.0],
        "Total Pipeline": [77.0, 85.5, 95.0],
    }
    pass_report = format_latency_report(
        timings,
        cold_bank_ms=120.0,
        warm_bank_ms=0.05,
        stride_budget_ms=1275.0,
        boxes_classified=2,
        pattern_id="woven_plain",
        warmup=1,
        runs=3,
    )
    assert "PASS" in pass_report
    assert "FPS" in pass_report
    assert "woven_plain" in pass_report

    over_report = format_latency_report(
        timings,
        cold_bank_ms=120.0,
        warm_bank_ms=0.05,
        stride_budget_ms=50.0,
        boxes_classified=2,
        pattern_id="woven_plain",
        warmup=1,
        runs=3,
    )
    assert "OVER BUDGET" in over_report


def test_run_benchmark_with_mocked_runner(tmp_path, monkeypatch):
    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))

    class FakeRunner:
        def __init__(self, backbone_onnx, banks_dir):
            self.backbone_onnx = backbone_onnx
            self.banks_dir = banks_dir

        def load_bank(self, pattern_id):
            return {"memory_bank": np.zeros((4, 1536), dtype=np.float32), "stats": {}}

        def extract_patches(self, image_bgr):
            return np.zeros((1024, 1536), dtype=np.float32)

        def predict(self, image_bgr, pattern_id=None):
            amap = np.zeros((256, 256), dtype=np.float32)
            amap[40:60, 40:60] = 0.90
            return 0.90, amap

    class FakeManager:
        def __init__(self, model_dir):
            pass

        def classify_defect_boxes(self, image_bgr, defects, fabric_type="woven"):
            for d in defects:
                d["defect_class"] = "Hole"
                d["confidence"] = 0.95
            return defects

    monkeypatch.setattr("scripts.benchmark_latency.SharedPatchCoreRunner", FakeRunner)
    monkeypatch.setattr("app.ml_models.MLModelManager", FakeManager)

    res = run_benchmark(
        image_path=img_path,
        pattern_id="woven_plain",
        warmup=1,
        runs=3,
        stride_budget_ms=1275.0,
    )
    assert res["boxes_classified"] == 1
    assert "Total Pipeline" in res["stage_timings"]
    assert "PASS" in res["report"]
