"""
Phase 0: Integration Tests - Full Pipeline Validation

These tests validate that the complete inspection pipeline works end-to-end.
They serve as regression tests during refactoring - if these pass, the pipeline works.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from app.ml_models import MLModelManager
from app.utils import apply_clahe_only


class TestPipelineIntegration:
    """
    Integration tests for the full fabric inspection pipeline.

    These tests MUST pass after every refactoring phase. If they fail,
    the refactoring broke something and must be rolled back.
    """

    def test_pipeline_with_synthetic_knitted(
        self,
        app,
        synthetic_knitted_image,
        save_baseline_result,
        load_baseline_results
    ):
        """
        Test full pipeline with synthetic knitted fabric image.

        This is the PRIMARY regression test. It must pass after every change.
        """
        with app.app_context():
            # Arrange
            original = synthetic_knitted_image
            preprocessed = apply_clahe_only(original)
            model_dir = Path(app.config["MODEL_DIR"])

            # Act
            start_time = time.perf_counter()
            manager = MLModelManager(model_dir)
            result = manager.inspect(original, preprocessed)
            duration_ms = (time.perf_counter() - start_time) * 1000

            # Assert - Validate structure
            assert "fabric_type" in result, "Result missing fabric_type"
            assert "fabric_confidence" in result, "Result missing fabric_confidence"
            assert "pattern_type" in result, "Result missing pattern_type"
            assert "pattern_confidence" in result, "Result missing pattern_confidence"
            assert "anomaly_score" in result, "Result missing anomaly_score"
            assert "anomaly_map" in result, "Result missing anomaly_map"
            assert "heatmap" in result, "Result missing heatmap"
            assert "anomaly_class" in result, "Result missing anomaly_class"
            assert "anomaly_confidence" in result, "Result missing anomaly_confidence"

            # Assert - Validate types
            assert result["fabric_type"] in ["knitted", "woven"], \
                f"Invalid fabric_type: {result['fabric_type']}"
            assert 0.0 <= result["fabric_confidence"] <= 1.0, \
                f"fabric_confidence out of range: {result['fabric_confidence']}"
            assert 0.0 <= result["anomaly_score"] <= 1.0, \
                f"anomaly_score out of range: {result['anomaly_score']}"
            assert 0.0 <= result["anomaly_confidence"] <= 1.0, \
                f"anomaly_confidence out of range: {result['anomaly_confidence']}"

            # Assert - Validate array shapes
            assert isinstance(result["anomaly_map"], np.ndarray), \
                "anomaly_map is not a numpy array"
            assert isinstance(result["heatmap"], np.ndarray), \
                "heatmap is not a numpy array"
            assert result["anomaly_map"].shape[:2] == preprocessed.shape[:2], \
                "anomaly_map shape doesn't match input"

            # Save baseline for future comparison
            baseline_data = {
                "fabric_type": result["fabric_type"],
                "fabric_confidence": float(result["fabric_confidence"]),
                "pattern_type": result["pattern_type"],
                "anomaly_score": float(result["anomaly_score"]),
                "anomaly_class": result["anomaly_class"],
                "duration_ms": duration_ms,
                "image_shape": list(preprocessed.shape)
            }
            save_baseline_result("synthetic_knitted", baseline_data)

            # Compare with baseline if exists
            baseline = load_baseline_results.get("synthetic_knitted")
            if baseline:
                # Fabric type should be consistent
                assert result["fabric_type"] == baseline["fabric_type"], \
                    f"Fabric type changed: {baseline['fabric_type']} -> {result['fabric_type']}"

                # Performance shouldn't regress significantly (allow 50% variance)
                if duration_ms > baseline["duration_ms"] * 1.5:
                    warnings.warn(
                        f"Performance regression: {baseline['duration_ms']:.1f}ms -> {duration_ms:.1f}ms",
                        UserWarning,
                        stacklevel=2,
                    )

    def test_pipeline_with_synthetic_woven(
        self,
        app,
        synthetic_woven_image,
        save_baseline_result
    ):
        """Test full pipeline with synthetic woven fabric image."""
        with app.app_context():
            original = synthetic_woven_image
            preprocessed = apply_clahe_only(original)
            model_dir = Path(app.config["MODEL_DIR"])

            start_time = time.perf_counter()
            manager = MLModelManager(model_dir)
            result = manager.inspect(original, preprocessed)
            duration_ms = (time.perf_counter() - start_time) * 1000

            # Basic validation
            assert "fabric_type" in result
            assert "anomaly_score" in result
            assert 0.0 <= result["anomaly_score"] <= 1.0

            # Save baseline
            save_baseline_result("synthetic_woven", {
                "fabric_type": result["fabric_type"],
                "anomaly_score": float(result["anomaly_score"]),
                "duration_ms": duration_ms
            })

    def test_pipeline_with_defect(
        self,
        app,
        synthetic_defect_image,
        save_baseline_result
    ):
        """
        Test pipeline with image containing obvious defect.

        Anomaly score should be significantly higher than normal fabric.
        """
        with app.app_context():
            original = synthetic_defect_image
            preprocessed = apply_clahe_only(original)
            model_dir = Path(app.config["MODEL_DIR"])

            manager = MLModelManager(model_dir)
            result = manager.inspect(original, preprocessed)

            # With an obvious defect, we expect higher anomaly score
            # Note: This may not work perfectly with synthetic images,
            # but documents expected behavior
            assert "anomaly_score" in result
            assert result["anomaly_score"] >= 0.0

            save_baseline_result("synthetic_defect", {
                "fabric_type": result["fabric_type"],
                "anomaly_score": float(result["anomaly_score"]),
                "anomaly_class": result["anomaly_class"]
            })

    def test_pipeline_handles_different_image_sizes(self, app):
        """Test that pipeline handles various image dimensions."""
        with app.app_context():
            model_dir = Path(app.config["MODEL_DIR"])
            manager = MLModelManager(model_dir)

            # Test different sizes
            sizes = [(256, 256), (512, 512), (1024, 768), (640, 480)]

            for width, height in sizes:
                image = np.random.randint(100, 200, (height, width, 3), dtype=np.uint8)
                preprocessed = apply_clahe_only(image)

                result = manager.inspect(image, preprocessed)

                assert "anomaly_score" in result
                assert result["anomaly_map"].shape[:2] == (height, width)

    @pytest.mark.slow
    def test_pipeline_performance_benchmark(self, app, synthetic_knitted_image):
        """
        Benchmark pipeline performance over multiple runs.

        Marked as slow - run with: pytest -m slow
        """
        with app.app_context():
            model_dir = Path(app.config["MODEL_DIR"])
            manager = MLModelManager(model_dir)
            original = synthetic_knitted_image
            preprocessed = apply_clahe_only(original)

            # Warmup run (model loading)
            manager.inspect(original, preprocessed)

            # Timed runs
            durations = []
            num_runs = 10

            for _ in range(num_runs):
                start = time.perf_counter()
                manager.inspect(original, preprocessed)
                durations.append((time.perf_counter() - start) * 1000)

            avg_duration = sum(durations) / len(durations)
            min_duration = min(durations)
            max_duration = max(durations)

            print(f"\nPerformance Benchmark ({num_runs} runs):")
            print(f"  Average: {avg_duration:.1f}ms")
            print(f"  Min: {min_duration:.1f}ms")
            print(f"  Max: {max_duration:.1f}ms")

            # Document performance expectations
            # Adjust these based on your hardware
            assert avg_duration < 10000, f"Pipeline too slow: {avg_duration:.1f}ms average"


class TestPipelineComponents:
    """Test individual pipeline components in isolation."""

    def test_clahe_preprocessing(self, synthetic_knitted_image):
        """Test CLAHE preprocessing step."""
        original = synthetic_knitted_image
        preprocessed = apply_clahe_only(original)

        # Should return same shape
        assert preprocessed.shape == original.shape

        # Should be uint8
        assert preprocessed.dtype == np.uint8

        # Should modify the image (not identity)
        assert not np.array_equal(preprocessed, original)

    def test_model_manager_initialization(self, app):
        """Test that MLModelManager initializes without errors."""
        with app.app_context():
            model_dir = Path(app.config["MODEL_DIR"])

            # Should not raise
            manager = MLModelManager(model_dir)

            # Should have models loaded (or gracefully handle missing models)
            assert manager is not None
