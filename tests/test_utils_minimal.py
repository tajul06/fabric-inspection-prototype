"""
Phase 0: Minimal Foundation Tests

Tests that run WITHOUT requiring ML dependencies (torch, anomalib).
These validate the basic utilities and image processing functions.
"""
import numpy as np
import pytest

# Import only utilities - no ML models or Flask app
from app.utils import (
    allowed_file,
    apply_clahe_only,
    blend_heatmap_on_original,
    build_anomaly_mask,
    build_heatmap,
    compute_four_point_score,
    draw_defect_bounding_boxes,
    normalize_map,
)


def create_synthetic_fabric_image(size=512, pattern_type="knitted"):
    """Generate synthetic fabric image for testing"""
    import cv2

    image = np.zeros((size, size, 3), dtype=np.uint8)

    if pattern_type == "knitted":
        # Horizontal ridges
        for y in range(0, size, 8):
            cv2.line(image, (0, y), (size, y), (180, 180, 180), 2)
    else:  # woven
        # Crosshatch pattern
        for i in range(0, size, 4):
            cv2.line(image, (i, 0), (i, size), (170, 170, 170), 1)
            cv2.line(image, (0, i), (size, i), (170, 170, 170), 1)

    # Add noise
    noise = np.random.randint(0, 30, (size, size, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    image = cv2.addWeighted(image, 0.7, np.full_like(image, 150), 0.3, 0)

    return image


class TestFileValidation:
    """Test file validation utilities"""

    def test_allowed_file_accepts_valid_extensions(self):
        """Test that allowed_file accepts valid image extensions"""
        allowed = {"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"}

        assert allowed_file("test.png", allowed) is True
        assert allowed_file("test.jpg", allowed) is True
        assert allowed_file("test.JPEG", allowed) is True
        assert allowed_file("test.bmp", allowed) is True
        assert allowed_file("test.webp", allowed) is True

    def test_allowed_file_rejects_invalid_extensions(self):
        """Test that allowed_file rejects non-image files"""
        allowed = {"png", "jpg", "jpeg"}

        assert allowed_file("test.txt", allowed) is False
        assert allowed_file("test.pdf", allowed) is False
        assert allowed_file("test.exe", allowed) is False
        assert allowed_file("noextension", allowed) is False
        assert allowed_file("", allowed) is False


class TestImagePreprocessing:
    """Test image preprocessing functions"""

    def test_clahe_preprocessing_maintains_shape(self):
        """Test that CLAHE maintains image shape"""
        image = create_synthetic_fabric_image()
        preprocessed = apply_clahe_only(image)

        assert preprocessed.shape == image.shape

    def test_clahe_preprocessing_maintains_dtype(self):
        """Test that CLAHE maintains uint8 dtype"""
        image = create_synthetic_fabric_image()
        preprocessed = apply_clahe_only(image)

        assert preprocessed.dtype == np.uint8

    def test_clahe_preprocessing_modifies_image(self):
        """Test that CLAHE actually modifies the image"""
        image = create_synthetic_fabric_image()
        preprocessed = apply_clahe_only(image)

        # Should not be identical
        assert not np.array_equal(preprocessed, image)

    def test_clahe_with_different_sizes(self):
        """Test CLAHE works with various image sizes"""
        sizes = [(256, 256), (512, 512), (1024, 768), (640, 480)]

        for width, height in sizes:
            image = np.random.randint(100, 200, (height, width, 3), dtype=np.uint8)
            preprocessed = apply_clahe_only(image)

            assert preprocessed.shape == (height, width, 3)
            assert preprocessed.dtype == np.uint8


class TestAnomalyMapProcessing:
    """Test anomaly map normalization and visualization"""

    def test_normalize_map_range(self):
        """Test that normalize_map produces [0, 1] output"""
        anomaly_map = np.array([[0, 50], [100, 255]], dtype=np.float32)
        normalized = normalize_map(anomaly_map)

        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

    def test_normalize_map_endpoints(self):
        """Test that normalize_map maps min to 0 and max to 1"""
        anomaly_map = np.array([[10, 20], [30, 40]], dtype=np.float32)
        normalized = normalize_map(anomaly_map)

        assert normalized.min() == 0.0
        assert normalized.max() == 1.0

    def test_normalize_map_constant(self):
        """Test normalize_map with constant input"""
        anomaly_map = np.full((10, 10), 42.0, dtype=np.float32)
        normalized = normalize_map(anomaly_map)

        # Should return zeros for constant input
        assert np.allclose(normalized, 0.0)

    def test_build_heatmap_shape(self):
        """Test that heatmap has correct shape"""
        anomaly_map = np.random.rand(100, 100).astype(np.float32)
        heatmap = build_heatmap(anomaly_map)

        assert heatmap.shape == (100, 100, 3)
        assert heatmap.dtype == np.uint8

    def test_build_heatmap_different_sizes(self):
        """Test heatmap generation with various sizes"""
        sizes = [(50, 50), (200, 150), (300, 400)]

        for h, w in sizes:
            anomaly_map = np.random.rand(h, w).astype(np.float32)
            heatmap = build_heatmap(anomaly_map)

            assert heatmap.shape == (h, w, 3)


class TestAnomalyMask:
    """Test anomaly mask generation"""

    def test_build_anomaly_mask_dtype(self):
        """Test that mask is uint8"""
        anomaly_map = np.random.rand(100, 100).astype(np.float32)
        mask = build_anomaly_mask(anomaly_map, threshold=0.5)

        assert mask.dtype == np.uint8

    def test_build_anomaly_mask_binary_values(self):
        """Test that mask contains only 0 and 255"""
        anomaly_map = np.random.rand(100, 100).astype(np.float32)
        mask = build_anomaly_mask(anomaly_map, threshold=0.5)

        unique_values = np.unique(mask)
        assert all(v in [0, 255] for v in unique_values)

    def test_build_anomaly_mask_thresholding(self):
        """Test that threshold correctly separates regions"""
        # Create map with clear high/low regions
        anomaly_map = np.zeros((100, 100), dtype=np.float32)
        anomaly_map[40:60, 40:60] = 1.0  # High region

        mask = build_anomaly_mask(anomaly_map, threshold=0.5)

        # High region should be white
        assert mask[50, 50] == 255

        # Low region should be black
        assert mask[10, 10] == 0


class TestHeatmapBlending:
    """Test heatmap blending with original images"""

    def test_blend_maintains_shape(self):
        """Test that blending maintains image shape"""
        original = create_synthetic_fabric_image()
        h, w = original.shape[:2]
        heatmap = np.full((h, w, 3), 128, dtype=np.uint8)

        blended = blend_heatmap_on_original(original, heatmap, alpha=0.5)

        assert blended.shape == original.shape

    def test_blend_maintains_dtype(self):
        """Test that blending produces uint8"""
        original = create_synthetic_fabric_image()
        h, w = original.shape[:2]
        heatmap = np.full((h, w, 3), 128, dtype=np.uint8)

        blended = blend_heatmap_on_original(original, heatmap, alpha=0.5)

        assert blended.dtype == np.uint8

    def test_blend_modifies_image(self):
        """Test that blending actually changes the image"""
        original = create_synthetic_fabric_image()
        h, w = original.shape[:2]
        heatmap = np.full((h, w, 3), 255, dtype=np.uint8)  # Bright red

        blended = blend_heatmap_on_original(original, heatmap, alpha=0.5)

        assert not np.array_equal(blended, original)

    def test_blend_alpha_extremes(self):
        """Test blending with alpha=0 and alpha=1"""
        original = create_synthetic_fabric_image()
        h, w = original.shape[:2]
        heatmap = np.full((h, w, 3), 0, dtype=np.uint8)

        # Alpha=0 should return original
        blended_zero = blend_heatmap_on_original(original, heatmap, alpha=0.0)
        assert np.array_equal(blended_zero, original)

        # Alpha=1 should be heavily influenced by heatmap
        blended_one = blend_heatmap_on_original(original, heatmap, alpha=1.0)
        assert not np.array_equal(blended_one, original)


class TestDefectAnalysis:
    """Test defect detection and scoring"""

    def test_compute_four_point_score_structure(self):
        """Test that four-point scoring returns correct structure"""
        anomaly_map = np.zeros((200, 200), dtype=np.float32)
        anomaly_map[50:70, 50:70] = 0.9  # Add a defect

        points, decision, defects = compute_four_point_score(anomaly_map)

        # Should return integers for points
        assert isinstance(points, int)

        # Decision should be valid
        assert decision in ["Accept", "Hold", "Reject"]

        # Defects should be a list
        assert isinstance(defects, list)

    def test_compute_four_point_score_detects_defects(self):
        """Test that defects are detected"""
        anomaly_map = np.zeros((200, 200), dtype=np.float32)

        # Add two defects
        anomaly_map[50:60, 50:60] = 0.8
        anomaly_map[100:130, 100:130] = 0.9

        points, decision, defects = compute_four_point_score(anomaly_map)

        # Should detect at least one defect
        assert len(defects) > 0

        # Should have points
        assert points > 0

    def test_compute_four_point_score_defect_fields(self):
        """Test that defects contain required fields"""
        anomaly_map = np.zeros((200, 200), dtype=np.float32)
        anomaly_map[50:70, 50:70] = 0.9

        points, decision, defects = compute_four_point_score(anomaly_map)

        for defect in defects:
            assert "bbox" in defect
            assert "area" in defect
            assert "severity" in defect
            assert "points" in defect
            assert "score" in defect

    def test_draw_defect_bounding_boxes(self):
        """Test bounding box visualization"""
        image = create_synthetic_fabric_image()

        defects = [
            {
                "bbox": [50, 50, 100, 100],
                "severity": "major",
                "points": 3
            }
        ]

        result = draw_defect_bounding_boxes(image, defects)

        # Should maintain shape
        assert result.shape == image.shape

        # Should be modified
        assert not np.array_equal(result, image)


class TestPerformance:
    """Performance baseline tests"""

    @pytest.mark.slow
    def test_clahe_performance(self):
        """Benchmark CLAHE performance"""
        import time

        image = create_synthetic_fabric_image()
        durations = []

        for _ in range(50):
            start = time.perf_counter()
            apply_clahe_only(image)
            durations.append((time.perf_counter() - start) * 1000)

        avg = sum(durations) / len(durations)
        min_dur = min(durations)
        max_dur = max(durations)

        print(f"\nCLAHE Performance Baseline:")
        print(f"  Average: {avg:.2f}ms")
        print(f"  Min: {min_dur:.2f}ms")
        print(f"  Max: {max_dur:.2f}ms")

        # Should be reasonably fast (adjust based on hardware)
        assert avg < 100, f"CLAHE too slow: {avg:.2f}ms average"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
