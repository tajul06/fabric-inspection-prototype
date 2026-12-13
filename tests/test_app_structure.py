"""
Phase 0: Foundation Tests - App Structure Validation

These tests validate the Flask app, routes, and utilities work correctly
WITHOUT requiring ML models. This allows testing the refactoring infrastructure
even when ML dependencies have version conflicts.
"""
import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from flask import url_for

from app import create_app
from app.config import Config
from app.models import InspectionRecord, db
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


class TestAppStructure:
    """Test Flask app initialization and configuration"""

    def test_app_creation(self, app):
        """Test that Flask app initializes correctly"""
        assert app is not None
        assert app.config["TESTING"] is True
        assert "SQLALCHEMY_DATABASE_URI" in app.config

    def test_database_initialization(self, app):
        """Test that database models are initialized"""
        with app.app_context():
            # Database should be initialized
            assert db.engine is not None

            # Tables should exist
            inspector = db.inspect(db.engine)
            tables = inspector.get_table_names()
            assert "inspection_records" in tables
            assert "fabric_profiles" in tables
            assert "adaptation_runs" in tables

    def test_blueprints_registered(self, app):
        """Test that all blueprints are registered"""
        blueprint_names = [bp.name for bp in app.blueprints.values()]
        assert "main" in blueprint_names
        # adapt and profiles blueprints should also be registered


class TestRoutes:
    """Test Flask routes without ML inference"""

    def test_health_endpoint(self, client):
        """Test lightweight health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.get_json() == {"status": "ok"}

    def test_inspection_page_loads(self, client):
        """Test that inspection page loads without errors"""
        response = client.get("/")
        assert response.status_code == 200
        assert b"inspection" in response.data.lower() or b"fabric" in response.data.lower()

    def test_inspection_requires_image(self, client):
        """Test that POST without image shows error"""
        response = client.post("/", data={})
        # Should redirect or show form again (not 500 error)
        assert response.status_code in [200, 302, 400]


class TestImageUtils:
    """Test image utility functions"""

    def test_allowed_file_validation(self):
        """Test file extension validation"""
        allowed = {"png", "jpg", "jpeg"}

        assert allowed_file("image.png", allowed) is True
        assert allowed_file("image.jpg", allowed) is True
        assert allowed_file("image.JPEG", allowed) is True
        assert allowed_file("image.txt", allowed) is False
        assert allowed_file("noextension", allowed) is False

    def test_clahe_preprocessing(self, synthetic_knitted_image):
        """Test CLAHE preprocessing"""
        original = synthetic_knitted_image
        preprocessed = apply_clahe_only(original)

        # Same shape
        assert preprocessed.shape == original.shape

        # Same dtype
        assert preprocessed.dtype == np.uint8

        # Should modify the image
        assert not np.array_equal(preprocessed, original)

    def test_normalize_map(self):
        """Test anomaly map normalization"""
        # Create test anomaly map
        anomaly_map = np.array([[0, 50], [100, 255]], dtype=np.float32)

        normalized = normalize_map(anomaly_map)

        # Should be in [0, 1] range
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

        # Min should map to 0, max to 1
        assert normalized.min() == 0.0
        assert normalized.max() == 1.0

    def test_build_heatmap(self):
        """Test heatmap generation"""
        anomaly_map = np.random.rand(100, 100).astype(np.float32)

        heatmap = build_heatmap(anomaly_map)

        # Should be BGR image
        assert heatmap.shape == (100, 100, 3)
        assert heatmap.dtype == np.uint8

    def test_build_anomaly_mask(self):
        """Test anomaly mask generation"""
        # Create anomaly map with clear high/low regions
        anomaly_map = np.zeros((100, 100), dtype=np.float32)
        anomaly_map[40:60, 40:60] = 1.0  # High anomaly region

        mask = build_anomaly_mask(anomaly_map, threshold=0.5)

        # Should be uint8
        assert mask.dtype == np.uint8

        # High region should be white (255)
        assert mask[50, 50] == 255

        # Low region should be black (0)
        assert mask[10, 10] == 0

    def test_blend_heatmap_on_original(self, synthetic_knitted_image):
        """Test heatmap blending"""
        original = synthetic_knitted_image
        h, w = original.shape[:2]

        # Create simple heatmap
        heatmap = np.full((h, w, 3), 255, dtype=np.uint8)  # Red

        # Blend with 50% alpha
        blended = blend_heatmap_on_original(original, heatmap, alpha=0.5)

        # Should be same shape
        assert blended.shape == original.shape

        # Should be uint8
        assert blended.dtype == np.uint8

        # Should be different from original
        assert not np.array_equal(blended, original)

    def test_compute_four_point_score(self):
        """Test four-point defect scoring"""
        # Create anomaly map with defects
        anomaly_map = np.zeros((200, 200), dtype=np.float32)

        # Add small defect (should be minor)
        anomaly_map[50:55, 50:55] = 0.8

        # Add larger defect (should be moderate/major)
        anomaly_map[100:120, 100:120] = 0.9

        points, decision, defects = compute_four_point_score(
            anomaly_map,
            fabric_width_cm=10.0,
            fabric_height_cm=10.0
        )

        # Should detect defects
        assert len(defects) > 0

        # Should have points
        assert points > 0

        # Should have decision
        assert decision in ["PASS", "HOLD", "REJECT"]

        # Defects should have required fields
        for defect in defects:
            assert "bbox" in defect
            assert "area" in defect
            assert "severity" in defect
            assert "points" in defect

    def test_draw_defect_bounding_boxes(self, synthetic_knitted_image):
        """Test defect bounding box drawing"""
        image = synthetic_knitted_image

        defects = [
            {
                "bbox": [50, 50, 100, 100],
                "severity": "major",
                "points": 3
            }
        ]

        result = draw_defect_bounding_boxes(image, defects)

        # Should be same shape
        assert result.shape == image.shape

        # Should be modified
        assert not np.array_equal(result, image)


class TestDatabaseModels:
    """Test database models"""

    def test_create_inspection_record(self, app):
        """Test creating inspection record"""
        with app.app_context():
            record = InspectionRecord(
                source_filename="test.png",
                result_id="test123",
                fabric_type="knitted",
                fabric_confidence=0.95,
                anomaly_score=0.15,
                anomaly_class="normal",
                anomaly_confidence=0.88,
                four_point_score=2,
                decision="Accept"
            )

            db.session.add(record)
            db.session.commit()

            # Should be retrievable
            retrieved = InspectionRecord.query.filter_by(result_id="test123").first()
            assert retrieved is not None
            assert retrieved.fabric_type == "knitted"
            assert retrieved.decision == "Accept"


class TestPerformance:
    """Performance baseline tests"""

    @pytest.mark.slow
    def test_clahe_performance_benchmark(self, synthetic_knitted_image):
        """Benchmark CLAHE preprocessing performance"""
        import time

        image = synthetic_knitted_image
        durations = []

        for _ in range(50):
            start = time.perf_counter()
            apply_clahe_only(image)
            durations.append((time.perf_counter() - start) * 1000)

        avg = sum(durations) / len(durations)
        print(f"\nCLAHE Performance: {avg:.2f}ms avg")

        # Should be reasonably fast
        assert avg < 100, f"CLAHE too slow: {avg:.2f}ms"
