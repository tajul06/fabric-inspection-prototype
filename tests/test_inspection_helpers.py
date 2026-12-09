"""Tests for inspection route helpers extracted from main.py."""

import pytest
import numpy as np
from pathlib import Path
from io import BytesIO
from werkzeug.datastructures import FileStorage


def test_parse_inspection_request_imports():
    """Verify inspection_helpers module exists."""
    try:
        from app.routes.inspection_helpers import parse_inspection_request, process_inspection_result
        assert True
    except ImportError:
        pytest.fail("inspection_helpers module should exist")


def test_parse_inspection_request_extracts_form_data(app):
    """parse_inspection_request should extract and validate form parameters."""
    from app.routes.inspection_helpers import parse_inspection_request
    from flask import Request
    from werkzeug.test import EnvironBuilder

    with app.test_request_context():
        # Create mock request with form data
        builder = EnvironBuilder(
            method='POST',
            data={
                'measurement_mode': 'manual_area',
                'pattern_mode': 'auto',
                'fabric_override': 'knitted',
                'fabric_width_cm': '100',
                'fabric_height_cm': '50',
            }
        )
        env = builder.get_environ()

        with app.request_context(env):
            from flask import request as flask_request
            parsed = parse_inspection_request(flask_request)

            assert parsed.measurement_mode == 'manual_area'
            assert parsed.pattern_mode == 'auto'
            assert parsed.fabric_override == 'knitted'
            assert parsed.fabric_width_cm == 100.0
            assert parsed.fabric_height_cm == 50.0


def test_process_inspection_result_generates_outputs(app):
    """process_inspection_result should create mask, bbox visualization, save files."""
    from app.routes.inspection_helpers import process_inspection_result
    import tempfile

    with app.app_context():
        inference = {
            "fabric_type": "knitted",
            "pattern_type": "plain",
            "anomaly_score": 0.65,
            "anomaly_map": np.random.rand(512, 512).astype(np.float32),
            "heatmap": np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8),
            "anomaly_class": "hole_or_tear",
            "anomaly_confidence": 0.75,
        }
        test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = process_inspection_result(
                inference=inference,
                original_bgr=test_image,
                preprocessed_bgr=test_image,
                result_id="test-uuid",
                output_dir=Path(tmpdir),
                fabric_width_cm=100.0,
                fabric_height_cm=50.0,
            )

            assert "original_path" in result
            assert "preprocessed_path" in result
            assert "heatmap_path" in result
            assert "bbox_path" in result
            assert "blended_path" in result
            assert "four_point_score" in result
            assert "decision" in result
            assert "defects" in result


def test_inspection_repository_save(app):
    """InspectionRepository should save inspection records to database."""
    from app.repositories.inspection_repository import InspectionRepository
    from app.models import InspectionRecord

    with app.app_context():
        repo = InspectionRepository()

        record = InspectionRecord(
            source_filename="test.png",
            result_id="test-123",
            fabric_type="knitted",
            fabric_confidence=0.95,
            anomaly_score=0.15,
            anomaly_class="normal",
            anomaly_confidence=0.85,
            four_point_score=0.12,
            decision="PASS",
        )

        repo.save(record)

        # Verify saved
        retrieved = InspectionRecord.query.filter_by(result_id="test-123").first()
        assert retrieved is not None
        assert retrieved.fabric_type == "knitted"
        assert retrieved.decision == "PASS"


def test_inspection_repository_find_recent(app):
    """InspectionRepository should retrieve recent inspection records."""
    from app.repositories.inspection_repository import InspectionRepository
    from app.models import InspectionRecord

    with app.app_context():
        repo = InspectionRepository()

        # Create multiple records
        for i in range(3):
            record = InspectionRecord(
                source_filename=f"test{i}.png",
                result_id=f"test-{i}",
                fabric_type="knitted",
                fabric_confidence=0.9,
                anomaly_score=0.1,
                anomaly_class="normal",
                anomaly_confidence=0.8,
                four_point_score=0.1,
                decision="PASS",
            )
            repo.save(record)

        # Retrieve recent
        recent = repo.find_recent(limit=2)
        assert len(recent) == 2
        # Most recent first
        assert recent[0].result_id == "test-2"
        assert recent[1].result_id == "test-1"
