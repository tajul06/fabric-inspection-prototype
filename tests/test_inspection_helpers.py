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


def test_parse_inspection_request_accepts_optional_profile_id(app):
    """parse_inspection_request should parse optional profile_id and default to None."""
    from app.routes.inspection_helpers import parse_inspection_request
    from werkzeug.test import EnvironBuilder

    builder = EnvironBuilder(method="POST", data={"profile_id": "7"})
    with app.request_context(builder.get_environ()):
        from flask import request as flask_request

        parsed = parse_inspection_request(flask_request)
        assert parsed.profile_id == 7

    builder_empty = EnvironBuilder(method="POST", data={})
    with app.request_context(builder_empty.get_environ()):
        from flask import request as flask_request

        parsed_empty = parse_inspection_request(flask_request)
        assert parsed_empty.profile_id is None


def test_execute_inspection_array_image_threshold_override_and_default(app, tmp_path):
    """FabricProfile.image_threshold should override default is_defect decision without altering four_point_score."""
    from app.models import FabricProfile, db
    from app.routes.inspection_helpers import execute_inspection_array

    class FakeManager:
        def inspect(self, original_bgr, preprocessed_bgr, **kwargs):
            amap = np.zeros((64, 64), dtype=np.float32)
            amap[16:32, 16:32] = 0.70
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.95,
                "pattern_type": "plain",
                "pattern_confidence": 0.90,
                "anomaly_route": "woven_plain",
                "anomaly_score": 0.65,
                "anomaly_map": amap,
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "hole_or_tear",
                "anomaly_confidence": 0.80,
                "top_predictions": [("hole_or_tear", 0.80)],
            }

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    with app.app_context():
        with app.test_request_context():
            default_res = execute_inspection_array(
                frame,
                FakeManager(),
                processed_dir=tmp_path,
            )
            assert np.isclose(default_res["image_threshold"], 0.50)
            assert default_res["is_defect"] is True

            profile = FabricProfile(
                name="woven_strict",
                image_threshold=0.80,
                pixel_threshold=0.60,
                min_component_area=0.0,
            )
            db.session.add(profile)
            db.session.commit()

            profile_res = execute_inspection_array(
                frame,
                FakeManager(),
                processed_dir=tmp_path,
                profile_id=profile.id,
            )
            assert np.isclose(profile_res["image_threshold"], 0.80)
            assert profile_res["is_defect"] is False
            assert profile_res["four_point_score"] == default_res["four_point_score"]
            assert profile_res["decision"] == default_res["decision"]


def test_per_box_protonet_classification_attaches_class_and_detected_classes(app, tmp_path):
    from app.routes.inspection_helpers import execute_inspection_array

    class FakeProtoClassifier:
        def predict_topk(self, crop_bgr, k=1):
            # Left box has mean ~50 -> Hole; right box has mean ~200 -> Stain
            mean_val = float(crop_bgr.mean())
            if mean_val < 120.0:
                return [("Hole", 0.99)]
            return [("Stain", 0.88)]

    class FakeManager:
        def __init__(self):
            self.woven_proto_classifier = FakeProtoClassifier()
            self.knitted_proto_classifier = None

        def preprocess(self, image_bgr):
            return image_bgr

        def inspect(self, original_bgr, preprocessed_bgr, **kwargs):
            from app.interfaces import InspectionOutput

            amap = np.zeros((100, 100), dtype=np.float32)
            amap[10:25, 10:25] = 0.90  # left box
            amap[10:25, 65:80] = 0.90  # right box
            return InspectionOutput(
                fabric_type="woven",
                fabric_confidence=0.95,
                pattern_type="plain",
                pattern_confidence=0.90,
                anomaly_route="woven_plain",
                anomaly_score=0.90,
                anomaly_map=amap,
                heatmap=np.zeros((100, 100, 3), dtype=np.uint8),
                anomaly_class="Hole",
                anomaly_confidence=0.70,
                top_predictions=[("Hole", 0.70)],
            )

        def classify_defect_boxes(self, image_bgr, defects, fabric_type="woven", pad_ratio=0.18):
            from app.ml_models import MLModelManager

            return MLModelManager.classify_defect_boxes(self, image_bgr, defects, fabric_type=fabric_type, pad_ratio=pad_ratio)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[5:30, 5:30] = 50
    frame[5:30, 60:85] = 200

    with app.app_context():
        with app.test_request_context("/"):
            res = execute_inspection_array(frame, FakeManager(), processed_dir=tmp_path)
            assert len(res["defects"]) == 2
            classes = {d["defect_class"]: d["confidence"] for d in res["defects"]}
            assert np.isclose(classes["Hole"], 0.99)
            assert np.isclose(classes["Stain"], 0.88)
            assert set(res["detected_classes"]) == {"Hole", "Stain"}
            assert res["anomaly_class"] == "Hole"
            assert np.isclose(res["anomaly_confidence"], 0.99)


def test_builtin_profile_presets_apply_exact_thresholds(app, tmp_path):
    from app.routes.inspection_helpers import execute_inspection_array

    class FakeManager:
        def preprocess(self, image_bgr):
            return image_bgr

        def inspect(self, original_bgr, preprocessed_bgr, **kwargs):
            # Score=0.52 (defect under strict=0.40 and balanced=0.50, clean under lenient=0.65)
            # Map peak=0.60 (component under strict=0.45 and balanced=0.55, clean under lenient=0.70)
            amap = np.zeros((100, 100), dtype=np.float32)
            amap[20:30, 20:30] = 0.60
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.95,
                "pattern_type": "plain",
                "pattern_confidence": 0.90,
                "anomaly_route": "woven_plain",
                "anomaly_score": 0.52,
                "anomaly_map": amap,
                "heatmap": np.zeros((100, 100, 3), dtype=np.uint8),
                "anomaly_class": "Hole",
                "anomaly_confidence": 0.85,
                "top_predictions": [("Hole", 0.85)],
            }

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    with app.app_context():
        with app.test_request_context("/"):
            # No profile chosen -> Default Balanced (0.50 / 0.55)
            default_res = execute_inspection_array(frame, FakeManager(), processed_dir=tmp_path)
            assert np.isclose(default_res["image_threshold"], 0.50)
            assert default_res["is_defect"] is True
            assert default_res["four_point_score"] > 0

            # Explicit balanced preset (0.50 / 0.55)
            bal_res = execute_inspection_array(
                frame, FakeManager(), processed_dir=tmp_path, profile_preset="balanced"
            )
            assert np.isclose(bal_res["image_threshold"], 0.50)
            assert bal_res["is_defect"] is True
            assert bal_res["four_point_score"] > 0

            # Strict preset (0.40 / 0.45)
            strict_res = execute_inspection_array(
                frame, FakeManager(), processed_dir=tmp_path, profile_preset="strict"
            )
            assert np.isclose(strict_res["image_threshold"], 0.40)
            assert strict_res["is_defect"] is True
            assert strict_res["four_point_score"] > 0

            # Lenient preset (0.65 / 0.70) -> score 0.52 < 0.65 and map 0.60 < 0.70
            lenient_res = execute_inspection_array(
                frame, FakeManager(), processed_dir=tmp_path, profile_preset="lenient"
            )
            assert np.isclose(lenient_res["image_threshold"], 0.65)
            assert lenient_res["is_defect"] is False
            assert lenient_res["four_point_score"] == 0


