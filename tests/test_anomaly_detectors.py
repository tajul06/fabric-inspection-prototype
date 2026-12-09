"""Tests for standalone anomaly detectors extracted from MLModelManager."""

import pytest
import numpy as np
import torch
from pathlib import Path
from unittest.mock import MagicMock, Mock

from app.ml_models import MLModelManager
from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter

# Deterministic anomaly map for consistent test results
np.random.seed(42)
DETERMINISTIC_ANOMALY_MAP = np.random.rand(512, 512).astype(np.float32)
DETERMINISTIC_SCORE = 0.15


@pytest.fixture
def mock_manager_with_patchcore(monkeypatch):
    """Creates an MLModelManager with mocked PatchCore models."""

    def mock_load_model(*args, **kwargs):
        m = MagicMock(spec=torch.nn.Module)
        m.return_value = torch.tensor([[0.0, 2.2]], dtype=torch.float32)
        return m

    # Mock PatchCore inferencer with deterministic output
    mock_inferencer = Mock()
    mock_inferencer.predict = Mock(return_value=(DETERMINISTIC_SCORE, DETERMINISTIC_ANOMALY_MAP.copy()))

    monkeypatch.setattr(MLModelManager, "_load_fabric_classifier", mock_load_model)
    monkeypatch.setattr(MLModelManager, "_load_patchcore_model", lambda self, x: mock_inferencer)
    monkeypatch.setattr(MLModelManager, "_load_pattern_classifier", mock_load_model)
    monkeypatch.setattr(MLModelManager, "_load_pattern_anomaly_models", lambda self: {})
    monkeypatch.setattr(MLModelManager, "_load_knitted_proto_classifier", lambda self: None)
    monkeypatch.setattr(MLModelManager, "_load_woven_proto_classifier", lambda self: None)

    manager = MLModelManager(model_dir=Path("."))

    # Set up patchcore models with deterministic inferencer
    manager.patchcore_models = {
        "knitted": mock_inferencer,
        "woven": mock_inferencer
    }

    # Mock WinCLIP runner for unknown mode tests
    mock_winclip_runner = Mock()
    mock_winclip_runner.predict = Mock(return_value=(DETERMINISTIC_SCORE, DETERMINISTIC_ANOMALY_MAP.copy()))

    def mock_get_winclip_model(fabric_type):
        return mock_winclip_runner

    manager._get_winclip_model = Mock(side_effect=mock_get_winclip_model)
    manager.winclip_models = {
        "knitted": mock_winclip_runner,
        "woven": mock_winclip_runner
    }

    return manager


def test_patchcore_detector_returns_score_map_heatmap(mock_manager_with_patchcore):
    """PatchcoreDetector should return (score, anomaly_map, heatmap)."""
    from app.detectors.patchcore_detector import PatchcoreDetector

    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    detector = PatchcoreDetector.from_manager(mock_manager_with_patchcore, "knitted")
    score, anomaly_map, heatmap = detector.detect_anomaly(test_image, "knitted")
    assert 0.0 <= score <= 1.0
    assert anomaly_map.shape == (512, 512)
    assert heatmap.shape == (512, 512, 3)


def test_patchcore_detector_matches_original(app, mock_manager_with_patchcore):
    """New PatchcoreDetector should match original detect_anomaly results."""
    from app.detectors.patchcore_detector import PatchcoreDetector

    manager = mock_manager_with_patchcore
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

    orig_score, orig_map, orig_heatmap = MLModelManager.detect_anomaly(manager, test_image, "knitted")

    # New path - extract detector from manager
    detector = PatchcoreDetector.from_manager(manager, "knitted")
    new_score, new_map, new_heatmap = detector.detect_anomaly(test_image, "knitted")

    assert abs(orig_score - new_score) < 0.001
    assert np.allclose(orig_map, new_map, rtol=1e-5, atol=1e-8)


def test_winclip_detector_requires_support_images(mock_manager_with_patchcore):
    """WinClipDetector should require k support images."""
    from app.detectors.winclip_detector import WinClipDetector

    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    detector = WinClipDetector.from_manager(mock_manager_with_patchcore, "knitted")
    with pytest.raises(ValueError, match="requires"):
        detector.detect_anomaly(test_image, "knitted", support_images=[], k_shot=5)


def test_adapter_anomaly_detector_auto_mode(app, mock_manager_with_patchcore, synthetic_knitted_image):
    """Adapter should run PatchcoreDetector in auto mode and return valid anomaly outputs."""
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter

    manager = mock_manager_with_patchcore
    adapter = MLModelManagerAdapter(manager)
    test_image = synthetic_knitted_image

    result = adapter.inspect(test_image, test_image, pattern_mode="auto")

    assert 0.0 <= result["anomaly_score"] <= 1.0
    assert result["anomaly_map"] is not None
    assert result["heatmap"] is not None


def test_adapter_anomaly_detector_unknown_mode(app, mock_manager_with_patchcore, synthetic_knitted_image):
    """Adapter should run WinClipDetector in unknown mode and return valid anomaly outputs."""
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter

    manager = mock_manager_with_patchcore
    adapter = MLModelManagerAdapter(manager)
    test_image = synthetic_knitted_image
    support = [test_image.copy() for _ in range(5)]

    result = adapter.inspect(test_image, test_image, pattern_mode="unknown", winclip_support=support, winclip_shots=5)

    assert 0.0 <= result["anomaly_score"] <= 1.0
    assert result["anomaly_map"] is not None
    assert result["heatmap"] is not None
    assert result["pattern_type"] == "unknown"
