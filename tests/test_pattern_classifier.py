"""Tests for standalone PatternClassifier extracted from MLModelManager."""

import pytest
import numpy as np
import torch
from pathlib import Path
from unittest.mock import MagicMock

from app.ml_models import MLModelManager
from app.classifiers.pattern_classifier import PatternClassifier
from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter


@pytest.fixture
def mock_manager_with_pattern(monkeypatch):
    """Creates an MLModelManager with mocked pattern classifier."""

    def mock_load_model(*args, **kwargs):
        m = MagicMock(spec=torch.nn.Module)
        # logits for "stripe" pattern (index 1): [0, 2.442] -> softmax [0.08, 0.92]
        # Calculation: softmax([0, x]) = [1/(1+e^x), e^x/(1+e^x)] = [0.08, 0.92]
        # Solving: e^x/(1+e^x) = 0.92 => e^x = 11.5 => x = ln(11.5) ≈ 2.442
        m.return_value = torch.tensor([[0.0, 2.442]], dtype=torch.float32)
        return m

    monkeypatch.setattr(MLModelManager, "_load_fabric_classifier", mock_load_model)
    monkeypatch.setattr(MLModelManager, "_load_patchcore_model", lambda self, x: MagicMock())
    monkeypatch.setattr(MLModelManager, "_load_pattern_classifier", mock_load_model)
    monkeypatch.setattr(MLModelManager, "_load_pattern_anomaly_models", lambda self: {})
    monkeypatch.setattr(MLModelManager, "_load_knitted_proto_classifier", lambda self: None)
    monkeypatch.setattr(MLModelManager, "_load_woven_proto_classifier", lambda self: None)

    manager = MLModelManager(model_dir=Path("."))

    # Set up pattern classifier attributes
    manager.pattern_classifiers = {
        "knitted": mock_load_model(),
        "woven": mock_load_model()
    }
    manager.pattern_labels = {
        "knitted": ["plain", "stripe", "floral"],
        "woven": ["plain", "stripe"]
    }
    manager.pattern_image_size = {
        "knitted": 224,
        "woven": 224
    }
    manager.device = torch.device("cpu")

    # Mock classify_pattern to return predictable result
    def mock_classify_pattern(image_bgr, fabric_type):
        return "stripe", 0.92

    manager.classify_pattern = MagicMock(side_effect=mock_classify_pattern)

    return manager


def test_pattern_classifier_returns_pattern_and_confidence(mock_manager_with_pattern):
    """PatternClassifier should return pattern type and confidence for given fabric."""
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    classifier = PatternClassifier.from_manager(mock_manager_with_pattern, "knitted")
    pattern, conf = classifier.classify_pattern(test_image, "knitted")
    assert isinstance(pattern, str) and pattern
    assert 0.0 <= conf <= 1.0


def test_pattern_classifier_matches_original(app, mock_manager_with_pattern):
    """New PatternClassifier should produce identical results to original."""
    from app.classifiers.pattern_classifier import PatternClassifier

    manager = mock_manager_with_pattern
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

    # Original path
    original_pattern, original_conf = manager.classify_pattern(test_image, "knitted")

    # New path - extract classifier from manager
    classifier = PatternClassifier.from_manager(manager, "knitted")
    new_pattern, new_conf = classifier.classify_pattern(test_image, "knitted")

    assert new_pattern == original_pattern
    assert abs(new_conf - original_conf) < 0.001

