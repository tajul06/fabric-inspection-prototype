import pytest
import numpy as np
import torch
from pathlib import Path
from unittest.mock import MagicMock

from app.ml_models import MLModelManager
from app.classifiers.fabric_classifier import FabricClassifier
from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter

@pytest.fixture
def mock_manager(monkeypatch):
    """Creates an MLModelManager with mocked internal components to avoid needing real weights."""

    def mock_load_model(*args, **kwargs):
        m = MagicMock(spec=torch.nn.Module)
        # Ensure calling it returns a tensor for softmax that results in ~0.9 for index 1
        # logits = [0, 2.2] -> softmax = [0.1, 0.9]
        m.return_value = torch.tensor([[0.0, 2.2]], dtype=torch.float32)
        return m

    monkeypatch.setattr(MLModelManager, "_load_fabric_classifier", mock_load_model)
    monkeypatch.setattr(MLModelManager, "_load_patchcore_model", lambda self, x: MagicMock())
    monkeypatch.setattr(MLModelManager, "_load_pattern_classifier", mock_load_model)
    monkeypatch.setattr(MLModelManager, "_load_pattern_anomaly_models", lambda self: {})
    monkeypatch.setattr(MLModelManager, "_load_knitted_proto_classifier", lambda self: None)
    monkeypatch.setattr(MLModelManager, "_load_woven_proto_classifier", lambda self: None)

    manager = MLModelManager(model_dir=Path("."))

    # Set up the necessary attributes that the adapter and classifier use
    manager.fabric_labels = ["woven", "knitted"]
    manager.device = torch.device("cpu")
    manager.transform = MagicMock()
    manager.fabric_classifier = mock_load_model()

    # Setup mock fabric_classifier output for classify_fabric
    # It must match what the model (mocked above) would produce: index 1 -> "knitted"
    def mock_classify_fabric(image_bgr):
        # Return a predictable result
        return "knitted", 0.9
    manager.classify_fabric = MagicMock(side_effect=mock_classify_fabric)

    return manager

def test_fabric_classifier_returns_type_and_confidence(mock_manager):
    """FabricClassifier should return fabric type and confidence score."""
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    classifier = FabricClassifier.from_manager(mock_manager)
    fabric_type, conf = classifier.classify_fabric(test_image)
    assert fabric_type in {"woven", "knitted"}
    assert 0.0 <= conf <= 1.0

def test_fabric_classifier_matches_original(app, mock_manager):
    """New FabricClassifier should produce identical results to original MLModelManager."""
    from app.classifiers.fabric_classifier import FabricClassifier
    import numpy as np

    manager = mock_manager
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

    # Original path
    original_type, original_conf = manager.classify_fabric(test_image)

    # New path - extract classifier from manager
    classifier = FabricClassifier.from_manager(manager)

    # Since from_manager reuses the mock, the output should be identical
    new_type, new_conf = classifier.classify_fabric(test_image)

    assert new_type == original_type
    assert abs(new_conf - original_conf) < 0.001

