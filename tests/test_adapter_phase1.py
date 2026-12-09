from pathlib import Path
import numpy as np
import pytest
from app.ml_models import MLModelManager
from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter


def test_adapter_orchestrates_new_components(app, synthetic_knitted_image):
    """Adapter should orchestrate extracted classifiers and detectors successfully."""
    model_dir = Path(app.config["MODEL_DIR"])
    manager = MLModelManager(model_dir)
    adapter = MLModelManagerAdapter(manager)

    # Use synthetic knitted image
    test_image = synthetic_knitted_image

    # Adapter call using new orchestration
    result = adapter.inspect(test_image, test_image, pattern_mode="auto")

    # Verify all stages completed
    assert result["fabric_type"] is not None
    assert result["fabric_confidence"] > 0.0
    assert result["pattern_type"] is not None
    assert result["anomaly_score"] >= 0.0
    assert result["anomaly_map"] is not None
    assert result["heatmap"] is not None
    assert result["anomaly_class"] is not None

