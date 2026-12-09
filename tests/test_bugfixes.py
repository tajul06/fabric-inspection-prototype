import io
from datetime import timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

from app.adapters import MLModelManagerAdapter
from app.ml_models import KnittedProtoAnomalyClassifier, MLModelManager
from app.models import InspectionRecord


def _png_bytes() -> bytes:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_blend_api_rejects_nan_alpha(client):
    response = client.post(
        "/api/blend",
        json={"result_id": "0" * 32, "alpha": "nan"},
    )
    assert response.status_code == 400


def test_profiles_rejects_invalid_float_thresholds(client):
    response = client.post(
        "/profiles/",
        data={
            "name": "bad-threshold-profile",
            "image_threshold": "not-a-float",
            "pixel_threshold": "0.996",
            "min_component_area": "0.001",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302


def test_adapt_winclip_passes_pattern_mode_unknown(client, monkeypatch):
    captured: dict[str, object] = {}

    def fake_inspect(self, original_bgr, preprocessed_bgr, **kwargs):
        captured.update(kwargs)
        return {
            "fabric_type": "woven",
            "fabric_confidence": 0.9,
            "pattern_type": "unknown",
            "pattern_confidence": 0.0,
            "anomaly_route": "winclip_woven_k5",
            "anomaly_score": 0.2,
            "anomaly_class": "normal",
            "anomaly_confidence": 0.8,
            "anomaly_map": np.zeros((32, 32), dtype=np.float32),
            "heatmap": np.zeros((32, 32, 3), dtype=np.uint8),
        }

    monkeypatch.setattr(MLModelManagerAdapter, "inspect", fake_inspect)

    response = client.post(
        "/adapt/",
        data={
            "adapt_action": "detector",
            "image": (io.BytesIO(_png_bytes()), "query.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert captured.get("pattern_mode") == "unknown"


def test_inspection_record_created_at_is_timezone_aware():
    default_fn = InspectionRecord.created_at.default.arg
    dt = default_fn(None) if default_fn.__code__.co_argcount > 0 else default_fn()
    assert dt.tzinfo == timezone.utc


def test_knitted_proto_classifier_loads_checkpoint_with_non_tensor_metadata(tmp_path):
    model = resnet18(weights=None)
    model.fc = torch.nn.Identity()
    ckpt_path = tmp_path / "proto.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "metadata_path": Path("some/local/path"),
        },
        ckpt_path,
    )
    support_dir = tmp_path / "support"
    support_dir.mkdir()

    classifier = KnittedProtoAnomalyClassifier(
        ckpt_path=ckpt_path,
        support_root=support_dir,
        device=torch.device("cpu"),
    )
    assert classifier.model is not None
