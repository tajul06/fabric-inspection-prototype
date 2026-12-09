import cv2
import numpy as np
import torch

from app.ml_models import MLModelManager
from app.onnx_runner import (
    OnnxClassifierSession,
    OnnxPatchcoreSession,
    OnnxProtoClassifier,
    load_onnx_session_safe,
    preprocess_imagenet_nchw,
    preprocess_unit_nchw,
)


def test_preprocessors_produce_expected_shapes_and_ranges():
    bgr = np.full((120, 160, 3), 255, dtype=np.uint8)
    imagenet_tensor = preprocess_imagenet_nchw(bgr, size=(224, 224))
    unit_tensor = preprocess_unit_nchw(bgr, size=(256, 256))
    assert imagenet_tensor.shape == (1, 3, 224, 224)
    assert imagenet_tensor.dtype == np.float32
    assert unit_tensor.shape == (1, 3, 256, 256)
    assert unit_tensor.dtype == np.float32
    assert np.isclose(unit_tensor.max(), 1.0)


def test_corrupt_onnx_returns_none_gracefully(tmp_path):
    bad_onnx = tmp_path / "broken.onnx"
    bad_onnx.write_bytes(b"not-a-valid-onnx-model")
    assert load_onnx_session_safe(bad_onnx) is None


def test_proto_numpy_distances_predict_closest_class(tmp_path, monkeypatch):
    support = tmp_path / "support"
    (support / "snag").mkdir(parents=True)
    (support / "hole").mkdir(parents=True)
    cv2.imwrite(str(support / "snag" / "s1.png"), np.full((32, 32, 3), 200, dtype=np.uint8))
    cv2.imwrite(str(support / "hole" / "h1.png"), np.full((32, 32, 3), 20, dtype=np.uint8))

    class FakeSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            val = float(feed["input"].mean())
            return [np.array([[val, 0.0]], dtype=np.float32)]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeSession())
    proto = OnnxProtoClassifier(tmp_path / "proto_knitted_backbone.onnx", support)
    topk = proto.predict_topk(np.full((32, 32, 3), 195, dtype=np.uint8), k=2)
    assert topk[0][0] == "snag"
    assert len(topk) == 2

    pred = proto.predict(np.full((32, 32, 3), 195, dtype=np.uint8))
    assert pred is not None
    assert pred[0] == "snag"

    counts = proto.reload_support()
    assert counts == {"hole": 1, "snag": 1}


def test_onnx_classifier_session_predicts_softmax(tmp_path, monkeypatch):
    class FakeSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            assert feed["input"].shape == (1, 3, 224, 224)
            return [np.array([[0.0, 2.5]], dtype=np.float32)]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeSession())
    clf = OnnxClassifierSession(tmp_path / "fabric_classifier.onnx", ["knitted", "woven"])
    label, conf = clf.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert label == "woven"
    assert 0.9 < conf <= 1.0


def test_onnx_patchcore_session_extracts_score_and_map(tmp_path, monkeypatch):
    class FakeSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 256, 256]})()]

        def get_outputs(self):
            return [
                type("Out", (), {"name": "pred_score"})(),
                type("Out", (), {"name": "anomaly_map"})(),
            ]

        def run(self, _, feed):
            assert feed["input"].shape == (1, 3, 256, 256)
            assert feed["input"].min() >= 0.0 and feed["input"].max() <= 1.0
            amap = np.zeros((1, 1, 32, 32), dtype=np.float32)
            amap[0, 0, 10:20, 10:20] = 1.0
            return [np.array([0.82], dtype=np.float32), amap]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeSession())
    runner = OnnxPatchcoreSession(tmp_path / "patchcore_woven.onnx")
    score, amap = runner.predict(np.full((80, 100, 3), 128, dtype=np.uint8))
    assert np.isclose(score, 0.82)
    assert amap.shape == (80, 100)
    assert amap.dtype == np.float32


def test_ml_model_manager_prefers_onnx_and_falls_back_on_corrupt(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    onnx_dir = model_dir / "onnx"
    (onnx_dir / "patchcore_patterns").mkdir(parents=True)
    (onnx_dir / "fabric_classifier.onnx").write_bytes(b"corrupt")
    (onnx_dir / "pattern_woven.onnx").write_bytes(b"valid")
    (onnx_dir / "patchcore_woven.onnx").write_bytes(b"valid")
    (onnx_dir / "patchcore_patterns" / "woven_plain.onnx").write_bytes(b"valid")

    class FakeClassifierSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            return [np.array([[0.1, 3.0, 0.2]], dtype=np.float32)]

    class FakePatchcoreSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 256, 256]})()]

        def get_outputs(self):
            return [
                type("Out", (), {"name": "pred_score"})(),
                type("Out", (), {"name": "anomaly_map"})(),
            ]

        def run(self, _, feed):
            return [np.array([0.75], dtype=np.float32), np.ones((1, 1, 16, 16), dtype=np.float32)]

    def fake_loader(path):
        if path.name == "fabric_classifier.onnx":
            return None  # simulate corrupt ONNX -> must fall back to PyTorch
        if path.name.startswith("pattern_"):
            return FakeClassifierSession()
        if "patchcore" in path.name or path.parent.name == "patchcore_patterns":
            return FakePatchcoreSession()
        return None

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", fake_loader)
    monkeypatch.setattr(MLModelManager, "_load_knitted_proto_classifier", lambda self: None)
    monkeypatch.setattr(MLModelManager, "_load_woven_proto_classifier", lambda self: None)

    manager = MLModelManager(model_dir=model_dir)

    # Corrupt fabric_classifier.onnx fell back to PyTorch nn.Module
    assert isinstance(manager.fabric_classifier, torch.nn.Module)
    # Valid pattern_woven.onnx loaded as OnnxClassifierSession
    assert isinstance(manager.pattern_classifiers["woven"], OnnxClassifierSession)
    pattern, conf = manager.classify_pattern(np.zeros((64, 64, 3), dtype=np.uint8), "woven")
    assert pattern == "stripe"
    assert conf > 0.5
    # Valid patchcore_woven.onnx and woven_plain.onnx loaded as OnnxPatchcoreSession
    assert isinstance(manager.patchcore_models["woven"], OnnxPatchcoreSession)
    assert isinstance(manager.pattern_anomaly_models["woven_plain"], OnnxPatchcoreSession)


def test_adapter_inspect_end_to_end_with_all_onnx_sessions(tmp_path, monkeypatch):
    from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter

    model_dir = tmp_path / "models"
    onnx_dir = model_dir / "onnx"
    (onnx_dir / "patchcore_patterns").mkdir(parents=True)
    support_knitted = model_dir / "support" / "knitted"
    (support_knitted / "snag").mkdir(parents=True)
    (support_knitted / "hole").mkdir(parents=True)
    cv2.imwrite(str(support_knitted / "snag" / "s1.png"), np.full((32, 32, 3), 210, dtype=np.uint8))
    cv2.imwrite(str(support_knitted / "hole" / "h1.png"), np.full((32, 32, 3), 30, dtype=np.uint8))

    for fname in (
        "fabric_classifier.onnx",
        "pattern_knitted.onnx",
        "patchcore_knitted.onnx",
        "proto_knitted_backbone.onnx",
    ):
        (onnx_dir / fname).write_bytes(b"valid")
    (onnx_dir / "patchcore_patterns" / "knitted_plain.onnx").write_bytes(b"valid")

    class FakeFabricSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            # ONNX fabric_labels = ["knitted", "woven"] -> index 0 = knitted
            return [np.array([[4.0, 0.1]], dtype=np.float32)]

    class FakePatternSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            # knitted pattern_labels = ["plain", "stripe"] -> index 0 = plain
            return [np.array([[3.5, 0.2]], dtype=np.float32)]

    class FakePatchcoreSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 256, 256]})()]

        def get_outputs(self):
            return [
                type("Out", (), {"name": "pred_score"})(),
                type("Out", (), {"name": "anomaly_map"})(),
            ]

        def run(self, _, feed):
            amap = np.zeros((1, 1, 32, 32), dtype=np.float32)
            amap[0, 0, 8:24, 8:24] = 1.0
            return [np.array([0.84], dtype=np.float32), amap]

    class FakeProtoSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            val = float(feed["input"].mean())
            return [np.array([[val, 0.0]], dtype=np.float32)]

    def fake_loader(path):
        if path.name == "fabric_classifier.onnx":
            return FakeFabricSession()
        if path.name == "pattern_knitted.onnx":
            return FakePatternSession()
        if path.name == "proto_knitted_backbone.onnx":
            return FakeProtoSession()
        if "patchcore" in path.name or path.parent.name == "patchcore_patterns":
            return FakePatchcoreSession()
        return None

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", fake_loader)

    manager = MLModelManager(model_dir=model_dir)
    assert isinstance(manager.fabric_classifier, OnnxClassifierSession)
    assert isinstance(manager.pattern_classifiers["knitted"], OnnxClassifierSession)
    assert isinstance(manager.patchcore_models["knitted"], OnnxPatchcoreSession)
    assert isinstance(manager.knitted_proto_classifier, OnnxProtoClassifier)

    adapter = MLModelManagerAdapter(manager)
    img = np.full((64, 64, 3), 205, dtype=np.uint8)
    result = adapter.inspect(img, img, pattern_mode="auto", fabric_override="auto")

    assert result["fabric_type"] == "knitted"
    assert result["fabric_confidence"] > 0.9
    assert result["pattern_type"] == "plain"
    assert result["pattern_confidence"] > 0.9
    assert np.isclose(result["anomaly_score"], 0.84)
    assert result["anomaly_class"] == "snag"
    assert result["proto_crop_bgr"] is not None
    assert "knitted_proto" in result["anomaly_route"]
