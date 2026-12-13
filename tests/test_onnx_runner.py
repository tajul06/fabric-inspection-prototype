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


def test_proto_loads_from_npz_and_classes_json_without_support_dir(tmp_path, monkeypatch):
    import json

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir(parents=True)
    npz_path = onnx_dir / "prototypes_knitted.npz"
    cfg_path = onnx_dir / "proto_knitted_classes.json"
    np.savez(
        npz_path,
        **{
            "Hole": np.array([2.0, 0.0, 0.0], dtype=np.float32),
            "Oil Spot": np.array([0.0, 3.0, 0.0], dtype=np.float32),
        },
    )
    cfg_path.write_text(
        json.dumps(
            {
                "image_size": 224,
                "class_names": ["Hole", "Oil Spot"],
                "unknown_similarity_threshold": 0.45,
            }
        ),
        encoding="utf-8",
    )

    class FakeSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            return [np.array([[5.0, 0.5, 0.0]], dtype=np.float32)]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeSession())
    proto = OnnxProtoClassifier(
        onnx_path=onnx_dir / "proto_knitted_backbone.onnx",
        support_root=None,
        prototypes_path=npz_path,
        classes_config_path=cfg_path,
    )
    assert proto.class_names == ["Hole", "Oil Spot"]
    assert proto.input_size == (224, 224)
    assert np.isclose(proto.unknown_similarity_threshold, 0.45)

    topk = proto.predict_topk(np.zeros((32, 32, 3), dtype=np.uint8), k=2)
    assert topk[0][0] == "Hole"
    assert len(topk) == 2
    assert proto.last_prediction_meta["is_unknown"] is False


def test_proto_rejects_low_similarity_as_unknown(tmp_path, monkeypatch):
    import json

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir(parents=True)
    npz_path = onnx_dir / "prototypes_woven.npz"
    cfg_path = onnx_dir / "proto_woven_classes.json"
    np.savez(
        npz_path,
        **{
            "hole_or_tear": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "thread_defect": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        },
    )
    cfg_path.write_text(
        json.dumps(
            {
                "image_size": 224,
                "class_names": ["hole_or_tear", "thread_defect"],
                "unknown_similarity_threshold": 0.45,
            }
        ),
        encoding="utf-8",
    )

    class FakeLowSimSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            # Mostly along 3rd orthogonal axis -> cosine sim with both prototypes < 0.45
            return [np.array([[0.1, 0.1, 1.0]], dtype=np.float32)]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeLowSimSession())
    proto = OnnxProtoClassifier(
        onnx_path=onnx_dir / "proto_woven_backbone.onnx",
        prototypes_path=npz_path,
        classes_config_path=cfg_path,
    )
    topk = proto.predict_topk(np.zeros((32, 32, 3), dtype=np.uint8), k=2)
    assert len(topk) == 1
    assert topk[0][0] == "unknown"
    assert topk[0][1] < 0.45
    assert proto.last_prediction_meta["is_unknown"] is True
    assert proto.last_prediction_meta["top_similarity"] < 0.45

    pred = proto.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert pred is not None
    assert pred[0] == "unknown"


def test_ml_model_manager_loads_proto_from_npz_without_support_dir(tmp_path, monkeypatch):
    import json

    model_dir = tmp_path / "models"
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "proto_knitted_backbone.onnx").write_bytes(b"valid")
    np.savez(onnx_dir / "prototypes_knitted.npz", **{"Hole": np.array([1.0, 0.0], dtype=np.float32)})
    (onnx_dir / "proto_knitted_classes.json").write_text(
        json.dumps({"image_size": 224, "class_names": ["Hole"], "unknown_similarity_threshold": 0.45}),
        encoding="utf-8",
    )

    class FakeProtoSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            return [np.array([[1.0, 0.0]], dtype=np.float32)]

    monkeypatch.setattr(
        "app.onnx_runner.load_onnx_session_safe",
        lambda p: FakeProtoSession() if p.name == "proto_knitted_backbone.onnx" else None,
    )
    monkeypatch.setattr(MLModelManager, "_resolve_knitted_proto_support_root", lambda self: None)
    monkeypatch.setattr(MLModelManager, "_resolve_woven_proto_support_root", lambda self: None)

    manager = MLModelManager(model_dir=model_dir)
    assert isinstance(manager.knitted_proto_classifier, OnnxProtoClassifier)
    assert manager.knitted_proto_classifier.class_names == ["Hole"]


def test_proto_logit_scale_calibrates_softmax_while_threshold_uses_raw_cosine(tmp_path, monkeypatch):
    import json

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir(parents=True)
    npz_path = onnx_dir / "prototypes_knitted.npz"
    cfg_path = onnx_dir / "proto_knitted_classes.json"
    np.savez(
        npz_path,
        **{
            "Hole": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "Oil Spot": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "Yarn Missing": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        },
    )
    cfg_path.write_text(
        json.dumps(
            {
                "image_size": 224,
                "class_names": ["Hole", "Oil Spot", "Yarn Missing"],
                "unknown_similarity_threshold": 0.45,
                "scale": 16.0,
            }
        ),
        encoding="utf-8",
    )

    class FakeScaledSession:
        def __init__(self, vec):
            self._vec = vec

        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 224, 224]})()]

        def run(self, _, feed):
            return [np.array([self._vec], dtype=np.float32)]

    # Raw cosine sims: Hole ~ 0.96, Oil Spot ~ 0.28, Yarn Missing = 0.0
    # Unscaled softmax would give ~0.53; with scale=16.0 it should be > 0.99
    monkeypatch.setattr(
        "app.onnx_runner.load_onnx_session_safe",
        lambda p: FakeScaledSession([0.96, 0.28, 0.0]),
    )
    proto = OnnxProtoClassifier(
        onnx_path=onnx_dir / "proto_knitted_backbone.onnx",
        prototypes_path=npz_path,
        classes_config_path=cfg_path,
    )
    assert np.isclose(proto.logit_scale, 16.0)
    topk = proto.predict_topk(np.zeros((32, 32, 3), dtype=np.uint8), k=3)
    assert topk[0][0] == "Hole"
    assert topk[0][1] > 0.99
    assert proto.last_prediction_meta["is_unknown"] is False
    assert np.isclose(proto.last_prediction_meta["top_similarity"], 0.96, atol=1e-3)

    # Low raw cosine sim (0.40 < 0.45) must still be rejected as unknown even with scale=16.0
    proto.session = FakeScaledSession([0.40, 0.20, 0.8944])
    # Wait: [0.40, 0.20, 0.8944] has max sim 0.8944 on Yarn Missing; use equal small positive sims with 4th orth dim
    np.savez(
        npz_path,
        **{
            "Hole": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "Oil Spot": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "Yarn Missing": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        },
    )
    proto = OnnxProtoClassifier(
        onnx_path=onnx_dir / "proto_knitted_backbone.onnx",
        prototypes_path=npz_path,
        classes_config_path=cfg_path,
    )
    proto.session = FakeScaledSession([0.35, 0.10, 0.05, 0.93])
    unknown_topk = proto.predict_topk(np.zeros((32, 32, 3), dtype=np.uint8), k=3)
    assert unknown_topk[0][0] == "unknown"
    assert unknown_topk[0][1] < 0.45
    assert proto.last_prediction_meta["is_unknown"] is True


def test_backbone_wrapper_outputs_1024_x_1536():
    from scripts.export_anomalib_wrn50_backbone import PatchcoreBackboneWrapper

    class FakePatchcoreInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_pooler = torch.nn.AvgPool2d(3, 1, 1)

        def feature_extractor(self, x):
            b = x.shape[0]
            return {
                "layer2": torch.ones((b, 512, 32, 32), dtype=x.dtype),
                "layer3": torch.full((b, 1024, 16, 16), 2.0, dtype=x.dtype),
            }

        def generate_embedding(self, features):
            l2 = features["layer2"]
            l3 = torch.nn.functional.interpolate(
                features["layer3"], size=l2.shape[-2:], mode="bilinear", align_corners=False
            )
            return torch.cat((l2, l3), dim=1)

    wrapper = PatchcoreBackboneWrapper(FakePatchcoreInner())
    wrapper.eval()
    with torch.inference_mode():
        out = wrapper(torch.zeros((2, 3, 256, 256), dtype=torch.float32))
    assert out.shape == (2, 1024, 1536)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_extract_ckpt_banks_recursive_discovery_and_stats(tmp_path):
    from scripts.extract_ckpt_banks import discover_pattern_ckpts, extract_bank_from_ckpt

    ckpt_root = tmp_path / "models"
    floral_v0 = ckpt_root / "woven_floral" / "Patchcore" / "woven_floral" / "v0" / "weights" / "lightning"
    floral_v2 = ckpt_root / "woven_floral" / "Patchcore" / "woven_floral" / "v2" / "weights" / "lightning"
    blue_plaid = ckpt_root / "woven_blue plaid"
    knitted_plain = ckpt_root / "knitted_plain"
    for d in (floral_v0, floral_v2, blue_plaid, knitted_plain):
        d.mkdir(parents=True, exist_ok=True)

    bank_tensor = torch.randn(12, 1536, dtype=torch.float32)
    for p in (
        floral_v0 / "model.ckpt",
        floral_v2 / "model.ckpt",
        blue_plaid / "last.ckpt",
        blue_plaid / "woven_plaid_best.ckpt",
        knitted_plain / "knitted_plain_best.ckpt",
    ):
        torch.save(
            {
                "state_dict": {
                    "model.memory_bank": bank_tensor,
                    "post_processor._image_threshold": torch.tensor(0.65),
                    "post_processor._pixel_threshold": torch.tensor(float("nan")),
                    "post_processor.image_min": torch.tensor(0.1),
                    "post_processor.image_max": torch.tensor(1.5),
                }
            },
            p,
        )

    discovered = discover_pattern_ckpts(ckpt_root)
    assert discovered["woven_floral"] == floral_v2 / "model.ckpt"
    assert discovered["woven_blue plaid"] == blue_plaid / "woven_plaid_best.ckpt"
    assert discovered["knitten_plain"] == knitted_plain / "knitted_plain_best.ckpt"

    out_npz = tmp_path / "banks" / "woven_floral.npz"
    info = extract_bank_from_ckpt(discovered["woven_floral"], out_npz)
    assert info["shape"] == (12, 1536)
    with np.load(out_npz) as data:
        assert data["memory_bank"].dtype == np.float16
        assert data["memory_bank"].shape == (12, 1536)
        assert np.isclose(float(data["image_threshold"]), 0.65, atol=1e-5)
        assert np.isclose(float(data["image_min"]), 0.1, atol=1e-5)
        assert np.isclose(float(data["image_max"]), 1.5, atol=1e-5)
        assert "pixel_threshold" not in data


def test_shared_patchcore_runner_bank_loading_9nn_and_ephemeral(tmp_path, monkeypatch):
    from app.onnx_runner import SharedPatchCoreRunner

    banks_dir = tmp_path / "banks"
    banks_dir.mkdir(parents=True)

    # Create a float16 .npz bank with 4 patches of dim 1536 and calibration stats
    rng = np.random.default_rng(42)
    bank_fp16 = rng.normal(0.0, 0.2, size=(4, 1536)).astype(np.float16)
    np.savez(
        banks_dir / "woven_plain.npz",
        memory_bank=bank_fp16,
        image_threshold=np.array(1.0, dtype=np.float32),
        image_min=np.array(0.0, dtype=np.float32),
        image_max=np.array(2.0, dtype=np.float32),
    )

    class FakeBackboneSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 256, 256]})()]

        def run(self, _, feed):
            assert feed["input"].shape == (1, 3, 256, 256)
            # Return (1, 1024, 1536) where one patch is perturbed for a clear hotspot
            patches = np.repeat(bank_fp16.astype(np.float32)[:1], 1024, axis=0)
            patches[500] += 0.5
            return [patches[None, ...]]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeBackboneSession())
    runner = SharedPatchCoreRunner(tmp_path / "patchcore_backbone_wrn50.onnx", banks_dir=banks_dir)

    assert runner.has_bank("woven_plain")
    assert not runner.has_bank("woven_missing")

    loaded = runner.load_bank("woven_plain")
    assert loaded["memory_bank"].dtype == np.float32
    assert loaded["memory_bank"].shape == (4, 1536)
    # Second load hits cache
    assert runner.load_bank("woven_plain") is loaded

    score, amap = runner.predict(np.zeros((128, 128, 3), dtype=np.uint8), pattern_id="woven_plain")
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    assert amap.shape == (256, 256)
    assert amap.dtype == np.float32

    # Ephemeral bank + bank_override
    ephemeral_bank = runner.build_ephemeral_bank([np.full((64, 64, 3), 120, dtype=np.uint8)])
    assert ephemeral_bank.shape == (1024, 1536)
    assert ephemeral_bank.dtype == np.float32

    ov_score, ov_map = runner.predict(
        np.full((64, 64, 3), 120, dtype=np.uint8),
        bank_override=ephemeral_bank,
    )
    assert np.isclose(ov_score, 0.0, atol=1e-4)
    assert ov_map.shape == (256, 256)


def test_ml_model_manager_shared_runner_routing_and_fallback(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    onnx_dir = model_dir / "onnx"
    banks_dir = model_dir / "banks"
    onnx_dir.mkdir(parents=True)
    banks_dir.mkdir(parents=True)

    (onnx_dir / "patchcore_backbone_wrn50.onnx").write_bytes(b"backbone")
    (onnx_dir / "patchcore_woven.onnx").write_bytes(b"woven-fallback")

    bank_fp16 = np.zeros((4, 1536), dtype=np.float16)
    np.savez(
        banks_dir / "woven_plain.npz",
        memory_bank=bank_fp16,
        image_min=np.array(0.0, dtype=np.float32),
        image_max=np.array(1.0, dtype=np.float32),
    )

    class FakeBackboneSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 256, 256]})()]

        def run(self, _, feed):
            patches = np.full((1, 1024, 1536), 0.01, dtype=np.float32)
            return [patches]

    class FakeFallbackPatchcoreSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input", "shape": [1, 3, 256, 256]})()]

        def get_outputs(self):
            return [
                type("Out", (), {"name": "pred_score"})(),
                type("Out", (), {"name": "anomaly_map"})(),
            ]

        def run(self, _, feed):
            return [np.array([0.42], dtype=np.float32), np.ones((1, 1, 32, 32), dtype=np.float32)]

    def fake_loader(path):
        if path.name == "patchcore_backbone_wrn50.onnx":
            return FakeBackboneSession()
        if path.name == "patchcore_woven.onnx":
            return FakeFallbackPatchcoreSession()
        return None

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", fake_loader)
    monkeypatch.setattr(MLModelManager, "_load_knitted_proto_classifier", lambda self: None)
    monkeypatch.setattr(MLModelManager, "_load_woven_proto_classifier", lambda self: None)

    manager = MLModelManager(model_dir=model_dir)
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    # woven_plain has a .npz bank -> routes to SharedPatchCoreRunner
    assert manager.requires_winclip_fewshot("woven", "plain") is False
    score, amap, _, route = manager.detect_pattern_anomaly(img, "woven", "plain")
    assert route == "woven_plain"
    assert amap.shape == (64, 64)
    assert manager._shared_patchcore_runner is not None

    # woven_stripe has NO .npz bank -> falls back to OnnxPatchcoreSession (patchcore_woven.onnx)
    fb_score, _, _, fb_route = manager.detect_pattern_anomaly(img, "woven", "stripe")
    assert fb_route == "woven_stripe:fallback"
    assert np.isclose(fb_score, 0.42)




