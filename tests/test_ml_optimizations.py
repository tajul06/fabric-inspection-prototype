import numpy as np

from app.adapters.ml_model_manager_adapter import MLModelManagerAdapter
from app.ml_models import MLModelManager


def test_winclip_is_lazy_loaded_not_at_init(tmp_path, monkeypatch):
    called = {"count": 0}

    def fake_winclip(*args, **kwargs):
        called["count"] += 1
        return object()

    monkeypatch.setattr("app.ml_models.WinClipModel", fake_winclip, raising=False)
    mgr = MLModelManager(tmp_path)
    assert called["count"] == 0
    assert getattr(mgr, "winclip_model", None) is None


def test_roll_lock_caches_fabric_and_pattern(tmp_path):
    mgr = MLModelManager(tmp_path)
    assert mgr.get_roll_lock("ROLL-1") is None
    mgr.set_roll_lock("ROLL-1", "knitted", "plain")
    assert mgr.get_roll_lock("ROLL-1") == ("knitted", "plain")


def test_save_support_crop_and_get_support_counts(tmp_path):
    mgr = MLModelManager(tmp_path)
    saved = mgr.save_support_crop("knitted", "snag", np.zeros((32, 32, 3), dtype=np.uint8))
    assert saved.exists()
    counts = mgr.get_support_counts()
    assert counts["knitted"]["snag"] >= 1


def test_prewarm_does_not_load_winclip(tmp_path, monkeypatch):
    called = {"count": 0}

    def fake_winclip(*args, **kwargs):
        called["count"] += 1
        return object()

    monkeypatch.setattr("app.ml_models.WinClipModel", fake_winclip, raising=False)
    mgr = MLModelManager(tmp_path)
    mgr.prewarm()
    assert called["count"] == 0
    assert mgr.winclip_models["woven"] is None
    assert mgr.winclip_models["knitted"] is None


def test_reload_proto_support_delegates_to_classifier(tmp_path):
    class FakeProto:
        def reload_support(self):
            return {"hole": 3, "snag": 2}

    mgr = MLModelManager(tmp_path)
    mgr.knitted_proto_classifier = FakeProto()
    counts = mgr.reload_proto_support("knitted")
    assert counts == {"hole": 3, "snag": 2}


def test_adapter_inspect_reuses_roll_lock_and_returns_topk_and_crop(tmp_path):
    class FakeProto:
        def predict_topk(self, crop_bgr, k=2):
            return [("hole", 0.72), ("snag", 0.28)]

    class CountingFabricClassifier:
        def __init__(self):
            self.calls = 0

        def classify_fabric(self, image_bgr):
            self.calls += 1
            return ("knitted", 0.91)

    class CountingPatternClassifier:
        def __init__(self):
            self.calls = 0

        def classify_pattern(self, image_bgr, fabric_type):
            self.calls += 1
            return ("plain", 0.88)

    mgr = MLModelManager(tmp_path)
    mgr.knitted_proto_classifier = FakeProto()
    adapter = MLModelManagerAdapter(mgr)

    fake_fabric = CountingFabricClassifier()
    fake_pattern = CountingPatternClassifier()
    adapter._fabric_classifier = fake_fabric
    adapter._pattern_classifiers = {"knitted": fake_pattern}

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    first = adapter.inspect(img, img, pattern_mode="auto", fabric_override="auto", roll_id="ROLL-42")
    assert first["fabric_type"] == "knitted"
    assert first["pattern_type"] == "plain"
    assert first["top_predictions"] == [("hole", 0.72), ("snag", 0.28)]
    assert first["proto_crop_bgr"] is not None
    assert fake_fabric.calls == 1
    assert fake_pattern.calls == 1

    second = adapter.inspect(img, img, pattern_mode="auto", fabric_override="auto", roll_id="ROLL-42")
    assert second["fabric_type"] == "knitted"
    assert second["pattern_type"] == "plain"
    assert fake_fabric.calls == 1
    assert fake_pattern.calls == 1


def test_save_support_crop_rejects_dot_traversal(tmp_path):
    import pytest

    mgr = MLModelManager(tmp_path)
    crop = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        mgr.save_support_crop("knitted", ".", crop)
    with pytest.raises(ValueError):
        mgr.save_support_crop("knitted", "..", crop)


def test_reload_proto_support_rebinds_to_canonical_support_dir(tmp_path):
    legacy_root = tmp_path / "legacy_support"
    legacy_root.mkdir(parents=True)

    class FakeProto:
        def __init__(self, root):
            self.support_root = root
            self.reloaded_from = None

        def reload_support(self):
            self.reloaded_from = self.support_root
            return {"snag": 1}

    mgr = MLModelManager(tmp_path / "models")
    fake_proto = FakeProto(legacy_root)
    mgr.knitted_proto_classifier = fake_proto

    mgr.save_support_crop("knitted", "snag", np.zeros((24, 24, 3), dtype=np.uint8))
    counts = mgr.reload_proto_support("knitted")

    canonical = tmp_path / "models" / "support" / "knitted"
    assert fake_proto.support_root == canonical
    assert fake_proto.reloaded_from == canonical
    assert counts == {"snag": 1}


def test_adapter_inspect_extracts_proto_crop_even_when_proto_classifier_is_none(tmp_path):
    mgr = MLModelManager(tmp_path)
    mgr.knitted_proto_classifier = None
    mgr.woven_proto_classifier = None
    adapter = MLModelManagerAdapter(mgr)

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    result = adapter.inspect(img, img, pattern_mode="auto", fabric_override="knitted")
    assert result["proto_crop_bgr"] is not None
    assert result["proto_crop_bgr"].shape[0] > 0 and result["proto_crop_bgr"].shape[1] > 0
