import os
from pathlib import Path

from app.config import Config
import run as run_module


def test_config_exposes_production_paths_and_pin():
    assert hasattr(Config, "ADMIN_PIN")
    assert isinstance(Config.ADMIN_PIN, str)
    assert Config.ONNX_DIR == Config.BASE_DIR / "models" / "onnx"
    assert Config.SUPPORT_DIR == Config.BASE_DIR / "models" / "support"
    assert Config.CACHE_DIR == Config.BASE_DIR / "models" / "cache"
    assert hasattr(Config, "PREWARM_MODELS")
    assert isinstance(Config.PREWARM_MODELS, bool)


def test_configure_offline_env_sets_cache_and_offline_flags(monkeypatch, tmp_path):
    for key in ("HF_HOME", "TORCH_HOME", "TIMM_CACHE_DIR", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "ONLINE_CACHE_WARMUP"):
        monkeypatch.delenv(key, raising=False)
    run_module.configure_offline_env(tmp_path)
    assert Path(os.environ["HF_HOME"]) == tmp_path / "models" / "cache"
    assert Path(os.environ["TORCH_HOME"]) == tmp_path / "models" / "cache"
    assert Path(os.environ["TIMM_CACHE_DIR"]) == tmp_path / "models" / "cache"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_configure_offline_env_respects_online_cache_warmup(monkeypatch, tmp_path):
    for key in ("HF_HOME", "TORCH_HOME", "TIMM_CACHE_DIR", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ONLINE_CACHE_WARMUP", "1")
    run_module.configure_offline_env(tmp_path)
    assert Path(os.environ["HF_HOME"]) == tmp_path / "models" / "cache"
    assert Path(os.environ["TORCH_HOME"]) == tmp_path / "models" / "cache"
    assert Path(os.environ["TIMM_CACHE_DIR"]) == tmp_path / "models" / "cache"
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ


def test_frozen_pyinstaller_resolves_base_dir_to_executable_parent(monkeypatch, tmp_path):
    import importlib
    import sys
    import app.config as config_module

    fake_exe = tmp_path / "dist" / "FabricInspection.exe"
    fake_exe.parent.mkdir(parents=True, exist_ok=True)
    fake_exe.write_bytes(b"")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert run_module.get_base_dir() == fake_exe.resolve().parent
    assert config_module.resolve_base_dir() == fake_exe.resolve().parent

    reloaded = importlib.reload(config_module)
    try:
        assert reloaded.Config.BASE_DIR == fake_exe.resolve().parent
        assert reloaded.Config.MODEL_DIR == fake_exe.resolve().parent / "models"
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


def test_create_app_sets_offline_cache_env_defaults(monkeypatch, tmp_path):
    from app import create_app

    for key in (
        "HF_HOME",
        "TORCH_HOME",
        "TIMM_CACHE_DIR",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "ONLINE_CACHE_WARMUP",
    ):
        monkeypatch.delenv(key, raising=False)

    class _TestConfig(Config):
        BASE_DIR = tmp_path
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODEL_DIR = tmp_path / "models"
        ONNX_DIR = MODEL_DIR / "onnx"
        SUPPORT_DIR = MODEL_DIR / "support"
        CACHE_DIR = MODEL_DIR / "cache"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'test.db'}"

    create_app(_TestConfig)
    assert _TestConfig.CACHE_DIR.is_dir()
    assert Path(os.environ["HF_HOME"]) == _TestConfig.CACHE_DIR
    assert Path(os.environ["TORCH_HOME"]) == _TestConfig.CACHE_DIR
    assert Path(os.environ["TIMM_CACHE_DIR"]) == _TestConfig.CACHE_DIR
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_winclip_runner_raises_actionable_error_on_cache_miss(monkeypatch, tmp_path):
    import torch
    import app.ml_models as ml_models

    def _fail_winclip(*args, **kwargs):
        raise OSError("LocalEntryNotFoundError: offline mode enabled")

    monkeypatch.setattr(ml_models, "WinClipModel", _fail_winclip)

    try:
        ml_models.WinClipFewShotRunner(
            device=torch.device("cpu"),
            cache_dir=tmp_path / "cache",
        )
        assert False, "Expected RuntimeError on cache miss"
    except RuntimeError as exc:
        msg = str(exc)
        assert "warm_winclip_cache.py" in msg
        assert "ONLINE_CACHE_WARMUP=1" in msg


def test_resolve_port_defaults_and_env_override(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert run_module.resolve_port() == 5000

    monkeypatch.setenv("PORT", "7860")
    assert run_module.resolve_port() == 7860

    monkeypatch.setenv("PORT", "")
    assert run_module.resolve_port() == 5000


def test_config_database_uri_respects_data_dir_and_database_url(monkeypatch, tmp_path):
    import importlib
    import app.config as config_module

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    reloaded = importlib.reload(config_module)
    try:
        assert reloaded.Config.SQLALCHEMY_DATABASE_URI == f"sqlite:///{tmp_path / 'fabric_inspection.db'}"

        monkeypatch.setenv("DATABASE_URL", "sqlite:///custom.db")
        reloaded = importlib.reload(config_module)
        assert reloaded.Config.SQLALCHEMY_DATABASE_URI == "sqlite:///custom.db"
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


def test_get_bundle_dir_and_get_app_dir_normal_and_frozen(monkeypatch, tmp_path):
    import sys
    import app.config as config_module

    repo_root = Path(config_module.__file__).resolve().parent.parent
    assert config_module.get_bundle_dir() == repo_root
    assert config_module.get_app_dir() == repo_root

    meipass_dir = tmp_path / "_MEIPASS"
    meipass_dir.mkdir(parents=True, exist_ok=True)
    exe_path = tmp_path / "dist" / "FabricQC" / "FabricQC.exe"
    exe_path.parent.mkdir(parents=True, exist_ok=True)
    exe_path.write_bytes(b"")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_path))

    assert config_module.get_bundle_dir() == meipass_dir.resolve()
    assert config_module.get_app_dir() == exe_path.resolve().parent


def test_create_app_uses_bundle_dir_for_templates_and_static(monkeypatch, tmp_path):
    from app import create_app
    import app as app_pkg

    bundle_root = tmp_path / "bundle"
    (bundle_root / "app" / "templates").mkdir(parents=True, exist_ok=True)
    (bundle_root / "app" / "static").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app_pkg, "get_bundle_dir", lambda: bundle_root)

    class _TestConfig(Config):
        BASE_DIR = tmp_path
        DATA_DIR = tmp_path
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODEL_DIR = tmp_path / "models"
        ONNX_DIR = MODEL_DIR / "onnx"
        SUPPORT_DIR = MODEL_DIR / "support"
        CACHE_DIR = MODEL_DIR / "cache"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'test.db'}"

    flask_app = create_app(_TestConfig)
    assert Path(flask_app.template_folder) == bundle_root / "app" / "templates"
    assert Path(flask_app.static_folder) == bundle_root / "app" / "static"


def test_find_available_port_prefers_requested_and_falls_back():
    import socket
    import desktop_app

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        busy_port = occupied.getsockname()[1]

        fallback_port = desktop_app.find_available_port(preferred=busy_port, host="127.0.0.1")
        assert fallback_port != busy_port
        assert 1024 <= fallback_port <= 65535

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    assert desktop_app.find_available_port(preferred=free_port, host="127.0.0.1") == free_port


def test_ml_model_manager_skips_legacy_patchcore_when_shared_banks_exist(monkeypatch, tmp_path):
    import app.ml_models as ml_models

    model_dir = tmp_path / "models"
    onnx_dir = model_dir / "onnx"
    banks_dir = model_dir / "banks"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    (onnx_dir / "patchcore_backbone_wrn50.onnx").write_bytes(b"backbone")
    (onnx_dir / "patchcore_woven.onnx").write_bytes(b"legacy-woven")
    (onnx_dir / "patchcore_knitted.onnx").write_bytes(b"legacy-knitted")
    (banks_dir / "woven.npz").write_bytes(b"bank-woven")
    (banks_dir / "knitted.npz").write_bytes(b"bank-knitted")

    loaded_legacy: list[str] = []
    monkeypatch.setattr(ml_models.MLModelManager, "_load_fabric_classifier", lambda self: None)
    monkeypatch.setattr(ml_models.MLModelManager, "_load_pattern_classifier", lambda self, ft: None)
    monkeypatch.setattr(ml_models.MLModelManager, "_load_pattern_anomaly_models", lambda self: {})
    monkeypatch.setattr(ml_models.MLModelManager, "_load_knitted_proto_classifier", lambda self: None)
    monkeypatch.setattr(ml_models.MLModelManager, "_load_woven_proto_classifier", lambda self: None)
    monkeypatch.setattr(
        ml_models.MLModelManager,
        "_load_patchcore_model",
        lambda self, ft: loaded_legacy.append(ft) or "loaded",
    )

    mgr = ml_models.MLModelManager(model_dir)
    assert loaded_legacy == []
    assert mgr.patchcore_models == {"woven": None, "knitted": None}
