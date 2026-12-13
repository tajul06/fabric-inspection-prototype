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
