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
