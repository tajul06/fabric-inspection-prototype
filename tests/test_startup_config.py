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
