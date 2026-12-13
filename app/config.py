import os
import sys
from pathlib import Path


def get_bundle_dir() -> Path:
    """Resolve read-only bundled asset root (PyInstaller _MEIPASS when frozen, else repo root)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_app_dir() -> Path:
    """Resolve writable runtime root (executable parent when frozen, else repo root)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resolve_base_dir() -> Path:
    """Resolve external application root, supporting PyInstaller --onefile/--onedir."""
    return get_app_dir()


def configure_offline_cache_env(cache_dir: Path | str) -> Path:
    """Create the local ML hub cache directory and configure offline env defaults."""
    resolved_cache = Path(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    cache_str = str(resolved_cache)

    os.environ.setdefault("HF_HOME", cache_str)
    os.environ.setdefault("TORCH_HOME", cache_str)
    os.environ.setdefault("TIMM_CACHE_DIR", cache_str)

    if os.getenv("ONLINE_CACHE_WARMUP") != "1":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    return resolved_cache


class Config:
    BASE_DIR = resolve_base_dir()
    DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR)

    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL") or f"sqlite:///{DATA_DIR / 'fabric_inspection.db'}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024

    UPLOAD_FOLDER = BASE_DIR / "uploads"
    PROCESSED_FOLDER = BASE_DIR / "processed"
    MODEL_DIR = BASE_DIR / "models"
    ONNX_DIR = MODEL_DIR / "onnx"
    SUPPORT_DIR = MODEL_DIR / "support"
    CACHE_DIR = MODEL_DIR / "cache"

    ADMIN_PIN = os.getenv("ADMIN_PIN", "1234")
    PREWARM_MODELS = os.getenv("PREWARM_MODELS", "1") == "1"

    ALLOWED_EXTENSIONS = {
        "png",
        "jpg",
        "jpeg",
        "bmp",
        "tif",
        "tiff",
        "webp",
    }
