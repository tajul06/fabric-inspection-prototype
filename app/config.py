import os
import sys
from pathlib import Path


def resolve_base_dir() -> Path:
    """Resolve external application root, supporting PyInstaller --onefile."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


class Config:
    BASE_DIR = resolve_base_dir()

    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{BASE_DIR / 'fabric_inspection.db'}"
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
