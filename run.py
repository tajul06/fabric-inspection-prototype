import os
import sys
from pathlib import Path

import waitress


def get_base_dir() -> Path:
    """Resolve the application root directory, supporting PyInstaller --onefile."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def configure_offline_env(base_dir: Path) -> None:
    """Pin ML hub caches under models/cache and enable offline mode unless warming up."""
    cache_path = Path(base_dir) / "models" / "cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_dir = str(cache_path)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("TORCH_HOME", cache_dir)
    os.environ.setdefault("TIMM_CACHE_DIR", cache_dir)

    if os.getenv("ONLINE_CACHE_WARMUP") != "1":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


configure_offline_env(get_base_dir())

from app import create_app  # noqa: E402

app = create_app()

def resolve_port(default: int = 5000) -> int:
    """Resolve listening port from the PORT environment variable."""
    raw = (os.getenv("PORT") or "").strip()
    return int(raw) if raw else default


if __name__ == "__main__":
    if app.config.get("PREWARM_MODELS"):
        with app.app_context():
            from app.routes.main import get_model_manager

            mgr = get_model_manager()
            if hasattr(mgr, "prewarm"):
                mgr.prewarm()
    waitress.serve(app, host="0.0.0.0", port=resolve_port(), threads=4)
