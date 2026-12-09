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
    cache_dir = str(Path(base_dir) / "models" / "cache")
    os.environ["HF_HOME"] = cache_dir
    os.environ["TORCH_HOME"] = cache_dir
    os.environ["TIMM_CACHE_DIR"] = cache_dir

    if os.getenv("ONLINE_CACHE_WARMUP") != "1":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


configure_offline_env(get_base_dir())

from app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    if app.config.get("PREWARM_MODELS"):
        with app.app_context():
            from app.routes.main import get_model_manager

            mgr = get_model_manager()
            if hasattr(mgr, "prewarm"):
                mgr.prewarm()
    waitress.serve(app, host="0.0.0.0", port=5000, threads=4)
