"""Cross-platform desktop launcher for Fabric-QC (pywebview with browser fallback)."""

from __future__ import annotations

import logging
import socket
import threading
import time
import urllib.request
import webbrowser

from app import create_app
from app.config import configure_offline_cache_env, get_app_dir

logger = logging.getLogger(__name__)


def find_available_port(preferred: int = 5000, host: str = "127.0.0.1") -> int:
    """Return `preferred` if bindable on `host`, otherwise allocate an ephemeral port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, preferred))
            return preferred
        except OSError:
            pass

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as ephemeral:
        ephemeral.bind((host, 0))
        return int(ephemeral.getsockname()[1])


def wait_for_server(url: str, timeout: float = 30.0, interval: float = 0.2) -> bool:
    """Poll `url` until an HTTP 200 response is received or `timeout` expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(interval)
    return False


def _start_flask_server(host: str, port: int) -> threading.Thread:
    app = create_app()
    if app.config.get("PREWARM_MODELS"):
        with app.app_context():
            from app.routes.main import get_model_manager

            mgr = get_model_manager()
            if hasattr(mgr, "prewarm"):
                mgr.prewarm()

    def _run() -> None:
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)

    thread = threading.Thread(target=_run, name="fabric-qc-flask", daemon=True)
    thread.start()
    return thread


def launch_desktop() -> None:
    """Start the local Flask server and open Fabric-QC in pywebview or the default browser."""
    app_dir = get_app_dir()
    configure_offline_cache_env(app_dir / "models" / "cache")

    host = "127.0.0.1"
    port = find_available_port(preferred=5000, host=host)
    base_url = f"http://{host}:{port}"

    _start_flask_server(host, port)
    wait_for_server(f"{base_url}/health", timeout=30.0)

    try:
        import webview

        webview.create_window(
            "Fabric-QC — Automated Textile Inspection",
            base_url,
            width=1440,
            height=900,
            resizable=True,
        )
        webview.start()
        return
    except Exception as exc:
        logger.warning("pywebview unavailable (%s); falling back to system browser", exc)

    webbrowser.open(base_url)
    stop_event = threading.Event()
    try:
        stop_event.wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    launch_desktop()
