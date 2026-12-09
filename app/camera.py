from __future__ import annotations

import logging
import threading
from typing import Callable, Iterator

import cv2
import numpy as np
from flask import current_app, has_app_context

logger = logging.getLogger(__name__)


class CameraWorker:
    """Background OpenCV capture worker that continuously drains frames."""

    def __init__(self, capture_factory: Callable[[int | str], object] = cv2.VideoCapture) -> None:
        self._capture_factory = capture_factory
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: object | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._latest_frame: np.ndarray | None = None
        self._last_error: str | None = None

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(self, source: int | str = 0) -> bool:
        with self._lifecycle_lock:
            self._stop_locked()

            cap = None
            try:
                cap = self._capture_factory(source)
                if cap is None or not cap.isOpened():
                    self._release_capture(cap)
                    with self._lock:
                        self._last_error = f"Unable to open camera source {source!r}."
                    return False

                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    logger.debug("Camera capture does not support CAP_PROP_BUFFERSIZE")

                ok, frame = cap.read()
                if not ok or frame is None:
                    self._release_capture(cap)
                    with self._lock:
                        self._latest_frame = None
                        self._last_error = f"Camera source {source!r} returned no initial frame."
                    return False

                self._stop_event.clear()
                thread = threading.Thread(
                    target=self._drain_loop,
                    args=(cap,),
                    name="CameraWorkerDrain",
                    daemon=True,
                )
                with self._lock:
                    self._cap = cap
                    self._thread = thread
                    self._latest_frame = frame.copy()
                    self._last_error = None
                    self._running = True

                thread.start()
                return True
            except Exception as exc:
                logger.exception("Failed to start camera source %r: %s", source, exc)
                self._release_capture(cap)
                with self._lock:
                    self._cap = None
                    self._thread = None
                    self._running = False
                    self._latest_frame = None
                    self._last_error = str(exc)
                return False

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._running = False

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

        with self._lock:
            cap = self._cap
            self._cap = None
            self._thread = None
            self._running = False
            self._latest_frame = None

        self._release_capture(cap)

    def get_latest_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def get_latest_jpeg(self, quality: int = 85) -> bytes | None:
        frame = self.get_latest_frame()
        if frame is None:
            return None

        clamped_quality = max(1, min(int(quality), 100))
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, clamped_quality],
        )
        if not ok:
            return None
        return encoded.tobytes()

    def mjpeg_generator(self, fps: float = 30.0) -> Iterator[bytes]:
        interval = 1.0 / max(float(fps), 1.0)
        while self.is_running():
            jpeg = self.get_latest_jpeg()
            if jpeg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            if self._stop_event.wait(interval):
                break

    def _drain_loop(self, cap: object) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    ok, frame = cap.read()
                except Exception as exc:
                    logger.warning("Camera read failed: %s", exc)
                    with self._lock:
                        self._last_error = str(exc)
                    break

                if not ok or frame is None:
                    with self._lock:
                        self._last_error = "Camera stream disconnected."
                    break

                with self._lock:
                    self._latest_frame = frame.copy()
        finally:
            self._stop_event.set()
            with self._lock:
                if self._cap is cap:
                    self._cap = None
                self._running = False
                self._latest_frame = None
            self._release_capture(cap)

    @staticmethod
    def _release_capture(cap: object | None) -> None:
        if cap is None:
            return
        try:
            cap.release()
        except Exception:
            logger.debug("Ignoring error while releasing camera capture", exc_info=True)


_worker_init_lock = threading.Lock()
_default_worker: CameraWorker | None = None


def get_camera_worker() -> CameraWorker:
    """Return the active CameraWorker instance (app-scoped when inside Flask app context)."""
    if has_app_context():
        with _worker_init_lock:
            worker = current_app.extensions.get("camera_worker")
            if worker is None:
                worker = CameraWorker()
                current_app.extensions["camera_worker"] = worker
            return worker

    global _default_worker
    with _worker_init_lock:
        if _default_worker is None:
            _default_worker = CameraWorker()
        return _default_worker
