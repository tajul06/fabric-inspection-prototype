import numpy as np

from app.camera import CameraWorker, get_camera_worker


class FakeCapture:
    def __init__(self, opened=True, fail_after=None):
        self._opened = opened
        self._fail_after = fail_after
        self._reads = 0
        self.released = False
        self.props = {}

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        self.props[prop] = val
        return True

    def read(self):
        if not self._opened:
            return False, None
        self._reads += 1
        if self._fail_after is not None and self._reads > self._fail_after:
            return False, None
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 1] = 128
        return True, frame

    def release(self):
        self.released = True


def test_camera_worker_starts_drains_and_stops():
    worker = CameraWorker(capture_factory=lambda src: FakeCapture(opened=True))
    assert worker.start(0) is True
    assert worker.is_running() is True
    frame = worker.get_latest_frame()
    assert frame is not None and frame.shape == (48, 64, 3)
    worker.stop()
    assert worker.is_running() is False


def test_camera_worker_returns_503_when_unavailable(client, monkeypatch):
    monkeypatch.setattr(
        "app.routes.main.get_camera_worker",
        lambda: CameraWorker(capture_factory=lambda s: FakeCapture(opened=False)),
    )
    res = client.post("/api/camera/start", json={"source": 99})
    assert res.status_code == 503
    data = res.get_json()
    assert data["available"] is False


def test_camera_worker_sets_buffer_size_and_encodes_jpeg():
    import cv2

    captures = []

    def factory(src):
        cap = FakeCapture(opened=True)
        captures.append(cap)
        return cap

    worker = CameraWorker(capture_factory=factory)
    assert worker.get_latest_jpeg() is None
    assert worker.start(0) is True
    try:
        assert captures[0].props.get(cv2.CAP_PROP_BUFFERSIZE) == 1
        jpeg = worker.get_latest_jpeg(quality=80)
        assert jpeg is not None
        assert jpeg[:2] == b"\xff\xd8"
        assert jpeg[-2:] == b"\xff\xd9"
    finally:
        worker.stop()
    assert captures[0].released is True


def test_camera_worker_handles_initial_read_failure():
    cap = FakeCapture(opened=True, fail_after=0)
    worker = CameraWorker(capture_factory=lambda src: cap)
    assert worker.start(0) is False
    assert worker.is_running() is False
    assert worker.get_latest_frame() is None
    assert cap.released is True


def test_camera_worker_stops_cleanly_on_midstream_disconnect():
    import time

    cap = FakeCapture(opened=True, fail_after=2)
    worker = CameraWorker(capture_factory=lambda src: cap)
    assert worker.start(0) is True

    deadline = time.monotonic() + 2.0
    while worker.is_running() and time.monotonic() < deadline:
        time.sleep(0.01)

    assert worker.is_running() is False
    assert cap.released is True


def test_camera_worker_mjpeg_generator_yields_boundary_frames():
    worker = CameraWorker(capture_factory=lambda src: FakeCapture(opened=True))
    assert worker.start(0) is True
    gen = worker.mjpeg_generator(fps=60.0)
    chunk = next(gen)
    assert chunk.startswith(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
    assert b"\xff\xd8" in chunk
    assert chunk.endswith(b"\r\n")
    worker.stop()
    assert list(gen) == []


def test_camera_routes_start_stream_and_stop(client, monkeypatch):
    worker = CameraWorker(capture_factory=lambda s: FakeCapture(opened=True))
    monkeypatch.setattr("app.routes.main.get_camera_worker", lambda: worker)

    res_start = client.post("/api/camera/start", json={"source": 0})
    assert res_start.status_code == 200
    assert res_start.get_json() == {"available": True}

    res_stream = client.get("/api/camera/stream")
    assert res_stream.status_code == 200
    assert "multipart/x-mixed-replace" in res_stream.content_type
    assert "boundary=frame" in res_stream.content_type
    first_chunk = next(res_stream.response)
    assert b"--frame\r\n" in first_chunk
    res_stream.close()

    res_stop = client.post("/api/camera/stop")
    assert res_stop.status_code == 200
    assert res_stop.get_json() == {"running": False}
    assert worker.is_running() is False

    res_stream_closed = client.get("/api/camera/stream")
    assert res_stream_closed.status_code == 503
    assert res_stream_closed.get_json()["available"] is False


def test_get_camera_worker_returns_camera_worker_instance(app):
    w1 = get_camera_worker()
    w2 = get_camera_worker()
    assert isinstance(w1, CameraWorker)
    assert w1 is w2
