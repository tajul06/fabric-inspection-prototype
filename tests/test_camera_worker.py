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
    assert worker.get_latest_frame() is None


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
    assert worker.get_latest_frame() is None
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


def test_camera_worker_concurrent_start_and_stop_do_not_leak_captures():
    import threading
    import time

    captures = []
    first_entered = threading.Event()
    allow_first_finish = threading.Event()
    active_opens = 0
    max_concurrent_opens = 0
    counter_lock = threading.Lock()

    def factory(src):
        nonlocal active_opens, max_concurrent_opens
        with counter_lock:
            active_opens += 1
            max_concurrent_opens = max(max_concurrent_opens, active_opens)
        try:
            if src == 0:
                first_entered.set()
                assert allow_first_finish.wait(timeout=2.0)
            cap = FakeCapture(opened=True)
            captures.append(cap)
            return cap
        finally:
            with counter_lock:
                active_opens -= 1

    worker = CameraWorker(capture_factory=factory)
    results = []

    t1 = threading.Thread(target=lambda: results.append(worker.start(0)))
    t1.start()
    assert first_entered.wait(timeout=2.0)

    t2 = threading.Thread(target=lambda: results.append(worker.start(1)))
    t2.start()

    # Give t2 a moment to contend on start() while t1 is still opening capture 0.
    time.sleep(0.02)
    allow_first_finish.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    worker.stop()

    assert results == [True, True]
    assert max_concurrent_opens == 1
    assert len(captures) == 2
    assert all(cap.released for cap in captures)
    assert worker.is_running() is False


def test_get_camera_worker_is_thread_safe_in_app_context(app, monkeypatch):
    import threading
    import time

    created = []

    class SlowCameraWorker(CameraWorker):
        def __init__(self, *args, **kwargs):
            time.sleep(0.05)
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr("app.camera.CameraWorker", SlowCameraWorker)

    barrier = threading.Barrier(2)
    results = []

    def resolve():
        with app.app_context():
            barrier.wait(timeout=2.0)
            results.append(get_camera_worker())

    threads = [threading.Thread(target=resolve) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)

    assert len(created) == 1
    assert len(results) == 2
    assert results[0] is results[1]


def test_inspect_latest_returns_503_when_worker_not_running(client, monkeypatch):
    class StoppedWorkerWithStaleFrame:
        def is_running(self):
            return False

        def get_latest_frame(self):
            return np.zeros((48, 64, 3), dtype=np.uint8)

    monkeypatch.setattr("app.routes.main.get_camera_worker", lambda: StoppedWorkerWithStaleFrame())
    res = client.post("/api/inspect_latest", json={"roll_id": "ROLL-STOPPED"})
    assert res.status_code == 503
