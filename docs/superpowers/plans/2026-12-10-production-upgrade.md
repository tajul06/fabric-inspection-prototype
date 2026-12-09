# Fabric Inspection System — Production Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transition the Fabric Inspection Prototype into an offline-ready, ISA-101 factory-floor inspection system with continuous camera streaming, Waitress + async JSON APIs, roll-linked SQLite logging, ML latency/offline optimizations, and server-side ONNX Runtime inference.

**Architecture:** Unified 3-tab vanilla HTML/CSS/JS HMI served at `/` with zero external CDNs, backed by a Waitress-hosted Flask app. A thread-safe `CameraWorker` streams MJPEG and feeds `/api/inspect_latest` (with `getUserMedia` + `/api/inspect` fallback and an Auto-Stride timer), while `MLModelManager` adds per-roll model locking, lazy `WinClipModel`, local `models/cache/` offline pinning, and an ONNX-first / PyTorch-fallback inference runner.

**Tech Stack:** Python 3.12 (`uv` + `.venv`), Flask 3.1, Waitress, Flask-SQLAlchemy / SQLite, OpenCV, NumPy, PyTorch / torchvision / timm / anomalib, `onnxruntime`, Vanilla HTML5/CSS3/ES6.

**Spec:** [docs/superpowers/specs/2026-12-10-production-upgrade-design.md](file:///f:/Fabric%20Inspect/fabric-inspection-prototype/docs/superpowers/specs/2026-12-10-production-upgrade-design.md)

## Global Constraints
- **Python Environment:** Python 3.12 in local `.venv` managed strictly via `uv` (`uv pip install --python .venv\Scripts\python.exe ...`). Never use bare `pip` or install outside `.venv`.
- **Offline Factory Floor:** Zero external CDN dependencies in `app/templates/` or `app/static/`. Set `HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR` to `models/cache/` and `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` at the top of `run.py` before ML imports.
- **ONNX Scope:** Server-side `onnxruntime` inference only; ONNX export is done externally in the training notebook.
- **Externalized Models:** Keep `models/` (`models/onnx/`, `models/cache/`, `models/support/`) outside PyInstaller `main.exe`.
- **Verification:** Always run `.venv\Scripts\python.exe -m pytest` after code or dependency changes.

## Review Focus
1. **Auto-Stride `Roll Speed <= 0` or `FOV Height <= 0`:** Must never produce `Infinity`/`NaN` `setInterval` delays; validate/clamp and block Auto-Stride activation with a toast/status message (Task 7).
2. **Camera unavailable or mid-stream disconnect:** `CameraWorker.start()` failure must return clean JSON `available: false` (HTTP 503) so the frontend switches to `getUserMedia` without crashing Waitress (Task 3).
3. **Corrupt or missing `.onnx` file:** `OnnxInferenceRunner` must catch `onnxruntime` load errors, log a warning, and fall back to PyTorch `.pth`/`.ckpt` (Task 4).
4. **Legacy `"Accept"` rows in existing SQLite DB:** Read paths (`/api/history`, `/api/export_csv`) must normalize `"Accept"` -> `"PASS"` so Dashboard KPIs and filters remain accurate (Task 6).
5. **Pass-frame purge on missing files:** `four_point_score == 0` image cleanup must use `unlink(missing_ok=True)` so missing files never raise after DB commit (Task 6).

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `run.py` | Pin offline cache env vars (`HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`), pre-warm models, serve via `waitress.serve(..., threads=4)` |
| `app/config.py` | Add `ADMIN_PIN`, `ONNX_DIR`, `SUPPORT_DIR`, `CACHE_DIR`, `PREWARM_MODELS` config keys |
| `app/__init__.py` | Run lightweight SQLite `ALTER TABLE` migration for `InspectionRecord` on startup |
| `app/models.py` | Add `roll_id`, `order_id`, `profile_id`, `four_point_penalty` to `InspectionRecord` |
| `app/utils.py` | Update `compute_four_point_score()` for `PASS`/`HOLD`/`REJECT`, `mask_threshold`, `min_component_area`, plus `normalize_decision_label()` |
| `app/camera.py` | New `CameraWorker` singleton (`CAP_PROP_BUFFERSIZE=1`, daemon drain thread, JPEG frame encoder) |
| `app/onnx_runner.py` | New `OnnxInferenceRunner` (`onnxruntime` session loader, ImageNet & `[0,1]` NumPy preprocessors, pure-NumPy ProtoNet distance) |
| `app/ml_models.py` | Lazy `WinClipModel`, ONNX-first / PyTorch-fallback integration, per-roll `(fabric, pattern)` lock cache, `prewarm()`, `models/support/` + legacy support discovery |
| `app/adapters/ml_model_manager_adapter.py` | Pass `roll_id` / profile lock options through `inspect()` |
| `app/routes/inspection_helpers.py` | Async inspection execution, `FabricProfile` threshold override, `four_point_score == 0` image purge, JSON payload builder |
| `app/routes/main.py` | Serve `index.html` at `/`, `/api/camera/*`, `/api/inspect_latest`, `/api/inspect`, `/api/support/add`, `/api/history`, `/api/export_csv`, `/api/admin/unlock` |
| `app/routes/profiles.py` | Add `GET/POST /api/profiles` JSON endpoints |
| `app/templates/index.html` | Unified 3-tab ISA-101 HMI shell (zero CDNs) |
| `app/static/css/hmi.css` | ISA-101 grayscale-first light styles |
| `app/static/js/inspection.js` | Live camera (`MJPEG` + `getUserMedia` fallback), Auto-Stride loop + `inFlight` lock + `SPACE` handler, heatmap/probe, WinCLIP stepper, HITL bar |
| `app/static/js/dashboard.js` | KPI cards, distribution bars, history table filtering, CSV export |
| `app/static/js/admin.js` | PIN gate, Fabric Profiles CRUD, Prototypical Network support upload/counts |
| `build_cpu.bat`, `build_cuda.bat`, `main.spec` | PyInstaller packaging keeping `models/` external |

---

### Task 1: Config, Offline Cache Pinning, Waitress Entrypoint & Dependencies

**Files:**
- Modify: `requirement_cpu1.txt`, `requirements_cpu.txt`, `requirements_cuda.txt`
- Modify: `app/config.py:1-25`
- Modify: `run.py:1-6`
- Test: `tests/test_startup_config.py`

**Interfaces:**
- Produces: `Config.ADMIN_PIN: str`, `Config.ONNX_DIR: Path`, `Config.SUPPORT_DIR: Path`, `Config.CACHE_DIR: Path`, `Config.PREWARM_MODELS: bool`, `run.configure_offline_env(base_dir: Path) -> None`

- [ ] **Step 1: Write the failing test**

```python
import os
from pathlib import Path

from app.config import Config
import run as run_module


def test_config_exposes_production_paths_and_pin():
    assert hasattr(Config, "ADMIN_PIN")
    assert Config.ONNX_DIR == Config.BASE_DIR / "models" / "onnx"
    assert Config.SUPPORT_DIR == Config.BASE_DIR / "models" / "support"
    assert Config.CACHE_DIR == Config.BASE_DIR / "models" / "cache"


def test_configure_offline_env_sets_cache_and_offline_flags(monkeypatch, tmp_path):
    for key in ("HF_HOME", "TORCH_HOME", "TIMM_CACHE_DIR", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    run_module.configure_offline_env(tmp_path)
    assert Path(os.environ["HF_HOME"]) == tmp_path / "models" / "cache"
    assert Path(os.environ["TORCH_HOME"]) == tmp_path / "models" / "cache"
    assert Path(os.environ["TIMM_CACHE_DIR"]) == tmp_path / "models" / "cache"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_startup_config.py -v`
Expected: FAIL with `AttributeError` on `Config.ADMIN_PIN` / `run_module.configure_offline_env`.

- [ ] **Step 3: Install `waitress` and `onnxruntime` into `.venv` and update requirements files**

Run: `uv pip install --python .venv\Scripts\python.exe waitress onnxruntime`
Add `waitress` and `onnxruntime` to `requirement_cpu1.txt`, `requirements_cpu.txt`, and `requirements_cuda.txt` (`onnxruntime-gpu` or `onnxruntime` note in CUDA).

- [ ] **Step 4: Update `app/config.py` and `run.py`**

In `app/config.py`: add `ADMIN_PIN = os.getenv("ADMIN_PIN", "1234")`, `ONNX_DIR = MODEL_DIR / "onnx"`, `SUPPORT_DIR = MODEL_DIR / "support"`, `CACHE_DIR = MODEL_DIR / "cache"`, `PREWARM_MODELS = os.getenv("PREWARM_MODELS", "1") == "1"`.
In `run.py`: define `configure_offline_env(base_dir: Path) -> None` setting `HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `HF_HUB_OFFLINE`, and `TRANSFORMERS_OFFLINE` before importing `app`; in `__main__`, call `waitress.serve(app, host="0.0.0.0", port=5000, threads=4)` after optional `prewarm()`.

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_startup_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add requirement_cpu1.txt requirements_cpu.txt requirements_cuda.txt app/config.py run.py tests/test_startup_config.py
git commit -m "chore: add waitress/onnxruntime deps, offline cache pinning, and production config"
```

---

### Task 2: SQLite Roll-Linked Schema, Auto-Migration, Decision Labels & Profile Threshold Scoring

**Files:**
- Modify: `app/models.py:9-26`
- Modify: `app/__init__.py:10-24`
- Modify: `app/utils.py:158-232`
- Test: `tests/test_schema_and_scoring.py`

**Interfaces:**
- Produces:
  - `InspectionRecord.roll_id: str | None`, `InspectionRecord.order_id: str | None`, `InspectionRecord.profile_id: int | None`, `InspectionRecord.four_point_penalty: int`
  - `migrate_sqlite_schema(db_engine) -> None` in `app/__init__.py`
  - `normalize_decision_label(decision: str) -> str` in `app/utils.py`
  - `compute_four_point_score(anomaly_map, fabric_width_cm=None, fabric_height_cm=None, anomaly_mask=None, mask_threshold=0.60, min_component_area=0.0) -> tuple[int, str, list[dict[str, Any]]]`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from sqlalchemy import inspect, text

from app import create_app, migrate_sqlite_schema
from app.models import db
from app.utils import compute_four_point_score, normalize_decision_label


def test_compute_four_point_score_uses_pass_hold_reject_and_profile_thresholds():
    amap = np.zeros((100, 100), dtype=np.float32)
    amap[10:15, 10:15] = 0.80  # area_ratio = 0.0025 -> 2 pts

    pts, decision, defects = compute_four_point_score(amap, mask_threshold=0.60, min_component_area=0.001)
    assert pts == 2
    assert decision == "PASS"
    assert len(defects) == 1

    # High min_component_area filters out small defect
    pts_filtered, dec_filtered, defects_filtered = compute_four_point_score(
        amap, mask_threshold=0.60, min_component_area=0.01
    )
    assert pts_filtered == 0
    assert dec_filtered == "PASS"
    assert defects_filtered == []


def test_normalize_decision_label_maps_legacy_accept():
    assert normalize_decision_label("Accept") == "PASS"
    assert normalize_decision_label("Hold") == "HOLD"
    assert normalize_decision_label("Reject") == "REJECT"


def test_sqlite_migration_adds_roll_columns(tmp_path):
    class TempCfg:
        SECRET_KEY = "test"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'legacy.db'}"
        SQLALCHEMY_TRACK_MODIFICATIONS = False
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODEL_DIR = tmp_path / "models"

    app = create_app(TempCfg)
    with app.app_context():
        cols = {c["name"] for c in inspect(db.engine).get_columns("inspection_records")}
        assert {"roll_id", "order_id", "profile_id", "four_point_penalty"}.issubset(cols)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_schema_and_scoring.py -v`
Expected: FAIL (`normalize_decision_label` missing, `"Accept"` != `"PASS"`, missing columns).

- [ ] **Step 3: Update `app/models.py`, `app/__init__.py`, and `app/utils.py`**

- In `app/models.py`: add `roll_id = db.Column(db.String(64), index=True, nullable=True)`, `order_id = db.Column(db.String(64), nullable=True)`, `profile_id = db.Column(db.Integer, db.ForeignKey("fabric_profiles.id"), nullable=True)`, `four_point_penalty = db.Column(db.Integer, nullable=False, default=0)`.
- In `app/__init__.py`: implement `migrate_sqlite_schema(engine)` using `PRAGMA table_info(inspection_records)` and `ALTER TABLE inspection_records ADD COLUMN ...` for any missing columns; call it in `create_app()` right after `db.create_all()`.
- In `app/utils.py`: add `normalize_decision_label(decision: str) -> str` (`"accept"` -> `"PASS"`, `"hold"` -> `"HOLD"`, `"reject"` -> `"REJECT"`, `"pass"` -> `"PASS"`). Update `compute_four_point_score()` to accept `mask_threshold: float = 0.60, min_component_area: float = 0.0`, skip components with `area_ratio < min_component_area` when `min_component_area > 0`, and return `"PASS"` (`<= 4`), `"HOLD"` (`5–8`), `"REJECT"` (`> 8`).
- Update any existing unit tests in `tests/test_utils_minimal.py` / `tests/test_bugfixes.py` that asserted `"Accept"`/`"Hold"`/`"Reject"` to expect `"PASS"`/`"HOLD"`/`"REJECT"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_schema_and_scoring.py tests/test_utils_minimal.py tests/test_bugfixes.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/models.py app/__init__.py app/utils.py tests/test_schema_and_scoring.py tests/test_utils_minimal.py tests/test_bugfixes.py
git commit -m "feat: add roll-linked SQLite migration, PASS/HOLD/REJECT scoring, and profile thresholds"
```

---

### Task 3: OpenCV Background `CameraWorker` & Camera Endpoints

**Files:**
- Create: `app/camera.py`
- Modify: `app/routes/main.py`
- Test: `tests/test_camera_worker.py`

**Interfaces:**
- Produces:
  - `CameraWorker(capture_factory=cv2.VideoCapture)` with `start(source: int | str = 0) -> bool`, `stop() -> None`, `is_running() -> bool`, `get_latest_frame() -> np.ndarray | None`, `get_latest_jpeg(quality: int = 85) -> bytes | None`, `mjpeg_generator(fps: float = 30.0)`
  - `get_camera_worker() -> CameraWorker`
  - Routes: `POST /api/camera/start`, `POST /api/camera/stop`, `GET /api/camera/stream`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np

from app.camera import CameraWorker


class FakeCapture:
    def __init__(self, opened=True):
        self._opened = opened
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
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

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


def test_camera_worker_returns_false_when_unavailable(client):
    res = client.post("/api/camera/start", json={"source": 99})
    assert res.status_code in (200, 503)
    data = res.get_json()
    assert "available" in data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_camera_worker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.camera'`.

- [ ] **Step 3: Implement `app/camera.py` and camera routes in `app/routes/main.py`**

- In `app/camera.py`: implement `CameraWorker` with `threading.Lock`, `cv2.CAP_PROP_BUFFERSIZE = 1`, daemon thread draining frames into `self._latest_frame`, and `mjpeg_generator()` yielding `--frame\r\nContent-Type: image/jpeg\r\n\r\n...`. On `start()`, read one initial frame synchronously so `get_latest_frame()` is immediately populated.
- In `app/routes/main.py`: add `POST /api/camera/start` (returns `200 {"available": true, ...}` on success, `503 {"available": false, "error": ...}` on failure), `POST /api/camera/stop`, and `GET /api/camera/stream` (`Response(..., mimetype="multipart/x-mixed-replace; boundary=frame")`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_camera_worker.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/camera.py app/routes/main.py tests/test_camera_worker.py
git commit -m "feat: add OpenCV background CameraWorker and MJPEG streaming endpoints"
```

---

### Task 4: Server-Side ONNX Runtime Inference & Pure-NumPy ProtoNet Runner

**Files:**
- Create: `app/onnx_runner.py`
- Modify: `app/ml_models.py`
- Test: `tests/test_onnx_runner.py`

**Interfaces:**
- Produces:
  - `preprocess_imagenet_nchw(image_bgr: np.ndarray, size: tuple[int, int] = (224, 224)) -> np.ndarray` (`float32`, `NCHW`, ImageNet mean/std)
  - `preprocess_unit_nchw(image_bgr: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray` (`float32`, `NCHW`, `[0.0, 1.0]`)
  - `OnnxClassifierSession(onnx_path: Path, class_names: list[str])` with `.predict(image_bgr: np.ndarray) -> tuple[str, float]`
  - `OnnxProtoClassifier(onnx_path: Path, support_root: Path, class_order: list[str] | None = None)` with `.predict(image_bgr: np.ndarray) -> tuple[str, float] | None`, `.predict_topk(image_bgr: np.ndarray, k: int = 2) -> list[tuple[str, float]]`, `.reload_support() -> dict[str, int]`
  - `OnnxPatchcoreSession(onnx_path: Path)` with `.predict(image_bgr: np.ndarray) -> tuple[float, np.ndarray]`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
import numpy as np

from app.onnx_runner import (
    OnnxProtoClassifier,
    OnnxPatchcoreSession,
    load_onnx_session_safe,
    preprocess_imagenet_nchw,
    preprocess_unit_nchw,
)


def test_preprocessors_produce_expected_shapes_and_ranges():
    bgr = np.full((120, 160, 3), 255, dtype=np.uint8)
    imagenet_tensor = preprocess_imagenet_nchw(bgr, size=(224, 224))
    unit_tensor = preprocess_unit_nchw(bgr, size=(256, 256))
    assert imagenet_tensor.shape == (1, 3, 224, 224)
    assert imagenet_tensor.dtype == np.float32
    assert unit_tensor.shape == (1, 3, 256, 256)
    assert unit_tensor.dtype == np.float32
    assert np.isclose(unit_tensor.max(), 1.0)


def test_corrupt_onnx_returns_none_gracefully(tmp_path):
    bad_onnx = tmp_path / "broken.onnx"
    bad_onnx.write_bytes(b"not-a-valid-onnx-model")
    assert load_onnx_session_safe(bad_onnx) is None


def test_proto_numpy_distances_predict_closest_class(tmp_path, monkeypatch):
    # Mock embedding extractor to return deterministic vectors per image mean
    support = tmp_path / "support"
    (support / "snag").mkdir(parents=True)
    (support / "hole").mkdir(parents=True)
    import cv2
    cv2.imwrite(str(support / "snag" / "s1.png"), np.full((32, 32, 3), 200, dtype=np.uint8))
    cv2.imwrite(str(support / "hole" / "h1.png"), np.full((32, 32, 3), 20, dtype=np.uint8))

    class FakeSession:
        def get_inputs(self):
            return [type("Inp", (), {"name": "input"})()]
        def run(self, _, feed):
            val = float(feed["input"].mean())
            return [np.array([[val, 0.0]], dtype=np.float32)]

    monkeypatch.setattr("app.onnx_runner.load_onnx_session_safe", lambda p: FakeSession())
    proto = OnnxProtoClassifier(tmp_path / "proto_knitted_backbone.onnx", support)
    topk = proto.predict_topk(np.full((32, 32, 3), 195, dtype=np.uint8), k=2)
    assert topk[0][0] == "snag"
    assert len(topk) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.onnx_runner'`.

- [ ] **Step 3: Implement `app/onnx_runner.py` and wire ONNX-first / PyTorch-fallback into `app/ml_models.py`**

- In `app/onnx_runner.py`: implement `load_onnx_session_safe(onnx_path: Path)` (selecting `CUDAExecutionProvider` if available else `CPUExecutionProvider`, catching exceptions and returning `None` with a warning log), `preprocess_imagenet_nchw`, `preprocess_unit_nchw`, `OnnxClassifierSession`, `OnnxProtoClassifier` (pure NumPy prototype means + Euclidean distances + softmax confidence + `predict_topk`), and `OnnxPatchcoreSession` (returns `(anomaly_score, anomaly_map)`).
- In `app/ml_models.py`: check `models/onnx/` for `fabric_classifier.onnx`, `pattern_woven.onnx`, `pattern_knitted.onnx`, `proto_woven_backbone.onnx`, `proto_knitted_backbone.onnx`, `patchcore_woven.onnx`, `patchcore_knitted.onnx`, and `models/onnx/patchcore_patterns/<pattern_name>.onnx`; use ONNX when present and valid, otherwise fall back to existing PyTorch `.pth`/`.ckpt` loaders.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/onnx_runner.py app/ml_models.py tests/test_onnx_runner.py
git commit -m "feat: add server-side ONNX Runtime runner with pure-NumPy ProtoNet and PyTorch fallback"
```

---

### Task 5: Per-Roll Model Locking, Lazy WinCLIP, Pre-Warming & HITL Support Reload

**Files:**
- Modify: `app/ml_models.py`
- Modify: `app/adapters/ml_model_manager_adapter.py`
- Test: `tests/test_ml_optimizations.py`

**Interfaces:**
- Consumes: `OnnxProtoClassifier` from Task 4
- Produces:
  - `MLModelManager.prewarm() -> None`
  - `MLModelManager.get_roll_lock(roll_id: str) -> tuple[str, str] | None` and `set_roll_lock(roll_id: str, fabric_type: str, pattern_type: str) -> None`
  - `MLModelManager.reload_proto_support(fabric_type: str) -> dict[str, int]`
  - `MLModelManager.get_support_counts() -> dict[str, dict[str, int]]`
  - `MLModelManager.save_support_crop(result_id: str, fabric_type: str, defect_class: str, crop_bgr: np.ndarray) -> Path`
  - `MLModelManagerAdapter.inspect(..., roll_id: str | None = None)` returning `top2_classes: list[dict[str, Any]]` and `proto_crop_bgr` metadata when available

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
import numpy as np

from app.ml_models import MLModelManager


def test_winclip_is_lazy_loaded_not_at_init(tmp_path, monkeypatch):
    called = {"count": 0}
    def fake_winclip(*args, **kwargs):
        called["count"] += 1
        return object()

    monkeypatch.setattr("app.ml_models.WinClipModel", fake_winclip, raising=False)
    mgr = MLModelManager(tmp_path)
    assert called["count"] == 0
    assert getattr(mgr, "winclip_model", None) is None


def test_roll_lock_caches_fabric_and_pattern(tmp_path):
    mgr = MLModelManager(tmp_path)
    assert mgr.get_roll_lock("ROLL-1") is None
    mgr.set_roll_lock("ROLL-1", "knitted", "plain")
    assert mgr.get_roll_lock("ROLL-1") == ("knitted", "plain")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ml_optimizations.py -v`
Expected: FAIL (`get_roll_lock` missing or WinCLIP instantiated at init).

- [ ] **Step 3: Implement lazy WinCLIP, per-roll lock, prewarm, and support-set management**

- Ensure `MLModelManager.__init__` never instantiates `WinClipModel`; instantiate lazily inside WinCLIP inference only when `pattern_mode == "unknown"`.
- Add `_roll_locks: dict[str, tuple[str, str]]`, `get_roll_lock`, `set_roll_lock`, and `prewarm()` (runs a `(224, 224, 3)` dummy BGR array through loaded non-WinCLIP models).
- Support `models/support/<fabric>/<class>/` as canonical support path (with fallback discovery of legacy `"knitten anomaly classifier/support"` and `"woven  anomaly classifier/support"` if present).
- In `MLModelManagerAdapter.inspect(..., roll_id=None)`: reuse `get_roll_lock(roll_id)` when `roll_id` is provided and `fabric_override` is `"auto"`, otherwise classify and store lock; also return `top_predictions` (top-2 list) and `proto_crop_bgr` for HITL.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ml_optimizations.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/ml_models.py app/adapters/ml_model_manager_adapter.py tests/test_ml_optimizations.py
git commit -m "feat: add lazy WinCLIP, per-roll model locking, prewarm, and support-set reload"
```

---

### Task 6: Async JSON Inspection, Pass-Frame Purge, Dashboard History/CSV & Admin PIN APIs

**Files:**
- Modify: `app/routes/inspection_helpers.py`
- Modify: `app/routes/main.py`
- Modify: `app/routes/profiles.py`
- Modify: `app/routes/adapt.py`
- Test: `tests/test_async_apis.py`

**Interfaces:**
- Consumes: `CameraWorker` (Task 3), `InspectionRecord` + `compute_four_point_score` + `normalize_decision_label` (Task 2), `MLModelManagerAdapter` (Task 5)
- Produces:
  - `POST /api/inspect_latest` (pulls from `CameraWorker.get_latest_frame()`)
  - `POST /api/inspect` (accepts multipart `image` blob/file + JSON/form metadata)
  - `POST /api/support/add` (`{result_id, fabric_type, defect_class}`)
  - `GET /api/history` (`?roll_id=&decision=`)
  - `GET /api/export_csv` (`?roll_id=&decision=`)
  - `GET/POST /api/profiles`
  - `POST /api/admin/unlock` (`{pin}`)

- [ ] **Step 1: Write the failing test**

```python
import io
import numpy as np
import cv2

from app.models import InspectionRecord, db


def test_api_inspect_pass_zero_points_purges_images(client, app, monkeypatch):
    buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()

    class StubManager:
        def inspect(self, *args, **kwargs):
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.98,
                "pattern_type": "plain",
                "pattern_confidence": 0.95,
                "anomaly_score": 0.05,
                "anomaly_map": np.zeros((64, 64), dtype=np.float32),
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "normal",
                "anomaly_confidence": 0.99,
                "top_predictions": [("normal", 0.99), ("stain", 0.01)],
                "route_key": "patchcore:woven",
                "proto_crop_bgr": None,
            }

    monkeypatch.setattr("app.routes.main.get_model_manager", lambda: StubManager())
    res = client.post(
        "/api/inspect",
        data={
            "image": (io.BytesIO(buf), "frame.jpg"),
            "roll_id": "ROLL-99",
            "order_id": "ORD-1",
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["decision"] == "PASS"
    assert payload["four_point_score"] == 0

    with app.app_context():
        rec = InspectionRecord.query.filter_by(roll_id="ROLL-99").first()
        assert rec is not None and rec.four_point_penalty == 0
        # Full-res files purged when four_point_score == 0
        assert not any(app.config["PROCESSED_FOLDER"].glob(f"{rec.result_id}_*"))


def test_api_history_normalizes_legacy_accept_and_exports_csv(client, app):
    with app.app_context():
        db.session.add(
            InspectionRecord(
                source_filename="old.jpg",
                result_id="a" * 32,
                fabric_type="woven",
                fabric_confidence=0.9,
                anomaly_score=0.2,
                anomaly_class="normal",
                anomaly_confidence=0.9,
                four_point_score=2,
                four_point_penalty=2,
                decision="Accept",
                roll_id="ROLL-LEGACY",
            )
        )
        db.session.commit()

    hist = client.get("/api/history?roll_id=ROLL-LEGACY").get_json()
    assert hist["records"][0]["decision"] == "PASS"

    csv_res = client.get("/api/export_csv?roll_id=ROLL-LEGACY")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type
    assert "PASS" in csv_res.get_data(as_text=True)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_async_apis.py -v`
Expected: FAIL (404 on `/api/inspect`, `/api/history`, `/api/export_csv`).

- [ ] **Step 3: Implement async inspection helpers, routes, purge logic, and Admin/Profile JSON APIs**

- In `app/routes/inspection_helpers.py`: add `execute_inspection_array(image_bgr, params, manager, app_config)` that looks up `FabricProfile` if `profile_id` is supplied, overrides `mask_threshold` (`pixel_threshold`) & `min_component_area`, runs `compute_four_point_score()`, saves `InspectionRecord` with `roll_id`, `order_id`, `profile_id`, `four_point_penalty`, caches `proto_crop_bgr` in memory (bounded LRU dict by `result_id`) for HITL `/api/support/add`, and **purges full-res upload/processed files with `unlink(missing_ok=True)` only when `four_point_score == 0`**.
- In `app/routes/main.py`: implement `/api/inspect_latest`, `/api/inspect`, `/api/support/add`, `/api/history` (normalizing `"Accept"` -> `"PASS"`), `/api/export_csv`, and `/api/admin/unlock`.
- In `app/routes/profiles.py`: add `GET/POST /api/profiles`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_async_apis.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/routes/inspection_helpers.py app/routes/main.py app/routes/profiles.py app/routes/adapt.py tests/test_async_apis.py
git commit -m "feat: add async inspection APIs, pass-frame purge, history/CSV export, and admin PIN endpoint"
```

---

### Task 7: Offline ISA-101 HMI Shell, Setup Strip + Auto-Stride, Viewports, HITL, Dashboard & Admin

**Files:**
- Create: `app/templates/index.html`, `app/static/css/hmi.css`, `app/static/js/inspection.js`, `app/static/js/dashboard.js`, `app/static/js/admin.js`
- Modify: `app/routes/main.py` (`GET /` renders `index.html`)
- Test: `tests/test_hmi_shell.py`

**Interfaces:**
- Consumes: `/api/camera/*`, `/api/inspect_latest`, `/api/inspect`, `/api/blend`, `/api/local-score`, `/api/support/add`, `/api/history`, `/api/export_csv`, `/api/profiles`, `/api/admin/unlock`

- [ ] **Step 1: Write the failing test**

```python
def test_index_serves_offline_isa101_hmi_with_autostride_controls(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "https://cdn" not in html
    assert "tailwindcss" not in html.lower()
    assert "alpine" not in html.lower()
    assert "auto-stride" in html.lower()
    assert "fov" in html.lower()
    assert "stride" in html.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_hmi_shell.py -v`
Expected: FAIL (still serving old `inspection.html` with Tailwind/Alpine and no Auto-Stride).

- [ ] **Step 3: Build `index.html`, `hmi.css`, `inspection.js`, `dashboard.js`, `admin.js`, and wire `GET /`**

- Port the ISA-101 HTML/CSS into `app/templates/index.html` and `app/static/css/hmi.css` (zero CDNs).
- Add Auto-Stride controls to the Setup Strip in `index.html`:
  - `Mode` toggle (`Manual` default / `Auto-Stride`)
  - `FOV Height (cm)` input (default `45`)
  - `Roll Speed (cm/s)` input (default `15`)
  - Computed `strideMs` monospace readout (`((fov * 0.85) / speed) * 1000`, showing `INVALID` if `fov <= 0` or `speed <= 0`).
- In `app/static/js/inspection.js`:
  - Connect to `POST /api/camera/start` -> MJPEG `<img src="/api/camera/stream">` on success; on `503`/failure, automatically switch to `navigator.mediaDevices.getUserMedia` (`<video>`).
  - Guard all inspections with `state.inFlight`.
  - In Manual mode: `SPACE` or button calls `/api/inspect_latest` (OpenCV) or captures `<video>` JPEG blob -> `/api/inspect` (`getUserMedia` / manual upload).
  - In Auto-Stride mode: validate `fov > 0 && speed > 0` before starting `setInterval(..., strideMs)`; `SPACE` toggles Pause/Resume on the active Auto-Stride timer.
  - Wire Heatmap slider (`/api/blend`), Click-to-Probe (`/api/local-score`), WinCLIP 3/5/10-shot stepper, and HITL (`Confirm`, `Override`, `False Positive`, `+ Save Crop to Support Set` -> `/api/support/add`).
- In `app/static/js/dashboard.js` and `app/static/js/admin.js`: wire Dashboard KPIs/charts/history/CSV (`/api/history`, `/api/export_csv`) and PIN-gated Admin (`/api/admin/unlock`, `/api/profiles`, `/api/support/add`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_hmi_shell.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/templates/index.html app/static/css/hmi.css app/static/js/inspection.js app/static/js/dashboard.js app/static/js/admin.js app/routes/main.py tests/test_hmi_shell.py
git commit -m "feat: implement offline ISA-101 HMI with Auto-Stride, getUserMedia fallback, Dashboard, and PIN-gated Admin"
```

---

### Task 8: Externalized `models/` PyInstaller Packaging & Full Regression Verification

**Files:**
- Modify: `build_cpu.bat`, `build_cuda.bat`, `main.spec` (if present)
- Update any legacy route tests in `tests/` that relied on old multi-page form POSTs

- [ ] **Step 1: Verify `build_cpu.bat` / `build_cuda.bat` / `main.spec` exclude `models/` from `main.exe`**

Ensure `main.spec` bundles `app/templates` and `app/static`, includes `waitress` and `onnxruntime` hidden imports, and does **not** bundle `models/` inside `dist/main.exe`.

- [ ] **Step 2: Run the full pytest suite**

Run: `.venv\Scripts\python.exe -m pytest -v`
Expected: All tests PASS with 0 failures.

- [ ] **Step 3: Commit**

```bash
git add build_cpu.bat build_cuda.bat main.spec tests/
git commit -m "chore: update PyInstaller packaging for externalized models and verify full test suite"
```
