# Fabric Inspection System — Production Upgrade Design

**Date:** 2026-12-10  
**Status:** Ready for Approval  
**Scope:** Full 5-phase sequential upgrade (Server-side ONNX Runtime only; ONNX model export is handled externally in the training notebook)

---

## 1. Intent & Why

Transition the **Fabric Inspection Prototype** from a research/development Flask app into an **offline-ready, industrial ISA-101 textile inspection system** for local factory-floor deployment.

Factory-floor operators need a glare-free, high-contrast HMI that runs without internet access, inspects moving fabric rolls continuously without dropping frames or reloading pages, logs roll-linked ASTM D5430 4-point penalties for buyer audits, and supports fast operator-in-the-loop (HITL) defect verification without risking accidental threshold edits.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Offline ISA-101 HMI:** Zero external CDNs; crisp, high-contrast grayscale-first light UI with semantic color strictly for status (`PASS`, `HOLD`, `REJECT`) and primary operator actions.
- **Continuous Inspection:** Uninterrupted live camera feed (OpenCV background thread + `getUserMedia` fallback) with both Manual (`Spacebar`/foot-pedal) and Auto-Stride timed inspection.
- **Production Backend:** Waitress multi-threaded WSGI server, async JSON APIs, roll-linked SQLite logging with safe schema migration, and `PASS`-frame full-resolution image auto-purge.
- **ML Latency & Offline Boot:** Per-roll fabric/pattern model locking, startup pre-warming, lazy `WinClipModel` loading, pinned local `models/cache/` with offline env flags, and HITL support-set updates with live prototype reload.
- **Server-Side ONNX Runtime & Packaging:** ONNX-first / PyTorch-fallback inference via `onnxruntime` (with NumPy prototype distance calculation for ProtoNet) and externalized `models/` directory for PyInstaller builds.

### Non-Goals
- **Training-notebook ONNX export scripts:** Exporting `.ckpt`/`.pth` weights to `.onnx` is done externally in the training notebook and is explicitly out of scope.
- **Rotary encoder hardware driver:** The Auto-Stride loop should be cleanly decoupled so a USB/Arduino rotary encoder can trigger it later, but hardware integration is not part of this build.
- **Multi-user authentication / RBAC:** Only a simple supervisor PIN gate for `Admin / Calibration` is required.

### Anti-Goals
- **Breaking live streams on tab switches:** Navigating between `Inspection`, `Dashboard`, and `Admin / Calibration` must never reload the page or drop the camera stream.
- **Silent network calls on boot:** The server must never attempt HuggingFace/torch/timm downloads at startup in offline mode.
- **Wiping existing SQLite data:** Existing `fabric_inspection.db` records and `FabricProfile` rows must be preserved across the schema upgrade.

---

## 3. Constraints

- **Python Environment:** Python 3.12 in local `.venv`, managed strictly with `uv` (`uv pip install --python .venv\Scripts\python.exe ...`). Never use bare `pip` or system Python.
- **Offline Factory Floor:** All CSS, JS, fonts, and model caches must live locally in `app/static/` and `models/cache/`.
- **Model Directory Externalization:** `models/` (checkpoints, `.onnx` files, `models/cache/`, and `support/` folders) must remain outside PyInstaller's `main.exe`.
- **Verification:** `.venv\Scripts\python.exe -m pytest` must pass after code and dependency changes.

---

## 4. Approaches Considered & Chosen

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Unified SPA Shell + Modular Flask/Waitress Backend** | Single ISA-101 HTML shell at `/` with 3 client-side tabs (`Inspection`, `Dashboard`, `Admin`), modular vanilla JS, `app/camera.py` worker, async JSON endpoints, and Waitress. | Matches the target HTML 1:1, keeps camera stream & Auto-Stride alive across tabs, and packages cleanly into PyInstaller. Requires updating legacy multi-page route tests. | **Chosen** |
| **B. Multi-Page Server-Rendered Templates** | Keep separate Flask routes (`/`, `/profiles`, `/adapt`) with shared ISA-101 CSS. | Smaller route diff, but tab navigation reloads the page, killing `getUserMedia`/MJPEG streams and Auto-Stride state. | Rejected |
| **C. Separate FastAPI ML Microservice** | Run OpenCV + `onnxruntime` in FastAPI and proxy from Flask. | Unnecessary IPC and dual-process complexity for a single-machine PyInstaller `.exe`. | Rejected |

---

## 5. System Design (Phases 1–5)

### Phase 1: Offline-Ready ISA-101 HMI & Frontend
- **Single-Page Shell:** Serve `app/templates/index.html` at `GET /`. Move styles to `app/static/css/hmi.css` and logic into modular vanilla JS (`app/static/js/inspection.js`, `app/static/js/dashboard.js`, `app/static/js/admin.js`). Remove Tailwind CDN and Alpine.js dependencies from active templates.
- **Visual System:** ISA-101 grayscale-first light palette (`#ECEEF1`, `#FFFFFF`, `#F7F8FA`), `1px` borders, `3px` radius, `tabular-nums` monospace readouts, zero shadows/glows.
- **Top Bar (48px):** Brand, 3 tab buttons (`Inspection`, `Dashboard`, `Admin / Calibration` with lock icon), hardware badge (`CUDA READY` / `CPU`), camera status (`CAM: LIVE` / `WEBCAM` / `STOPPED`), active Roll ID, and running 4-point total.
- **Setup Strip & Auto-Stride Controls:**
  - Existing fields: `Roll ID`, `Buyer / Order`, `Fabric Profile`, `Pattern Mode` (`Auto (EfficientNet)` / `Unknown (WinCLIP)`), `Measurement` (`Auto Ratio` / `Manual cm` with width/height), and `Camera Source` (`USB Industrial Cam 0`, `DroidCam MJPEG`, `Manual Image Upload`).
  - **Auto-Stride Controls (Default: Manual):** Add an `Auto-Stride` toggle (`Manual` vs `Auto-Stride`), `FOV Height (cm)` numeric input, `Roll Speed (cm/s)` numeric input, and a live computed `strideMs` monospace readout:
    $$\text{strideMs} = \frac{\text{FOV Height (cm)} \times 0.85}{\text{Roll Speed (cm/sec)}} \times 1000$$
  - **Keyboard & Concurrency Behavior:**
    - Guard all inspection triggers (manual, Auto-Stride timer, `Spacebar`) with an `inFlight` lock so requests never queue or overlap.
    - `Spacebar` triggers **Capture & Inspect** in Manual mode, and **Pause / Resume** the Auto-Stride timer when Auto-Stride is active.
- **Left Pane (65%):** Dual 4:3 viewports (Live Camera Feed + PatchCore Result with Heatmap Opacity Slider, Bounding Box & CLAHE toggles, and Click-to-Probe `/api/local-score` readout) plus inline **WinCLIP 3/5/10-shot Reference Stepper** when Pattern Mode is `Unknown`.
- **Right Pane (35%):** Primary `CAPTURE & INSPECT [SPACE]` button (updates label when Auto-Stride is active/paused), pipeline status strip, ASTM D5430 4-point decision banner, **HITL Verification Bar**, and Recent Roll Captures table.
- **Admin / Calibration PIN Gate:** Supervisor PIN gate (default `1234`, configurable via `ADMIN_PIN` env/config) protecting Fabric Profiles and Prototypical Network support library management.

### Phase 2: Continuous Web Inspection (`app/camera.py` + `getUserMedia` Fallback)
- **`CameraWorker` (`app/camera.py`):** Thread-safe singleton managing `cv2.VideoCapture` with `CAP_PROP_BUFFERSIZE = 1` on a daemon thread that continuously drains frames and retains only the latest BGR frame in RAM.
- **Endpoints:**
  - `POST /api/camera/start` (accepts source index/URL, starts worker, returns status).
  - `POST /api/camera/stop` (stops worker, releases device).
  - `GET /api/camera/stream` (MJPEG `multipart/x-mixed-replace` stream capped at ~30 FPS).
- **Browser Fallback:** `inspection.js` attempts `POST /api/camera/start` first; if unavailable or failing, it automatically falls back to `navigator.mediaDevices.getUserMedia` rendered to the Live Camera `<canvas>`/`<video>` and submits JPEG blobs to `POST /api/inspect`.

### Phase 3: Backend Architecture, Waitress & Roll-Linked SQLite
- **Waitress Server (`run.py`):** Replace `app.run(..., debug=True)` with `waitress.serve(app, host="0.0.0.0", port=5000, threads=4)` (add `waitress` to `requirement_cpu1.txt` / `requirements_cpu.txt` / `requirements_cuda.txt`).
- **Async JSON APIs (`app/routes/main.py` & `profiles.py` / `adapt.py`):**
  - `POST /api/inspect_latest`: Pulls latest frame from `CameraWorker` RAM, runs inference, logs to SQLite, returns JSON (result metrics, heatmap/result URLs or base64/URLs, top-2 ProtoNet classes, 4-point penalty, roll total).
  - `POST /api/inspect`: Accepts `getUserMedia` JPEG blobs or manual file uploads and runs the same pipeline.
  - `POST /api/support/add`: Saves operator-verified defect crop into the appropriate `support/<class>/` directory and triggers ProtoNet prototype reload.
  - `GET /api/history`: Returns roll-filtered / status-filtered inspection records + KPI aggregates for the Dashboard.
  - `GET /api/export_csv`: Exports roll/filtered inspection records as CSV.
  - `GET/POST /api/profiles`: Lists and creates `FabricProfile` records.
  - `POST /api/admin/unlock`: Verifies supervisor PIN against `app.config["ADMIN_PIN"]`.
  - Keep `/api/blend` and `/api/local-score` working seamlessly with the new UI.
- **Roll-Linked SQLite (`app/models.py`):**
  - Extend `InspectionRecord` with `roll_id` (indexed string), `order_id` (string), `profile_id` (nullable FK/int), and `four_point_penalty` (int, synced with `four_point_score`).
  - Run a lightweight startup migration in `create_app()` (`PRAGMA table_info(inspection_records)` + `ALTER TABLE ... ADD COLUMN`) so existing `fabric_inspection.db` files upgrade cleanly without data loss.
- **Pass-Frame Auto-Purge & Decision Labels:** Standardize `compute_four_point_score()` and SQLite `InspectionRecord.decision` on `PASS` / `HOLD` / `REJECT` (with a read-side fallback mapping legacy `"Accept"` -> `"PASS"` for existing DB rows). Auto-purge full-resolution uploaded/processed image files from disk **only when `four_point_score == 0`** (zero defects), preserving 1–4 pt defect evidence for roll audits and HITL review. Retain full-resolution evidence for all `HOLD`, `REJECT`, and non-zero `PASS` defects.
- **FabricProfile Threshold Overrides:** When a `FabricProfile` is selected, actively pass its `image_threshold`, `pixel_threshold`, and `min_component_area` into `build_anomaly_mask` and decision scoring; fall back to the current defaults (`0.60` mask threshold, etc.) when no profile is active.

### Phase 4: ML Pipeline Optimization & Offline Weight Locking
- **Offline Cache Pinning (`run.py`):** At the very top of `run.py` (before importing `torch`, `timm`, `transformers`, or `app`), set `HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR` to `<repo>/models/cache` and set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` (unless `ONLINE_CACHE_WARMUP=1` is explicitly set).
- **Lazy `WinClipModel`:** Never instantiate `WinClipModel` during `MLModelManager.__init__`. Instantiate it only on first `Unknown (WinCLIP)` pattern inspection.
- **Per-Roll Model Locking:** Cache `(fabric_type, pattern_type)` per `roll_id` on the server (with an option/reset when `Roll ID` changes or `Fabric Profile` overrides). Subsequent frames on the same `roll_id` skip ResNet50 + EfficientNet and route directly through `CLAHE -> PatchCore -> ProtoNet -> 4-Point Scoring`.
- **Startup Model Pre-Warming:** Run a dummy tensor through the active non-WinCLIP models at boot (can be disabled via config/env for fast unit tests) to eliminate first-frame latency stalls.
- **HITL Calibration:** Highlight HITL panel in amber when `top1_confidence < 85%` or `fabric_type == "Knitted"`. Wire `+ Save Crop to Support Set` to `POST /api/support/add`, saving the server's auto-extracted defect crop for the `result_id` *(builder call: no manual UI cropper)* into `models/support/<fabric>/<class>/` *(builder call: canonical externalized path, with read fallback to legacy support folders if present)* and reloading ProtoNet prototypes without restarting the server.

### Phase 5: Server-Side ONNX Runtime & Externalized Packaging
- **ONNX-First / PyTorch-Fallback Runner:** Add `onnxruntime` (CPU/CUDA provider auto-selection) to the server inference path, looking under `models/onnx/`:
  1. **ResNet50 (Fabric) & EfficientNet (Pattern):** Load `models/onnx/fabric_classifier.onnx`, `models/onnx/pattern_woven.onnx`, and `models/onnx/pattern_knitted.onnx` via `onnxruntime.InferenceSession` when present, feeding ImageNet-normalized `float32` `NCHW` tensors via a shared NumPy preprocessing helper; fall back to existing PyTorch `.pth` loaders if absent.
  2. **Prototypical Network (ResNet18):** Load `models/onnx/proto_woven_backbone.onnx` and `models/onnx/proto_knitted_backbone.onnx` when present, feeding ImageNet-normalized `float32` `NCHW` tensors via the shared NumPy helper to extract embeddings and compute class prototype means and Euclidean distances in pure NumPy (no `easyfsl` needed at runtime); fall back to existing PyTorch ProtoNet if absent.
  3. **PatchCore (Knitted / Woven / Per-Pattern):** Load `models/onnx/patchcore_woven.onnx`, `models/onnx/patchcore_knitted.onnx`, and `models/onnx/patchcore_patterns/<pattern_name>.onnx` via `onnxruntime` when present, feeding `float32` `NCHW` tensors scaled to `[0.0, 1.0]` (preprocessing baked into `anomalib` export); fall back to `anomalib` `.ckpt` if absent.
  4. **WinCLIP:** Remains lazy-loaded on-demand via PyTorch/anomalib for `Unknown` patterns.
- **Externalized `models/` Packaging:** Update PyInstaller build scripts/spec (`build_cpu.bat`, `build_cuda.bat`) so `models/` (checkpoints, `.onnx` files, `models/cache/`) stays outside `main.exe` alongside the executable.

---

## 6. What's Left to the Builder

- Exact HTML/CSS/JS modularization and DOM IDs matching `index.html`, `hmi.css`, `inspection.js`, `dashboard.js`, `admin.js`.
- Exact ONNX input/output tensor name inspection (supporting standard `session.get_inputs()[0].name` / `session.run(...)` conventions so notebook-exported models plug in cleanly).
- Updating existing tests in `tests/` to match the new SPA/JSON routes and adding unit/integration tests for `CameraWorker`, `Auto-Stride` calculation/guard, SQLite migration, `PASS` image purge, per-roll locking, lazy WinCLIP, and ONNX-first/fallback inference.
