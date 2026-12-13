# Docker Deployment & README Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package the Fabric Inspection Prototype for Docker deployment (local Docker Compose and Hugging Face Spaces) and update `README.md` with Docker Quickstart, architecture details, and Clean vs. Multi-Fault latency benchmark tables.

**Architecture:** `run.py` reads `PORT` (default `5000`) and binds Waitress to `0.0.0.0`. `app/config.py` adds optional `DATABASE_URL` and `DATA_DIR` overrides so Docker Compose mounts `./data:/app/data` and `./processed:/app/processed` without single-file SQLite mount issues. A lean `requirements.txt` supports `python:3.11-slim` in `Dockerfile`.

**Tech Stack:** Python 3.11-slim (Docker), Python 3.12 (`.venv`), Flask + Waitress, SQLAlchemy/SQLite, Docker & Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-13-docker-deployment-readme-design.md`

## Global Constraints

- Never install Python packages outside `.venv`; always run tests with `.venv\Scripts\python.exe -m pytest`.
- `Dockerfile` must use `python:3.11-slim`, install `libgl1` and `libglib2.0-0` with apt cache cleanup, copy `requirements.txt` first for layer caching, and copy runtime files only (`app/`, `run.py`, `models/onnx/`, `models/banks/`, `samples/`).
- `run.py` must bind to `0.0.0.0` and respect `PORT` (default `5000`) for local and Hugging Face Spaces (`7860`) compatibility.
- `README.md` must use plain, direct engineering prose and preserve existing diagrams, API endpoints, results, and troubleshooting sections.

## Review Focus

- **Empty/invalid `PORT` env var:** `PORT=""` or non-numeric should fall back safely or raise a clear error; handle `os.getenv("PORT", "5000") or "5000"`.
- **Docker single-file SQLite mount pitfall:** Mounting `./data:/app/data` with `DATA_DIR=/app/data` avoids Docker creating a directory for `fabric_inspection.db`.
- **Missing `samples/` directory in `Dockerfile`:** Creating `samples/.gitkeep` in the repo ensures `COPY samples/ samples/` never fails during `docker build`.
- **Unwanted build context bloat:** `.dockerignore` must exclude `.venv/`, `tests/`, `*.ckpt`, `models/models/`, `models/anomaly_maps/`, `test image/`, and `demos/`.

---

### Task 1: Configurable `PORT` and `DATA_DIR` / `DATABASE_URL`

**Files:**
- Modify: `run.py:35-43`
- Modify: `app/config.py:30-36`
- Test: `tests/test_startup_config.py`

**Interfaces:**
- Consumes: `os.getenv("PORT")`, `os.getenv("DATA_DIR")`, `os.getenv("DATABASE_URL")`
- Produces: `resolve_port() -> int` in `run.py`, `Config.SQLALCHEMY_DATABASE_URI` in `app/config.py`

- [ ] **Step 1: Write the failing tests in `tests/test_startup_config.py`**

```python
def test_resolve_port_defaults_and_env_override(monkeypatch):
    import run as run_module

    monkeypatch.delenv("PORT", raising=False)
    assert run_module.resolve_port() == 5000

    monkeypatch.setenv("PORT", "7860")
    assert run_module.resolve_port() == 7860

    monkeypatch.setenv("PORT", "")
    assert run_module.resolve_port() == 5000


def test_config_database_uri_respects_data_dir_and_database_url(monkeypatch, tmp_path):
    import importlib
    import app.config as config_module

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    importlib.reload(config_module)
    assert config_module.Config.SQLALCHEMY_DATABASE_URI == f"sqlite:///{tmp_path / 'fabric_inspection.db'}"

    monkeypatch.setenv("DATABASE_URL", "sqlite:///custom.db")
    importlib.reload(config_module)
    assert config_module.Config.SQLALCHEMY_DATABASE_URI == "sqlite:///custom.db"

    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    importlib.reload(config_module)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_startup_config.py -v`
Expected: FAIL (`AttributeError: module 'run' has no attribute 'resolve_port'`)

- [ ] **Step 3: Implement `resolve_port()` in `run.py` and `DATA_DIR` / `DATABASE_URL` support in `app/config.py`**

In `run.py`, add `resolve_port(default: int = 5000) -> int` reading `os.getenv("PORT", str(default)) or str(default)` and pass `port=resolve_port()` to `waitress.serve(app, host="0.0.0.0", port=resolve_port(), threads=4)`.
In `app/config.py`, resolve `DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR)` and `SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL") or f"sqlite:///{DATA_DIR / 'fabric_inspection.db'}"`, and ensure `DATA_DIR.mkdir(parents=True, exist_ok=True)` in `app/__init__.py` or `Config`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_startup_config.py -v`
Expected: PASS

---

### Task 2: Docker Packaging Files (`.dockerignore`, `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `samples/.gitkeep`)

**Files:**
- Create: `.dockerignore`
- Create: `requirements.txt`
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `samples/.gitkeep`

- [ ] **Step 1: Create `.dockerignore`**

Exclude `.venv/`, `.git/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `processed/`, `uploads/`, `*.ckpt`, `*.db`, `*.sqlite3`, `tests/`, `.vscode/`, `.idea/`, `demos/`, `docs/`, `test image/`, `build/`, `dist/`, `*.spec`, `models/models/`, `models/anomaly_maps/`, `models/__results___files/`.

- [ ] **Step 2: Create lean `requirements.txt`**

Copy the 14 direct CPU dependencies from `requirement_cpu1.txt`.

- [ ] **Step 3: Create `samples/.gitkeep` and `Dockerfile`**

`Dockerfile` uses `FROM python:3.11-slim`, installs `libgl1` and `libglib2.0-0` (`rm -rf /var/lib/apt/lists/*`), copies `requirements.txt` and runs `pip install --no-cache-dir -r requirements.txt`, copies `app/`, `run.py`, `models/onnx/`, `models/banks/`, `samples/`, creates `processed/`, `uploads/`, `data/`, `models/support/`, `models/cache/`, sets `PORT=5000` and `DATA_DIR=/app/data`, exposes `5000`, and runs `CMD ["python", "run.py"]`.

- [ ] **Step 4: Create `docker-compose.yml`**

Define service `fabric-qc` building from `.`, mapping `5000:5000`, setting `PORT=5000` and `DATA_DIR=/app/data`, and mounting `./processed:/app/processed` and `./data:/app/data`.

---

### Task 3: Update `README.md`

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update `README.md` in plain engineering prose while preserving existing diagrams, API endpoints, results, and troubleshooting**

Ensure these sections are present and accurate:
- **Overview:** Automated textile defect inspection prototype with ASTM D5430 4-point grading, multi-fault classification, and HITL calibration.
- **Architecture:** Shared `wide_resnet50_2` ONNX backbone, swappable `float16` `.npz` 9-NN memory banks, two-stage hysteresis thresholding, per-box ProtoNet classification, and Fabric Profile sensitivity presets (Strict, Balanced, Lenient), preserving existing architecture diagrams and data flow.
- **Inference Latency Benchmark:** Keep the measured `benchmark_latency.py` numbers and add the Clean vs. Multi-Fault comparison table template (cold bank load vs. warm cached, mean/p50/p95 ms, stride budget status).
- **Quickstart:** Exact commands for `docker compose up --build` (plus HF Spaces `PORT=7860` note) and local `.venv` setup/run.
- **Benchmarking & Tests:** Exact commands for `scripts/benchmark_latency.py` and `.venv\Scripts\python.exe -m pytest`.

---

### Task 4: Verification

**Files:**
- Verify: `run.py`, `Dockerfile`, `docker-compose.yml`, `README.md`, `tests/`

- [ ] **Step 1: Run full pytest suite**

Run: `.venv\Scripts\python.exe -m pytest`
Expected: All tests pass.

- [ ] **Step 2: Verify `run.py` `PORT` and `0.0.0.0` binding**

Confirm `run.py` uses `host="0.0.0.0"` and `resolve_port()` with default `5000`.
