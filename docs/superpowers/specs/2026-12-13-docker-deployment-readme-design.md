# Docker Deployment & README Design

**Date:** 2026-12-13
**Goal:** Package the Fabric Inspection Prototype for Docker deployment (local Docker Compose and Hugging Face Spaces) and update `README.md` with Docker Quickstart, architecture updates, and Clean vs. Multi-Fault latency benchmark tables.

## Approaches Considered

1. **Directory-mounted `DATA_DIR` + lean `requirements.txt` (Selected):**
   - Add an optional `DATA_DIR` (and `DATABASE_URL`) override in `app/config.py` so Docker mounts `./data:/app/data` for `fabric_inspection.db` while local `.venv` keeps using `./fabric_inspection.db` at the repo root.
   - Derive a lean `requirements.txt` from `requirement_cpu1.txt` (14 direct CPU dependencies) for fast, small `python:3.11-slim` builds.
2. **Direct file mount (`./fabric_inspection.db:/app/fabric_inspection.db`) (Rejected):**
   - Mounting a non-existent `.db` file in Docker Compose causes Docker to create a directory instead of a file, breaking SQLite initialization on first boot.
3. **Full `requirements_cpu.txt` (260 frozen packages) (Rejected):**
   - Pulls unnecessary dev/IDE dependencies (`debugpy`, `docker`, etc.) and bloats the container image.

## Components

1. **`.dockerignore`**:
   - Exclude `.venv/`, `.git/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `processed/`, `uploads/`, `*.ckpt`, `*.db`, `*.sqlite3`, `tests/`, `.vscode/`, `.idea/`, `demos/`, `docs/`, `test image/`, `build/`, `dist/`, `*.spec`, `models/models/`, `models/anomaly_maps/`, `models/__results___files/`.
2. **`requirements.txt`**:
   - Lean CPU runtime dependencies copied from `requirement_cpu1.txt`.
3. **`run.py` & `app/config.py`**:
   - `run.py`: Read `PORT` from environment (default `5000`) and serve on `0.0.0.0`.
   - `app/config.py`: Support `DATABASE_URL` or `DATA_DIR` environment variable (defaulting `DATA_DIR` to `BASE_DIR` locally). `app/__init__.py` already auto-initializes SQLite via `db.create_all()`.
4. **`Dockerfile`**:
   - Base image `python:3.11-slim`.
   - Install `libgl1` and `libglib2.0-0`, clean `/var/lib/apt/lists/*`.
   - Copy `requirements.txt` and `pip install --no-cache-dir -r requirements.txt`.
   - Copy `app/`, `run.py`, `models/onnx/`, `models/banks/`, and `samples/` (created via `samples/.gitkeep` or empty directory in image).
   - Create `processed/`, `uploads/`, `data/`, `models/support/`, `models/cache/` inside the container.
   - Set `PORT=5000`, `DATA_DIR=/app/data`, `EXPOSE 5000`, `CMD ["python", "run.py"]`.
5. **`docker-compose.yml`**:
   - `fabric-qc` service building from `.`, mapping `5000:5000`, setting `PORT=5000` and `DATA_DIR=/app/data`, mounting `./processed:/app/processed` and `./data:/app/data`.
6. **`README.md`**:
   - Preserve existing diagrams, API endpoints, results, and troubleshooting sections.
   - Update Overview, Architecture, Quickstart (`docker compose up --build` and `.venv`), Benchmarking & Tests, and add the Clean vs. Multi-Fault latency benchmark table template alongside the existing measured numbers.
