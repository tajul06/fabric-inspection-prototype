# Fabric Inspection Prototype

## Overview

Automated textile defect inspection prototype with ASTM D5430 4-point grading, per-box multi-fault classification, and human-in-the-loop (HITL) calibration. Built on Flask + Waitress and ONNX Runtime (`SharedPatchCoreRunner` + Prototypical Networks), it supports knitted and woven fabrics, live MJPEG camera capture with Auto-Stride inspection, and persistent SQLite inspection history.

<img width="850" alt="Fabric Inspection HMI" src="demos/demo%20image.png" />

## Features

- **Fabric & Pattern Classification:** ResNet50 (`fabric_classifier.onnx`) for knitted vs. woven, EfficientNet (`pattern_{woven,knitted}.onnx`) for structured patterns, and WinCLIP (`anomalib`) for unknown patterns (3/5/10 normal support shots).
- **Shared ONNX + `.npz` PatchCore:** Single `wide_resnet50_2` ONNX backbone (`94.80 MB`) paired with `float16` `.npz` memory banks (`models/banks/<pattern_id>.npz`) using BLAS 9-NN scoring.
- **Hysteresis Localization & Per-Box ProtoNet:** Two-stage hysteresis thresholding (`build_hysteresis_mask`) with flood guard preserves thin linear defects without merging adjacent faults; each detected box is cropped and classified via `OnnxProtoClassifier` (`detected_classes[]` + `<class> <conf>%` overlays).
- **ASTM 4-Point Scoring & Presets:** Tightened single-frame cutoffs (`0 → PASS`, `1–3 → HOLD`, `>= 4 → REJECT`) with built-in sensitivity presets (`Balanced 0.50/0.55`, `Strict 0.40/0.45`, `Lenient 0.65/0.70`) and PIN-gated custom `FabricProfile` management.
- **Offline ISA-101 HMI:** Single-page Inspect / Dashboard / Admin interface with zero external CDNs, live MJPEG camera + Auto-Stride (`FOV / Roll Speed`), HITL support sample capture, and SQLite history/CSV export.

<img width="1364" height="1244" alt="fig_4_11_clahe_comparison" src="https://github.com/user-attachments/assets/8c23aa64-0090-45dc-bbff-33018cc24813" />

## Architecture

End-to-end inspection pipeline:
- **Shared Backbone:** Single `wide_resnet50_2` ONNX backbone (`models/onnx/patchcore_backbone_wrn50.onnx`, `256×256` input → `(1024, 1536)` patches).
- **Swappable Memory Banks:** Per-pattern `float16` `.npz` 9-NN memory banks (`models/banks/<pattern_id>.npz`) cached in memory after first load.
- **Two-Stage Hysteresis Thresholding:** `build_hysteresis_mask()` anchors weak defect regions to strong peaks with a flood guard to separate adjacent faults without merging.
- **Per-Box ProtoNet Classification:** Each detected bounding box (18% crop padding) is classified by `OnnxProtoClassifier` into `detected_classes[]` with confidence overlays.
- **Fabric Profile Sensitivity Presets:** Built-in `Strict` (`0.40/0.45`), `Balanced` (`0.50/0.55`), and `Lenient` (`0.65/0.70`) presets plus PIN-gated custom `FabricProfile` rules and ASTM D5430 4-point grading (`0 → PASS`, `1–3 → HOLD`, `>= 4 → REJECT`).

```mermaid
flowchart TD
    classDef io fill:#1e293b,stroke:#475569,color:#f8fafc
    classDef ml fill:#0f172a,stroke:#3b82f6,color:#e2e8f0
    classDef logic fill:#1e1b4b,stroke:#6366f1,color:#e0e7ff
    classDef out fill:#064e3b,stroke:#10b981,color:#ecfdf5

    subgraph Ingestion
        A["Image Upload / CameraWorker (MJPEG · Auto-Stride)"]:::io
        B["CLAHE Preprocessing (app/utils.py)"]:::io
    end

    subgraph Classification["Routing & Classification"]
        C["Fabric Classifier (fabric_classifier.onnx) + RollLockStore"]:::ml
        D["Pattern Classifier (pattern_woven / pattern_knitted.onnx)"]:::ml
        E["WinClipFewShotRunner (3 / 5 / 10 Normal Shots)"]:::ml
    end

    subgraph Detection["Anomaly & Multi-Fault Pipeline"]
        F["SharedPatchCoreRunner (WRN50 ONNX -> 1024x1536)"]:::ml
        G["9-NN Scoring vs. float16 .npz Bank (models/banks/)"]:::ml
        H["Two-Stage Hysteresis Mask + Flood Guard"]:::logic
        I["Per-Box Crop (18% Pad) -> OnnxProtoClassifier + SupportLibrary"]:::ml
    end

    subgraph Grading["Grading & Persistence"]
        P["FabricProfile Presets (Strict / Balanced / Lenient)"]:::logic
        J["ASTM D5430 4-Point Grading (PASS 0 · HOLD 1-3 · REJECT >= 4)"]:::logic
        K["SQLite (data/fabric_inspection.db) · processed/ · Offline ISA-101 HMI"]:::out
    end

    A --> B --> C
    C -->|"Known Pattern (Auto)"| D --> F --> G --> H
    C -->|"Unknown Pattern"| E --> H
    H --> I --> J
    P --> J --> K
```

### Project Structure

```
fabric-inspection-prototype/
├── app/
│   ├── __init__.py              # Flask app factory & SQLite migration
│   ├── config.py                # Configuration (paths, offline caches, ADMIN_PIN)
│   ├── ml_models.py             # MLModelManager (routing, ProtoNet, WinCLIP, fallback)
│   ├── onnx_runner.py           # SharedPatchCoreRunner + ONNX classifiers & ProtoNet
│   ├── camera.py                # CameraWorker (background frame drain & MJPEG stream)
│   ├── roll_lock.py             # RollLockStore (per-roll fabric/pattern lock)
│   ├── support_library.py       # SupportLibraryManager (HITL support crops)
│   ├── models.py                # SQLAlchemy models (InspectionRecord, FabricProfile, AdaptationRun)
│   ├── utils.py                 # CLAHE, hysteresis thresholding, 4-point scoring, overlays
│   ├── adapters/                # MLModelManagerAdapter
│   ├── classifiers/             # FabricClassifier, PatternClassifier
│   ├── detectors/               # PatchCoreDetector, WinClipDetector, AnomalyDetector
│   ├── interfaces/              # InspectionOutput & pipeline protocols
│   ├── repositories/            # InspectionRepository
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── main.py              # HMI views, /api/inspect*, /api/camera*, /api/profiles, /api/admin
│   │   ├── inspection_helpers.py# Request parsing, presets, hysteresis & per-box classification
│   │   ├── profiles.py          # FabricProfile CRUD, history queries, CSV export, PIN check
│   │   └── adapt.py             # Support sample upload & few-shot adaptation routes
│   ├── templates/
│   │   ├── index.html           # Unified offline ISA-101 HMI shell (Inspect / Dashboard / Admin)
│   │   ├── base.html            # Legacy base template
│   │   ├── inspection.html      # Legacy inspection view
│   │   ├── dashboard.html       # Legacy dashboard view
│   │   └── profiles.html        # Legacy profiles view
│   └── static/
│       ├── css/hmi.css          # ISA-101 HMI stylesheet
│       ├── js/inspection.js     # Inspection, Auto-Stride, camera, presets, HITL UI
│       ├── js/dashboard.js      # History table, KPIs, defect breakdown
│       ├── js/admin.js          # PIN-gated profile CRUD, presets, support library
│       └── vendor/              # Offline vendored JS assets (zero external CDNs)
├── models/
│   ├── onnx/                    # Class label JSONs (weights/models gitignored)
│   └── banks/                   # Extracted float16 .npz memory banks (gitignored)
├── samples/                     # Optional sample images
├── scripts/
│   ├── benchmark_latency.py     # Stage-by-stage latency & FPS profiler
│   ├── build_linux.sh           # Linux --onedir PyInstaller bundle script
│   ├── build_windows.ps1        # Windows --onedir PyInstaller bundle script
│   ├── export_anomalib_wrn50_backbone.py # Export shared wide_resnet50_2 ONNX backbone
│   ├── extract_ckpt_banks.py    # Recursive .ckpt / .onnx -> float16 .npz bank extractor
│   └── warm_winclip_cache.py    # Pre-populate WinCLIP cache for offline deployment
├── tests/                       # Pytest suite (unit, API, HMI, ONNX, benchmark)
├── .github/workflows/ci.yml     # GitHub Actions CI (pytest + Docker build)
├── .github/workflows/release.yml# Dual-OS desktop release workflow
├── .dockerignore                # Docker build context exclusions
├── Dockerfile                   # python:3.11-slim container image
├── docker-compose.yml           # Local service + persistent volumes (./processed, ./data)
├── FabricQC.spec                # Cross-platform PyInstaller --onedir spec
├── desktop_app.py               # Desktop launcher (pywebview + browser fallback)
├── run.py                       # Waitress production entry point (0.0.0.0:$PORT)
└── requirements.txt             # CPU runtime dependencies
```

### Data Flow

```mermaid
flowchart LR
    classDef stage fill:#0f172a,stroke:#3b82f6,color:#e2e8f0
    classDef gate fill:#1e1b4b,stroke:#6366f1,color:#e0e7ff
    classDef store fill:#064e3b,stroke:#10b981,color:#ecfdf5

    U["Upload / CameraWorker"]:::stage --> C["CLAHE Enhance"]:::stage
    C --> F["Fabric Type (knitted / woven)"]:::stage
    F -->|"auto"| P["Pattern Classifier ONNX"]:::stage
    F -->|"unknown"| W["WinCLIP (3/5/10 shots)"]:::stage
    P --> S["SharedPatchCoreRunner (WRN50 + .npz 9-NN)"]:::stage
    S --> H["Hysteresis Mask + Flood Guard"]:::gate
    W --> H
    H --> B["Per-Box Crop (18% pad) + OnnxProtoClassifier"]:::stage
    B --> D["ASTM 4-Point Grade + SQLite / processed/"]:::store
```

1. **Input:** Upload an image or capture from `CameraWorker` (manual or Auto-Stride `FOV / Roll Speed` interval).
2. **Preprocessing:** CLAHE contrast enhancement applied.
3. **Classification:**
   - Fabric type (`knitted`/`woven`) → `fabric_classifier.onnx` (with `RollLockStore` support).
   - Pattern type → `pattern_{woven,knitted}.onnx` (auto) or WinCLIP (unknown).
4. **Anomaly Detection:** `SharedPatchCoreRunner` runs `patchcore_backbone_wrn50.onnx` (`(1024, 1536)` patches) against `models/banks/<pattern_id>.npz` via BLAS 9-NN scoring (falling back to `OnnxPatchcoreSession` if a bank is absent).
5. **Defect Localization (Hysteresis):** `build_hysteresis_mask()` preserves thin/linear defects anchored to strong peaks while guarding against background flooding.
6. **Per-Box Prototypical Classification:** Each detected defect bounding box is cropped (18% padding) and classified via `OnnxProtoClassifier` (`classify_defect_boxes()`), attaching `defect_class`, `confidence`, and `detected_classes[]`.
7. **Measurement & Decision:** Area calculation (auto-ratio or manual cm) and tightened ASTM 4-point decision (`0 pts → PASS`, `1–3 pts → HOLD`, `>= 4 pts → REJECT`) using the selected preset or custom `FabricProfile`.
8. **Output:** Result stored in SQLite; defective frames saved to `processed/` (0-pt `PASS` frames are purged).

## ML Models

1. **Fabric Type Classifier (`models/onnx/fabric_classifier.onnx`):** ResNet50 (`224×224`) classifying `knitted` vs. `woven`.
2. **Pattern Classifier (`models/onnx/pattern_{woven,knitted}.onnx`):** EfficientNet classifying pattern classes in `auto` mode.
3. **PatchCore Anomaly Detection (`SharedPatchCoreRunner`):**
   - Shared backbone: `models/onnx/patchcore_backbone_wrn50.onnx` (`wide_resnet50_2`, `layer2` + `layer3`, `256×256` input → `(1024, 1536)` patches).
   - Memory banks: `models/banks/<pattern_id>.npz` (`float16` `memory_bank` + calibrated `post_processor` stats), extracted via `scripts/extract_ckpt_banks.py`.
   - Fallback: `OnnxPatchcoreSession` (`models/onnx/patchcore_{woven,knitted}.onnx`) or `PatchcoreCkptRunner`.
4. **WinCLIP Few-Shot Anomaly (`anomalib`):** CLIP-based few-shot anomaly detection in `unknown` pattern mode using 3, 5, or 10 normal reference images.
5. **Prototypical Networks (`models/onnx/proto_{woven,knitted}_backbone.onnx` + `prototypes_{woven,knitted}.npz`):** `OnnxProtoClassifier` embeds 18%-padded defect crops (`224×224`) and classifies via cosine similarity to class prototypes; supports dynamic HITL crop additions under `models/support/{woven,knitted}/`.

## Results

### Pattern Classification
| Knitted (2 classes) | Woven (23 classes) |
|---|---|
| <img width="1396" height="1160" alt="fig_4_7a_knitted_cm" src="https://github.com/user-attachments/assets/04ef108d-653a-411c-9d32-288c9d9f9135" /> | <img width="4161" height="3561" alt="fig_4_7b_woven_cm" src="https://github.com/user-attachments/assets/08c08199-270e-4094-acbf-d91918460855" /> |

### Anomaly Detection Performance

Per-pattern PatchCore evaluation across all 22 woven patterns achieved a mean image-level AUROC of **96.8%**, outperforming the fabric-level baseline of 86.92%. 18 of 22 patterns scored 98–100% AUROC; the remaining four (mostly floral prints) ranged 80.5–94.7%.

<img width="2963" height="2662" alt="fig_4_8_woven_patchcore" src="https://github.com/user-attachments/assets/34e10df9-644b-4366-b2c2-1330b4df6ee5" />

### Defect Type Classification

| Woven (7 classes, TILDA) | Knitted (5 classes, ISL-Knit) |
|---|---|
| <img width="2184" height="1755" alt="fig_4_10a_proto_woven_cm" src="https://github.com/user-attachments/assets/9e3c5a87-2ee8-4e58-a659-d10121c8db54" /> | <img width="1905" height="1456" alt="fig_4_10b_proto_knitted_cm" src="https://github.com/user-attachments/assets/8df217a4-a4c9-40aa-899a-dbcf64bb748b" /> |
| **94.44%** val accuracy | **78.20%** val accuracy |

### Decision Engine — Severity Scoring

```mermaid
flowchart TD
    classDef neutral fill:#1e293b,stroke:#475569,color:#f8fafc
    classDef pass fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef hold fill:#78350f,stroke:#f59e0b,color:#fef3c7
    classDef reject fill:#7f1d1d,stroke:#ef4444,color:#fee2e2

    M["Hysteresis Binary Mask (8-connected components)"]:::neutral --> F{"area_ratio >= min_component_area?"}
    F -->|"No"| IGN["Ignore noise component"]:::neutral
    F -->|"Yes"| A{"Component area_ratio"}
    A -->|"< 0.001"| P1["1 pt · minor"]:::neutral
    A -->|"0.001 – 0.005"| P2["2 pts · moderate"]:::hold
    A -->|"0.005 – 0.015"| P3["3 pts · major"]:::hold
    A -->|">= 0.015"| P4["4 pts · critical"]:::reject
    P1 --> SUM["Sum total_points across frame"]:::neutral
    P2 --> SUM
    P3 --> SUM
    P4 --> SUM
    SUM -->|"total_points == 0"| PASS["PASS (purge processed frame)"]:::pass
    SUM -->|"1 <= total_points <= 3"| HOLD["HOLD (save overlays + DB record)"]:::hold
    SUM -->|"total_points >= 4"| REJ["REJECT (save overlays + DB record)"]:::reject
```

## Dataset

Trained and evaluated across five fabric datasets covering woven and knitted defect/pattern samples (AITEX, TILDA, ZJU-Leaper, TFD, ISL-Knit).

<img width="990" height="1918" alt="fig_4_1_dataset_samples" src="https://github.com/user-attachments/assets/1780e45e-93df-4f33-8bc3-5c1f1c14f5d3" />

## Quickstart

### Download & Run (Standalone Desktop App)

Prebuilt `--onedir` desktop bundles (`pywebview` with automatic system-browser fallback) are published on GitHub Releases:

- **Windows:** Download `FabricQC-win64.zip` and `FabricQC-models.zip`, extract `FabricQC-win64.zip`, extract `FabricQC-models.zip` into `FabricQC\`, and run `FabricQC\FabricQC.exe`.
- **Linux:**
  ```bash
  tar -xzf FabricQC-linux-x64.tar.gz
  unzip FabricQC-models.zip -d FabricQC/
  cd FabricQC && ./run.sh
  ```

> **Runtime Data:** `models/`, `samples/`, `processed/`, and `fabric_inspection.db` live beside the executable so you can add HITL support crops and `.npz` banks without rebuilding.

### Docker (Recommended for Deployment)

```bash
docker compose up --build
```

Open `http://127.0.0.1:5000`. Inspection outputs and the SQLite database persist across restarts via `./processed` and `./data`.

> **Model Weights:** `.onnx` models and `.npz` memory banks are gitignored. On a fresh clone, place your ONNX weights in `models/onnx/` and `.npz` banks in `models/banks/` (or generate them via `scripts/export_anomalib_wrn50_backbone.py` and `scripts/extract_ckpt_banks.py`). Set `FLASK_SECRET_KEY` and `ADMIN_PIN` in production.

To run on a custom port (e.g., Hugging Face Spaces on port `7860`):

```bash
docker run -p 7860:7860 -e PORT=7860 fabric-qc
```

### Local (`.venv`)

#### Prerequisites
- Python 3.12 (required for `torch==2.6.0` / `anomalib==2.0.0` compatibility) and [`uv`](https://docs.astral.sh/uv/).
- Optional: CUDA 11.8+ for GPU acceleration.

#### Installation & Run

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe run.py
```

Serves on `http://0.0.0.0:5000` (configurable via `PORT`; open `http://127.0.0.1:5000` locally, or `http://<LAN_IP>:5000` on your network).

### Configuration (`app/config.py`)
- `PORT`: Listening port (defaults to `5000`; set `7860` on Hugging Face Spaces).
- `DATA_DIR` / `DATABASE_URL`: Directory or SQLAlchemy URI for `fabric_inspection.db` (defaults to repo root locally, `/app/data` in Docker).
- `FLASK_SECRET_KEY`: Flask session secret (defaults to dev key).
- `ADMIN_PIN`: Calibration/Admin workspace PIN (defaults to `1234`).
- `PREWARM_MODELS`: Set `1` (default) to prewarm ONNX sessions at startup.
- `ONLINE_CACHE_WARMUP`: Set `1` only when warming `models/cache/` online; otherwise `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are enforced.
- `MAX_CONTENT_LENGTH`: Max upload size (`25 MB`).

### Live Demo
<img width="850" alt="Live Fabric Inspection Demo" src="demos/live.gif" />

### Build Desktop Bundles
```powershell
pwsh scripts/build_windows.ps1   # -> dist/FabricQC-win64.zip
```
```bash
bash scripts/build_linux.sh      # -> dist/FabricQC-linux-x64.tar.gz
```

## API Endpoints

- **Views & Health:** `GET /` (unified ISA-101 HMI), `GET /health` (`{"status": "ok"}`), `GET/POST /inspection`, `GET /result_file/<filename>`
- **Inspection & Camera:** `POST /api/inspect`, `POST /api/inspect_latest`, `POST /api/camera/start`, `POST /api/camera/stop`, `GET /api/camera/feed`, `GET /api/camera/status`, `POST /blend_api`, `POST /local_score_api`, `POST /pipeline_preview_api`
- **Profiles, Admin & History:** `GET/POST /api/profiles`, `DELETE /api/profiles/<id>`, `POST /api/admin/unlock`, `POST /api/support/add`, `GET /api/history`, `GET /api/export_csv`

## Latency Benchmark

### Stage-by-Stage Baseline (`woven_plain`, CPU)

Measured on CPU with `SharedPatchCoreRunner` (`models/onnx/patchcore_backbone_wrn50.onnx` + `float16` `.npz` memory bank) across `test image/` (`woven_plain`, 5 warmup + 30 measured runs, `boxes/frame = 1`):

- **Bank Load:** `99.33 ms` cold | `0.00 ms` warm (in-memory cache)
- **Throughput:** `2.98 FPS`
- **Auto-Stride Budget (`1275.00 ms`):** **PASS** (`Total p95 = 400.02 ms`)

| Stage | mean (ms) | p50 (ms) | p95 (ms) | max (ms) |
|---|---:|---:|---:|---:|
| Backbone ONNX Extraction | 73.37 | 72.13 | 81.53 | 96.19 |
| 9-NN Scoring + Map Gen | 229.91 | 218.48 | 288.58 | 378.51 |
| Hysteresis + 4-Point Scoring | 1.64 | 1.63 | 1.97 | 2.42 |
| Per-Box ProtoNet Classify | 31.13 | 26.43 | 59.38 | 81.66 |
| **Total Pipeline** | **336.04** | **328.59** | **400.02** | **482.03** |

## Benchmarking & Tests

Run the latency profiler:
```powershell
.venv\Scripts\python.exe scripts/benchmark_latency.py --image "test image" --pattern woven_plain --warmup 5 --runs 30
```

Run the full test suite:
```powershell
.venv\Scripts\python.exe -m pytest
```

## Dependencies (`requirements.txt`)

- **Web:** `Flask==3.1.3`, `Flask-SQLAlchemy==3.1.1`, `SQLAlchemy==2.0.49`, `waitress==3.0.2`, `Werkzeug==3.1.8`, `Requests==2.33.1`
- **ML & Vision:** `onnxruntime==1.32.0`, `torch==2.6.0`, `torchvision==0.21.0`, `anomalib[full]==2.0.0`, `timm==1.0.26`, `open-clip-torch==2.24.0`, `opencv_python==4.11.0.86`, `numpy==2.4.4`
- **Frontend:** Offline ISA-101 HMI (`app/static/js/*.js`, `app/static/css/hmi.css`, vendored assets in `app/static/vendor/`).

## Troubleshooting

- **WinCLIP offline cache miss:** Run `.venv\Scripts\python.exe scripts/warm_winclip_cache.py` once with internet access to populate `models/cache/`.
- **Camera access blocked:** Browser `getUserMedia` requires `localhost` or HTTPS; for DroidCam, switch to MJPEG mode if frames show green noise.

## Development & Customization

- **Add a new pattern memory bank:**
  ```powershell
  .venv\Scripts\python.exe scripts/extract_ckpt_banks.py --ckpt path\to\model.ckpt --pattern woven_newpattern --output-dir models/banks
  ```
- **Re-export the shared PatchCore backbone:**
  ```powershell
  .venv\Scripts\python.exe scripts/export_anomalib_wrn50_backbone.py
  ```
- **Add HITL support samples:** Add crops via the Inspect/Admin UI (`POST /api/support/add`) or place reference images under `models/support/{woven,knitted}/<defect_class>/`.
- **Customize UI / DB:** Edit `app/templates/index.html`, `app/static/js/{inspection,dashboard,admin}.js`, and `app/static/css/hmi.css`; add schema columns in `app/models.py` and `migrate_sqlite_schema()` in `app/__init__.py`.

## License & References

- **PatchCore & WinCLIP:** https://github.com/open-edge-platform/anomalib ([docs](https://anomalib.readthedocs.io/))
- **Prototypical Networks:** Snell et al., *"Prototypical Networks for Few-shot Learning"* (NIPS 2017)
- **Backbones:** `torchvision.models` (ResNet50 / WideResNet50-2), `timm` (EfficientNet), OpenAI CLIP (via `anomalib` / `open-clip-torch`)
