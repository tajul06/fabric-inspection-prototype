# Shared `wide_resnet50_2` Backbone + `.npz` Memory Bank Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Anomalib-compatible shared `wide_resnet50_2` ONNX backbone exporter, recursive `.ckpt`-to-`.npz` memory bank extractor, `SharedPatchCoreRunner` with BLAS 9-NN scoring + ephemeral few-shot banks, and non-breaking `MLModelManager` wiring with unit tests.

**Architecture:** One-time export wraps Anomalib `Patchcore`'s `feature_extractor`, `feature_pooler`, and `generate_embedding` into a self-contained ONNX model (`models/onnx/patchcore_backbone_wrn50.onnx`) producing `(B, 1024, 1536)` patch embeddings from `256x256` ImageNet-normalized inputs. `scripts/extract_ckpt_banks.py` extracts `float16` `memory_bank` arrays and `post_processor` calibration scalars into `models/banks/<pattern_id>.npz`. `SharedPatchCoreRunner` in `app/onnx_runner.py` caches banks, computes BLAS Euclidean 9-NN scores + `(256, 256)` Gaussian-blurred maps, and `MLModelManager` routes `<pattern_id>.npz` hits there while falling back to `OnnxPatchcoreSession`.

**Tech Stack:** Python 3.12 (`.venv`), PyTorch, Anomalib 2.0 (`Patchcore`), ONNX / `onnxruntime`, NumPy, OpenCV (`cv2`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-shared-patchcore-backbone-design.md`

## Global Constraints
- Never install Python packages outside `.venv`; run all Python/pytest commands via `.venv\Scripts\python.exe`.
- Backbone ONNX output shape: `(B, 1024, 1536)` raw unnormalized patch embeddings from `256x256` ImageNet-normalized input; exported as a single self-contained file (`save_as_external_data=False`).
- Memory banks stored as `float16` in `.npz` and cast to `float32` on load.
- Non-breaking wiring: if `models/onnx/patchcore_backbone_wrn50.onnx` or `models/banks/<pattern_id>.npz` is absent, existing `OnnxPatchcoreSession` (`patchcore_{woven,knitted}.onnx`) behavior and tests remain unchanged.

## Review Focus
- **OpenVINO telemetry permission error in sandboxed/offline runs:** Anomalib imports `openvino` which may fail on `openvino_ga_cid` if `CI`/`DISABLE_OPENVINO_TELEMETRY` isn't set or if `torch.load` is used directly without importing `anomalib` in `extract_ckpt_banks.py`; `extract_ckpt_banks.py` must use `torch.load` directly without requiring `anomalib`.
- **Nested `.ckpt` directory discovery:** `models/` contains nested folders (`woven_floral/Patchcore/woven_floral/v0..v4/weights/lightning/model.ckpt`, `woven_blue plaid/woven_plaid_best.ckpt`, `last.ckpt`). `--ckpt-dir` must group by pattern folder, pick one best checkpoint per pattern, and normalize `<pattern_id>` to match `MLModelManager._build_pattern_key` (`knitted_` -> `knitten_`).
- **NaN calibration scalars in `post_processor`:** Anomalib `PostProcessor` initializes uncalibrated buffers (`_image_threshold`, `image_min`, etc.) to `NaN`. Both `extract_ckpt_banks.py` and `SharedPatchCoreRunner` must ignore non-finite scalars and fall back to `normalize_map` / clipped raw score.
- **Small memory banks (`M < 9`) in ephemeral few-shot mode:** `num_neighbors=9` must clamp `k = min(num_neighbors, M)` so 1-shot or tiny banks do not raise `argpartition`/`argsort` index errors.
- **Zero-norm / floating-point negative variance in BLAS distance:** `||Q||^2 + ||B||^2 - 2 Q @ B.T` can produce tiny negative values (e.g. `-1e-6`) due to float32 rounding; clamp with `np.maximum(..., 0.0)` before `np.sqrt`.

---

### Task 1: One-Time Anomalib Backbone Export Script (`scripts/export_anomalib_wrn50_backbone.py`)

**Files:**
- Create: `scripts/export_anomalib_wrn50_backbone.py`
- Test: `tests/test_onnx_runner.py` (helper/module import & wrapper shape test with `pre_trained=False`)

**Interfaces:**
- Produces: `PatchcoreBackboneWrapper(nn.Module)` in `scripts/export_anomalib_wrn50_backbone.py` with `forward(x: torch.Tensor) -> torch.Tensor` returning `(B, 1024, 1536)`.
- Produces: `export_backbone(output_path: Path, pre_trained: bool = True, opset: int = 17) -> Path` and CLI `main()`.

- [ ] **Step 1: Write failing test for `PatchcoreBackboneWrapper` output shape and ONNX export verification**
  Add a unit test in `tests/test_onnx_runner.py` that instantiates `PatchcoreBackboneWrapper` (with `pre_trained=False` via mocked/lightweight `Patchcore` or direct wrapper) and verifies `(1, 3, 256, 256) -> (1, 1024, 1536)` float32 output.
- [ ] **Step 2: Run test to verify it fails**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k backbone_wrapper -v`
  Expected: FAIL (`ModuleNotFoundError` / `ImportError`).
- [ ] **Step 3: Implement `scripts/export_anomalib_wrn50_backbone.py`**
  - Set `os.environ.setdefault("CI", "true")` before importing `anomalib` to avoid OpenVINO telemetry file access issues.
  - Instantiate `Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"], pre_trained=pre_trained)`.
  - `PatchcoreBackboneWrapper` runs `feature_extractor(x)` -> applies `feature_pooler` (`AvgPool2d(3, 1, 1)`) per layer -> `generate_embedding(features)` -> `permute(0, 2, 3, 1).reshape(B, -1, C)` producing `(B, 1024, 1536)`.
  - Export via `torch.onnx.export(..., save_as_external_data=False, dynamo=False)` (or fallback if `save_as_external_data` arg differs, plus `onnx.save_model(..., save_as_external_data=False)` if needed) to `models/onnx/patchcore_backbone_wrn50.onnx` with dynamic batch axis.
  - Verify with `onnxruntime.InferenceSession` that `(1, 3, 256, 256)` produces `(1, 1024, 1536)` finite float32 output matching PyTorch within tolerance.
- [ ] **Step 4: Run test to verify it passes**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k backbone_wrapper -v`
  Expected: PASS.

---

### Task 2: Recursive `.ckpt` to `.npz` Bank Extractor (`scripts/extract_ckpt_banks.py`)

**Files:**
- Create: `scripts/extract_ckpt_banks.py`
- Test: `tests/test_onnx_runner.py`

**Interfaces:**
- Produces: `derive_pattern_id(ckpt_path: Path, ckpt_root: Path) -> str`
- Produces: `discover_pattern_ckpts(ckpt_dir: Path) -> dict[str, Path]`
- Produces: `extract_bank_from_ckpt(ckpt_path: Path, output_path: Path) -> dict[str, Any]`
- Produces: CLI `main()` accepting `--ckpt-dir`, `--ckpt` + `--pattern`, and `--output-dir` (default `models/banks`).

- [ ] **Step 1: Write failing tests for recursive discovery, `pattern_id` normalization, `float16` bank extraction, and `post_processor` stats**
  Add tests in `tests/test_onnx_runner.py` creating synthetic `.ckpt` files via `torch.save` in nested folders (`woven_floral/Patchcore/woven_floral/v0/weights/lightning/model.ckpt`, `woven_floral/Patchcore/woven_floral/v2/weights/lightning/model.ckpt`, `woven_blue plaid/last.ckpt`, `woven_blue plaid/woven_plaid_best.ckpt`, `knitted_plain/knitted_plain_best.ckpt`), verifying:
  - `discover_pattern_ckpts` picks `v2/weights/lightning/model.ckpt` for `woven_floral`, `woven_plaid_best.ckpt` for `woven_blue plaid`, and `knitten_plain` as the key for `knitted_plain`.
  - `extract_bank_from_ckpt` saves `memory_bank` as `np.float16` and extracts finite `image_threshold`, `pixel_threshold`, `image_min`, `image_max`, `pixel_min`, `pixel_max` (ignoring `NaN`).
- [ ] **Step 2: Run test to verify it fails**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k extract_ckpt -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `scripts/extract_ckpt_banks.py`**
  - Implement `derive_pattern_id`, `discover_pattern_ckpts` (ranking `*best*.ckpt` > highest `vN` `model.ckpt` > `last.ckpt` > other `*.ckpt`), and `extract_bank_from_ckpt` using `torch.load(..., map_location="cpu", weights_only=False)`.
  - Extract `model.memory_bank` (or `memory_bank`), cast to `np.float16`, extract finite `post_processor` scalars (`_image_threshold`/`image_threshold`, `_pixel_threshold`/`pixel_threshold`, `image_min`, `image_max`, `pixel_min`, `pixel_max`, `min`, `max`), save `.npz`, and print shape and file size.
- [ ] **Step 4: Run test to verify it passes**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k extract_ckpt -v`
  Expected: PASS.

---

### Task 3: `SharedPatchCoreRunner` in `app/onnx_runner.py`

**Files:**
- Modify: `app/onnx_runner.py`
- Test: `tests/test_onnx_runner.py`

**Interfaces:**
- Consumes: `load_onnx_session_safe`, `preprocess_imagenet_nchw`, `normalize_map` from `app/onnx_runner.py`.
- Produces: `SharedPatchCoreRunner(backbone_onnx: Path, banks_dir: Path | str = "models/banks", num_neighbors: int = 9)` with:
  - `has_bank(pattern_id: str) -> bool`
  - `load_bank(pattern_id: str) -> dict[str, Any]` (thread-safe cache, casts `float16 -> float32`)
  - `extract_patches(image_bgr: np.ndarray) -> np.ndarray` returning `(1024, 1536)` float32
  - `build_ephemeral_bank(support_images_bgr: list[np.ndarray]) -> np.ndarray` returning `(N * 1024, 1536)` float32
  - `predict(image_bgr: np.ndarray, pattern_id: str | None = None, bank_override: np.ndarray | None = None) -> tuple[float, np.ndarray]` returning `(anomaly_score, anomaly_map_256x256_or_resized)` — wait: spec says "(256, 256) anomaly map shape" in `SharedPatchCoreRunner`, so return `(256, 256)` float32!

- [ ] **Step 1: Write failing unit tests in `tests/test_onnx_runner.py`**
  Test:
  1. `.npz` bank loading (casts `float16` -> `float32`, caches in memory, raises `FileNotFoundError` for missing bank).
  2. Euclidean 9-NN scoring (exact match to Anomalib's `1 - softmax(d)[0] * s*` formula, plus `M < 9` small-bank edge case).
  3. `(256, 256)` `float32` anomaly map shape with Gaussian blur (`sigma=4`) and calibrated normalization when stats are present.
  4. `build_ephemeral_bank(support_images_bgr)` + `predict(..., bank_override=...)` for unknown-pattern few-shot frames.
- [ ] **Step 2: Run tests to verify they fail**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k shared_patchcore -v`
  Expected: FAIL (`ImportError: cannot import name 'SharedPatchCoreRunner'`).
- [ ] **Step 3: Implement `SharedPatchCoreRunner` in `app/onnx_runner.py`**
  Implement `SharedPatchCoreRunner` with `RLock` thread safety, BLAS distance helper `_euclidean_distances_sq` / `_euclidean_distances`, 9-NN image score re-weighting, `(32, 32) -> (256, 256)` upsample + `cv2.GaussianBlur(..., ksize=(33, 33), sigmaX=4.0, sigmaY=4.0)`, and optional calibration normalization.
- [ ] **Step 4: Run tests to verify they pass**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k shared_patchcore -v`
  Expected: PASS.

---

### Task 4: Non-Breaking `MLModelManager` Wiring & Full Suite Verification

**Files:**
- Modify: `app/ml_models.py`
- Test: `tests/test_onnx_runner.py`

**Interfaces:**
- Consumes: `SharedPatchCoreRunner` from `app/onnx_runner.py`.
- Modifies: `MLModelManager.__init__`, `MLModelManager.requires_winclip_fewshot`, `MLModelManager.detect_pattern_anomaly`, and `MLModelManager.prewarm` (if applicable).

- [ ] **Step 1: Write failing tests in `tests/test_onnx_runner.py`**
  Test:
  1. `MLModelManager` lazily instantiates `SharedPatchCoreRunner` when `models/onnx/patchcore_backbone_wrn50.onnx` exists, and routes `detect_pattern_anomaly` to `SharedPatchCoreRunner` when `models/banks/<pattern_id>.npz` exists (and `requires_winclip_fewshot` returns `False`).
  2. When `models/banks/<pattern_id>.npz` does NOT exist, `MLModelManager` falls back to `OnnxPatchcoreSession` (`patchcore_{woven,knitted}.onnx`) without breaking existing behavior.
- [ ] **Step 2: Run tests to verify they fail**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_onnx_runner.py -k shared_runner_routing -v`
  Expected: FAIL.
- [ ] **Step 3: Wire `SharedPatchCoreRunner` into `app/ml_models.py`**
  - Import `SharedPatchCoreRunner` from `.onnx_runner`.
  - In `MLModelManager.__init__`: set `self.banks_dir = self.model_dir / "banks"`, `self._shared_patchcore_runner: SharedPatchCoreRunner | None = None`, and `self._shared_patchcore_lock = threading.Lock()`, plus helper `_get_shared_patchcore_runner() -> SharedPatchCoreRunner | None` that lazily instantiates `SharedPatchCoreRunner` if `self.onnx_dir / "patchcore_backbone_wrn50.onnx"` exists.
  - In `requires_winclip_fewshot`: return `False` if a shared bank exists (`(self.banks_dir / f"{pattern_key}.npz").is_file()` and backbone ONNX exists).
  - In `detect_pattern_anomaly`: if shared runner is available and `runner.has_bank(pattern_key)`, call `runner.predict(image_bgr, pattern_id=pattern_key)`, resize anomaly map to `image_bgr.shape[:2]` if needed for heatmap/overlay consistency (wait: `detect_pattern_anomaly` returns `anomaly_map` matching `image_bgr.shape[:2]` in `OnnxPatchcoreSession` and `PatchcoreCkptRunner`—let's check `app/ml_models.py`! If `image_bgr` is `(H, W)`, `build_heatmap(anomaly_map)` works on any 2D map, and callers may expect `image_bgr.shape[:2]` or `(256, 256)`; resizing only if `anomaly_map.shape != image_bgr.shape[:2]` in `detect_pattern_anomaly` keeps `SharedPatchCoreRunner.predict()` returning `(256, 256)` while keeping `MLModelManager` 100% compatible with callers!).
- [ ] **Step 4: Run full test suite**
  Run: `.venv\Scripts\python.exe -m pytest`
  Expected: All tests PASS.
