# Multi-Fault Per-Box Classification, Hysteresis Thresholding & Admin Presets Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement hysteresis thresholding in `compute_four_point_score()`, per-box ProtoNet classification in `MLModelManager` + `inspection_helpers.py`, multi-fault labels in `draw_defect_bounding_boxes()` + `inspection.js`, and practical defaults + sensitivity presets in Admin calibration.

**Architecture:** `compute_four_point_score()` segments defects with two-stage hysteresis without morphological closing/dilation, `MLModelManager.classify_defect_boxes()` crops each bbox with 18% padding and calls `proto_classifier.predict_topk()`, `process_inspection_result()` attaches `defect_class`/`confidence` and `detected_classes` before drawing overlays, and the Admin form provides Strict/Balanced/Lenient preset buttons.

**Tech Stack:** Python 3.12 (`.venv`), NumPy, OpenCV, Flask/SQLAlchemy, Vanilla JS, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-multi-fault-hysteresis-presets-design.md`

---

### Task 1: Hysteresis Thresholding & Multi-Fault Box Labels (`app/utils.py`)
**Files:**
- Modify: `app/utils.py`
- Test: `tests/test_schema_and_scoring.py`

- [ ] **Step 1: Write failing tests in `tests/test_schema_and_scoring.py`** for hysteresis thresholding:
  - Thin 1-px bridge (`0.40`) connected to a strong peak (`0.80`) is preserved as one component at `mask_threshold=0.60`.
  - Isolated weak noise (`0.42`) with no strong seed is ignored (`0` defects).
  - Two nearby strong peaks separated by a `< weak_thresh` gap stay 2 separate defects (not merged).
- [ ] **Step 2: Run test to verify it fails**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_schema_and_scoring.py -k hysteresis -v`
- [ ] **Step 3: Implement `build_hysteresis_mask()` and update `compute_four_point_score()` & `draw_defect_bounding_boxes()` in `app/utils.py`**
- [ ] **Step 4: Run test to verify it passes**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_schema_and_scoring.py -v`

### Task 2: Per-Box ProtoNet Classification (`app/ml_models.py` & `app/routes/inspection_helpers.py`)
**Files:**
- Modify: `app/ml_models.py`
- Modify: `app/routes/inspection_helpers.py`
- Test: `tests/test_inspection_helpers.py`

- [ ] **Step 1: Write failing test in `tests/test_inspection_helpers.py`** verifying that when `compute_four_point_score()` finds 2 distinct boxes, each `defects[i]` gets its own `defect_class` and `confidence` from `proto_classifier.predict_topk(crop)`, `detected_classes` contains both unique classes, and top-level `anomaly_class` reflects the highest-scoring defect.
- [ ] **Step 2: Run test to verify it fails**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_inspection_helpers.py -k per_box -v`
- [ ] **Step 3: Implement `MLModelManager.classify_defect_boxes()` and wire into `process_inspection_result()` & `execute_inspection_pipeline()`**
- [ ] **Step 4: Run test to verify it passes**
  Run: `.venv\Scripts\python.exe -m pytest tests/test_inspection_helpers.py -v`

### Task 3: Multi-Fault UI Labels & Admin Presets (`inspection.js`, `index.html`, `admin.js`, `models.py`, `profiles.py`, `profiles.html`)
**Files:**
- Modify: `app/static/js/inspection.js`
- Modify: `app/templates/index.html`
- Modify: `app/static/js/admin.js`
- Modify: `app/models.py`
- Modify: `app/routes/profiles.py`
- Modify: `app/templates/profiles.html`
- Test: `tests/test_hmi_shell.py` / `tests/test_schema_and_scoring.py`

- [ ] **Step 1: Update `inspection.js` (`#metric-defect` uses `detected_classes`), `models.py`, `profiles.py`, `profiles.html`, `index.html` (defaults `0.50`/`0.55` + Strict/Balanced/Lenient preset buttons), and `admin.js` (preset click handlers + reset to `0.50`/`0.55`).**
- [ ] **Step 2: Add/update assertions in `tests/test_hmi_shell.py` for preset buttons and `0.50`/`0.55` defaults.**
- [ ] **Step 3: Run full test suite**
  Run: `.venv\Scripts\python.exe -m pytest`
