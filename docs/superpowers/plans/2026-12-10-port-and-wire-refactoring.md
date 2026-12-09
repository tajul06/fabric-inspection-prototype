# Port and Wire Refactored Architecture onto `v2` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the refactored architecture (`interfaces`, `adapters`, `classifiers`, `detectors`, `repositories`, `inspection_helpers`) from `worktree-refactor+professional-quality` onto `v2`, wire `MLModelManagerAdapter` into `main.py` and `adapt.py`, preserve all `v2` bug fixes, and pass 100% of tests with zero skips.

**Architecture:** Copy the clean modular packages onto `v2` (without `app/legacy/ml_models.py` or `app/init.py`), update `get_model_manager()` in `app/routes/main.py` and `app/routes/adapt.py` to return `MLModelManagerAdapter(MLModelManager(...))` (preserving `.inspect(...)` and `MLModelManager` attributes via delegation), and unskip the 4 skipped unit tests.

**Tech Stack:** Python 3.12, `uv`, Flask, SQLAlchemy, PyTorch 2.6.0, Anomalib 2.0.0, pytest.

**Spec:** [docs/superpowers/specs/2026-12-10-port-and-wire-refactoring-design.md](../specs/2026-12-10-port-and-wire-refactoring-design.md)

## Global Constraints

- Commit ONLY to branch `v2`. Never touch `main`.
- Always use `.venv\Scripts\python.exe -m pytest` to run tests.
- Preserve all `v2` bug fixes (`weights_only=False`, `pattern_mode="unknown"`, `/profiles` & `/api/blend` validation, `timezone.utc`, `.gitignore`, `uv` policy).
- Zero skipped tests and zero failures at completion.

---

### Task 1: Port refactored modules and tests onto `v2`

**Files:**
- Create on `v2`: `app/interfaces/__init__.py`, `app/adapters/__init__.py`, `app/adapters/ml_model_manager_adapter.py`, `app/classifiers/__init__.py`, `app/classifiers/fabric_classifier.py`, `app/classifiers/pattern_classifier.py`, `app/detectors/__init__.py`, `app/detectors/anomaly_detector.py`, `app/detectors/patchcore_detector.py`, `app/detectors/winclip_detector.py`, `app/repositories/__init__.py`, `app/repositories/inspection_repository.py`, `app/routes/inspection_helpers.py`
- Create on `v2`: `tests/test_adapter_phase1.py`, `tests/test_anomaly_detectors.py`, `tests/test_fabric_classifier.py`, `tests/test_inspection_helpers.py`, `tests/test_pattern_classifier.py`

- [ ] **Step 1:** Copy the refactored packages and test files from `.claude/worktrees/refactor+professional-quality/` onto `v2`.
- [ ] **Step 2:** Verify `MLModelManagerAdapter` delegates attribute access (`__getattr__`) to `self._manager` so routes like `/adapt` (`manager.project_root`, `manager.knitted_proto_classifier`, etc.) continue working seamlessly.

---

### Task 2: Refactor `app/routes/main.py` and wire `MLModelManagerAdapter` into `main.py` and `adapt.py`

**Files:**
- Modify: `app/routes/main.py`
- Modify: `app/routes/adapt.py`

- [ ] **Step 1:** Update `app/routes/main.py` (`inspection()`) to use `parse_inspection_request`, `process_inspection_result`, and `InspectionRepository` (keeping `v2`'s `math.isfinite(alpha)` fix in `blend_api()`).
- [ ] **Step 2:** Update `get_model_manager()` in `app/routes/main.py` and `app/routes/adapt.py` to return `MLModelManagerAdapter(MLModelManager(Path(current_app.config["MODEL_DIR"])))`.
- [ ] **Step 3:** Update `tests/test_bugfixes.py::test_adapt_winclip_passes_pattern_mode_unknown` if needed, or verify `MLModelManagerAdapter.inspect` delegates `pattern_mode="unknown"` cleanly.

---

### Task 3: Unskip the 4 skipped unit tests and verify full suite on `v2`

**Files:**
- Modify: `tests/test_fabric_classifier.py`, `tests/test_pattern_classifier.py`, `tests/test_anomaly_detectors.py`

- [ ] **Step 1:** Inspect the 4 skipped tests and replace `@pytest.mark.skip` / `pytest.skip` with real assertions using synthetic models/images or `MLModelManager` fallback paths.
- [ ] **Step 2:** Remove any stale `tests/baseline_results.json` and run `.venv\Scripts\python.exe -m pytest -v`.
- [ ] **Step 3:** Commit all changes to `v2`.
