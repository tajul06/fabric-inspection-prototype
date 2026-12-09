# Design: Port and Wire Refactored Architecture onto `v2`

**Date:** 2026-12-10  
**Branch:** `v2` (never commit to `main`)  
**Size:** Small change (porting & wiring existing refactored modules)

## Intent & Why
Bring the modular architecture implemented on `worktree-refactor+professional-quality` onto `v2`, wire `MLModelManagerAdapter` into the live Flask routes so the extracted components actually execute, preserve all `v2` bug fixes and `uv`/`.venv` policies, and ensure all tests pass without skips.

## Goals, Non-Goals, Anti-Goals
- **Goals:**
  - Port `app/interfaces/`, `app/adapters/`, `app/classifiers/`, `app/detectors/`, `app/repositories/`, and `app/routes/inspection_helpers.py` onto `v2`.
  - Refactor `app/routes/main.py` (`inspection()`) to use `inspection_helpers` and `InspectionRepository`.
  - Wire `MLModelManagerAdapter` into `app/routes/main.py` and `app/routes/adapt.py` so `FabricClassifier`, `PatternClassifier`, `PatchcoreDetector`, and `WinClipDetector` are the live inference path.
  - Keep all `v2` bug fixes (`torch.load(..., weights_only=False)`, `pattern_mode="unknown"` on `/adapt`, `/profiles` float validation, `/api/blend` `NaN` guard, `timezone.utc`, `.gitignore`, `uv` policy).
  - Unskip and pass the 4 skipped unit tests (`test_fabric_classifier.py`, `test_pattern_classifier.py`, `test_anomaly_detectors.py`) without requiring external model checkpoints.
- **Non-Goals:**
  - Modifying `main` or `worktree-refactor+professional-quality`.
  - Porting redundant `app/legacy/ml_models.py` or `app/init.py`.
- **Anti-Goals:**
  - Leaving `MLModelManagerAdapter` unused in routes.
  - Breaking any of the 50 passing tests on `v2`.

## Approaches Considered
- **Approach 1 (Selected): Port & wire refactored modules onto `v2`**
  - Ports clean modules, wires `MLModelManagerAdapter` into routes, keeps `v2` fixes, unskips tests, and omits `app/legacy/ml_models.py`.
- **Approach 2 (Not selected): Direct `git merge worktree-refactor+professional-quality`**
  - Leaves `MLModelManagerAdapter` unwired, keeps `app/legacy/ml_models.py` and 4 skipped tests, and risks overriding `v2` fixes.

## Key Decisions
- Leave `.claude/worktrees/refactor+professional-quality` untouched (it is already in `.gitignore`).
- Commit only to branch `v2`.
- Verify with `.venv\Scripts\python.exe -m pytest -v` with zero failures and zero skips.
