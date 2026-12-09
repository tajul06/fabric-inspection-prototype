# Local `.venv` Rebuild with `uv`, Strict Agent Policy, and Bug Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild `.venv` cleanly using `uv` and `requirement_cpu1.txt`, enforce a strict repo-local `uv` + `.venv`-only package installation policy for all agents, and fix confirmed bugs in `app/` verified by `pytest`.

**Architecture:** Replace `.venv` using `uv venv` and `uv pip install`, add repo-level agent policy files (`AGENTS.md`, `CLAUDE.md`, `.gemini/rules/uv-venv-policy.md`, `uv.toml`) and update build/setup docs to use `uv`, then apply targeted bug fixes with TDD regression tests across `app/routes/`, `app/ml_models.py`, `app/models.py`, and `app/init.py`.

**Tech Stack:** Python 3.14, `uv` 0.13.1, Flask, Flask-SQLAlchemy, PyTorch 2.6.0, Anomalib 2.0.0, OpenCV, pytest.

**Spec:** [docs/superpowers/specs/2026-12-09-uv-venv-policy-and-bugfix-design.md](../specs/2026-12-09-uv-venv-policy-and-bugfix-design.md)

## Global Constraints

- Use `uv` exclusively for virtual environment creation and package installation; never run bare `pip` or install outside `.venv`.
- Target dependency file is `requirement_cpu1.txt` (plus `pytest` for running tests).
- Policy files are repo-local only (do not modify global user rules outside this repo).
- Preserve existing 45 passing tests and add regression tests for every bug fixed.
- Model weights will be added later by the user; checkpoint loading must remain compatible with `torch==2.6.0` and graceful when weights are absent.

## Review Focus

- `torch.load` in `app/ml_models.py` failing with `UnpicklingError` under PyTorch 2.6.0 (`weights_only=True` default) when the user adds `.pt`/`.ckpt` weights later.
- `/adapt` route silently bypassing WinCLIP when `normal_samples` are uploaded because `pattern_mode="unknown"` is omitted.
- `/api/blend` crashing with `ValueError` when `alpha` is `NaN` or `inf`.
- `/profiles` crashing with `500` when threshold form fields contain non-numeric strings.
- `uv` failing to resolve or install `requirement_cpu1.txt` into `.venv` on Windows Python 3.14 without `pytest` available.

---

### Task 1: Remove old `.venv` and rebuild with `uv` + `requirement_cpu1.txt`

**Files:**
- Recreate: `.venv/` (from `requirement_cpu1.txt` + `pytest`)

**Interfaces:**
- Produces: `.venv\Scripts\python.exe` with `requirement_cpu1.txt` and `pytest` installed.

- [ ] **Step 1: Remove existing `.venv` and create a fresh `.venv` with `uv`**

Run:
```powershell
if (Test-Path .venv) { Remove-Item -Recurse -Force .venv }; uv venv .venv
```
Expected: `.venv` directory created cleanly by `uv`.

- [ ] **Step 2: Install `requirement_cpu1.txt` and `pytest` into `.venv` using `uv`**

Run:
```powershell
uv pip install --python .venv\Scripts\python.exe -r requirement_cpu1.txt pytest
```
Expected: All packages resolve and install into `.venv` with exit code 0.

- [ ] **Step 3: Verify baseline tests pass in the new `.venv`**

Run:
```powershell
.venv\Scripts\python.exe -m pytest -q
```
Expected: `45 passed` with exit code 0.

---

### Task 2: Add strict `uv` + local `.venv` agent policy and update build/setup scripts

**Files:**
- Create: `AGENTS.md`
- Create: `CLAUDE.md`
- Create: `.gemini/rules/uv-venv-policy.md`
- Create: `uv.toml`
- Modify: `build_cpu.bat`
- Modify: `build_cuda.bat`
- Modify: `setup_instructions.md`

**Interfaces:**
- Produces: Repo-local policy files forbidding global/system Python installs and bare `pip`, requiring `uv` targeting `.venv`.

- [ ] **Step 1: Create `uv.toml` to bind `uv` to the local `.venv` and disallow system installs**

Create `uv.toml` with `python-preference = "only-system"` / local venv guidance or `pip` target settings supported by `uv 0.13.1` (verify with `uv --help` / `uv pip --help`).

- [ ] **Step 2: Create `AGENTS.md`, `CLAUDE.md`, and `.gemini/rules/uv-venv-policy.md`**

Each file must state the strict policy:
1. Never install Python packages into global/system Python or outside `.venv`.
2. Never run bare `pip`, `pip3`, or `python -m pip`.
3. Always use `uv venv .venv` and `uv pip install --python .venv\Scripts\python.exe ...` (or `uv run --python .venv\Scripts\python.exe ...`).
4. Always run Python/pytest via `.venv\Scripts\python.exe`.

- [ ] **Step 3: Update `build_cpu.bat`, `build_cuda.bat`, and `setup_instructions.md` to use `uv`**

Replace `python -m venv .venv` and `pip install` with `uv venv .venv` and `uv pip install --python .venv\Scripts\python.exe -r ...`.

- [ ] **Step 4: Verify `uv` policy files and commit**

Run:
```powershell
uv pip check --python .venv\Scripts\python.exe
```
Expected: Exit code 0 (or clean check output). Commit policy and build script updates.

---

### Task 3: Fix `/adapt` WinCLIP `pattern_mode`, `/profiles` float validation, `/api/blend` `NaN` handling, `datetime.utcnow`, stray `app/init.py`, and PyTorch 2.6 `torch.load`

**Files:**
- Modify: `app/routes/adapt.py:158,220`
- Modify: `app/routes/profiles.py:19-21`
- Modify: `app/routes/main.py:287-293`
- Modify: `app/models.py:1,13,39,47`
- Modify: `app/ml_models.py:76,534,669`
- Delete: `app/init.py`
- Test: `tests/test_bugfixes.py`

**Interfaces:**
- Consumes: `.venv\Scripts\python.exe -m pytest`
- Produces: Regression tests in `tests/test_bugfixes.py` covering all 5 bug fixes.

- [ ] **Step 1: Write failing tests in `tests/test_bugfixes.py`**

Add tests for:
1. `test_blend_api_rejects_nan_alpha(client)` — POST `/api/blend` with `{"result_id": "0"*32, "alpha": "nan"}` returns HTTP 400.
2. `test_profiles_rejects_invalid_float_thresholds(client)` — POST `/profiles/` with `image_threshold="abc"` does not 500 (returns 302 redirect with flash warning).
3. `test_adapt_winclip_passes_pattern_mode_unknown(client, monkeypatch)` — POST `/adapt/` with `adapt_action="detector"` and an image verifies `MLModelManager.inspect` is called with `pattern_mode="unknown"`.
4. `test_inspection_record_default_created_at_is_timezone_aware(app)` — `InspectionRecord.created_at.default.arg(None)` returns a timezone-aware UTC `datetime` (or verify `datetime.now(timezone.utc)`).
5. `test_torch_load_uses_weights_only_false(tmp_path)` — verify `app/ml_models.py` loads checkpoints containing non-tensor metadata (e.g., `class_to_idx` / `Path`) without PyTorch 2.6 `UnpicklingError`.

- [ ] **Step 2: Run new tests to verify they fail**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_bugfixes.py -v
```
Expected: FAIL on the unfixed bugs.

- [ ] **Step 3: Implement fixes**

1. `app/routes/adapt.py`: Pass `pattern_mode="unknown"` in both `manager.inspect(...)` calls (lines 158 and 220).
2. `app/routes/profiles.py`: Parse `image_threshold`, `pixel_threshold`, `min_component_area` safely with `try/except ValueError`, flashing a warning and redirecting on invalid input.
3. `app/routes/main.py`: In `blend_api()`, check `if not math.isfinite(alpha): raise ValueError("Invalid alpha")` before clamping.
4. `app/models.py`: Replace `datetime.utcnow` with `lambda: datetime.now(timezone.utc)`.
5. `app/ml_models.py`: Pass `weights_only=False` to `torch.load(...)` at lines 76, 534, and 669 (matching line 230) so PyTorch 2.6.0 loads trusted local `.pt`/`.ckpt` checkpoints cleanly when weights are added later.
6. Remove stray `app/init.py`.

- [ ] **Step 4: Run full test suite to verify everything passes**

Run:
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Expected: All tests pass (45 existing + 5 new = 50 passed) with exit code 0.

- [ ] **Step 5: Commit fixes and tests**

```powershell
git add app/ tests/test_bugfixes.py
git commit -m "fix: resolve adapt WinCLIP mode, route validation, torch.load, and UTC bugs"
```
