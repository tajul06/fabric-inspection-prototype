# Design: Local `.venv` Rebuild with `uv`, Strict Agent Policy, and Bug Fixes

**Date:** 2026-12-09  
**Size:** Small change  

## Intent & Why
Rebuild the project's local `.venv` cleanly using `uv` and `requirement_cpu1.txt`, enforce a strict repo-level policy so no AI agent installs packages outside the local `.venv` or bypasses `uv`, and audit/fix bugs in `app/`.

## Goals, Non-Goals, Anti-Goals
- **Goals:**
  - Remove the existing `.venv` and create a fresh `.venv` using `uv` with `requirement_cpu1.txt` (plus `pytest` for running the test suite).
  - Add repo-local agent policy files (`AGENTS.md`, `CLAUDE.md`, `.gemini/rules/uv-venv-policy.md`) and `uv.toml` so any agent must use `uv` targeting `.venv` and never use bare `pip` or global/system Python installs.
  - Update `build_cpu.bat`, `build_cuda.bat`, and `setup_instructions.md` to use `uv venv` and `uv pip install`.
  - Perform a thorough bug audit of `app/` and fix confirmed bugs (starting with `app/routes/adapt.py`, `app/routes/profiles.py`, `app/routes/main.py`, `app/models.py`, and `app/init.py`), verified by `pytest`.
- **Non-Goals:**
  - Converting `requirements*.txt` to `pyproject.toml` / `uv.lock`.
  - Writing global user-level agent rules outside this repository.
- **Anti-Goals:**
  - Leaving `.venv` in a half-installed or untested state.
  - Breaking existing tests or changing ML model checkpoint behavior unexpectedly.

## Constraints
- Windows PowerShell environment with `uv 0.13.1`.
- Target dependency file: `requirement_cpu1.txt`.
- Must keep existing 45 tests passing and add regression tests for any bugs fixed.

## Approaches Considered
- **Approach A (Selected): Repo-contained `uv` + multi-agent policy files**
  - Uses `uv venv` + `uv pip install -r requirement_cpu1.txt` into `.venv`, keeps `requirements*.txt` workflow intact, and enforces policy via `AGENTS.md`, `CLAUDE.md`, `.gemini/rules/uv-venv-policy.md`, and `uv.toml`.
  - *Tradeoff:* Policy is scoped to this repo only, without changing dependency format.
- **Approach B (Not selected): `pyproject.toml` + `uv sync` + global rules**
  - *Tradeoff:* Requires migrating away from `requirements*.txt` and modifying global user config.

## Key Decisions
- Keep `requirement_cpu1.txt` as the primary CPU dependency file; install `pytest` into `.venv` as well so tests run inside `.venv`.
- Enforce `uv` + `.venv`-only installs across Antigravity, Claude Code, Codex, and Cursor via repo-root policy files and `.gemini/rules/`.
- Audit `app/` (`ml_models.py`, `routes/`, `models.py`, `utils.py`, `config.py`) for bugs, fix them cleanly, and verify with `.venv\Scripts\python.exe -m pytest`.
