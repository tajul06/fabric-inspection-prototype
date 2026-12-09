# Claude Code Repository Rules

@AGENTS.md

## Mandatory Environment Enforcement
- **ONLY** use `uv` for virtual environments and package management.
- **NEVER** run `pip`, `pip3`, `python -m pip`, or `uv pip install --system`.
- **ONLY** install into and execute from the local `.venv` (`.venv\Scripts\python.exe`).
