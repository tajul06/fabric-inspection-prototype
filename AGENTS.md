# Repository Agent Policy

## Strict Python Environment & Package Installation Policy

1. **NEVER install Python packages outside the local `.venv`.**
   - Do not install into global/system Python, user site-packages (`--user`), or any external environment.
   - Do not pass `--system` to `uv pip install`.
2. **NEVER use bare `pip`, `pip3`, or `python -m pip`.**
   - All environment creation and package installation MUST use `uv`.
3. **Always target the local `.venv`:**
   - Create/recreate the environment (Python 3.12 for `torch==2.6.0` / `anomalib==2.0.0` compatibility):
     `uv venv --python 3.12 .venv`
   - Install dependencies:
     `uv pip install --python .venv\Scripts\python.exe -r requirement_cpu1.txt`
   - Run Python, Flask, or pytest:
     `.venv\Scripts\python.exe run.py`
     `.venv\Scripts\python.exe -m pytest`
4. **Verify before claiming completion:**
   - Always run `.venv\Scripts\python.exe -m pytest` after code or dependency changes.
