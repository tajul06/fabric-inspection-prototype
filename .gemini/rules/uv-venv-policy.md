# Strict `uv` and Local `.venv` Policy

All AI agents working in this repository MUST obey these rules without exception:

1. **Local `.venv` only:** Never install Python packages globally, into user site-packages, or into any environment other than `<repo-root>\.venv`.
2. **`uv` only:** Never invoke `pip`, `pip3`, `python -m pip`, or `python -m venv`. Always use `uv`:
   - Create venv: `uv venv --python 3.12 .venv`
   - Install packages: `uv pip install --python .venv\Scripts\python.exe <packages or -r requirement_cpu1.txt>`
   - Check environment: `uv pip check --python .venv\Scripts\python.exe`
3. **Never bypass `.venv`:** Never run `uv pip install --system`.
4. **Execution:** Always run scripts and tests with `.venv\Scripts\python.exe` (e.g. `.venv\Scripts\python.exe -m pytest`).
