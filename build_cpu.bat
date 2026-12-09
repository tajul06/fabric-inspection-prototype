@echo off
setlocal

if not exist .venv (
    uv venv --python 3.12 .venv
)

uv pip install --python .venv\Scripts\python.exe -r requirement_cpu1.txt pyinstaller==6.14.1
.venv\Scripts\pyinstaller.exe --clean --noconfirm main.spec

echo CPU build complete. Output in dist\
