@echo off
setlocal

if not exist .venv (
    uv venv --python 3.12 .venv
)

uv pip install --python .venv\Scripts\python.exe -r requirements_cuda.txt
.venv\Scripts\pyinstaller.exe --clean --noconfirm main.spec

echo CUDA build complete. Output in dist\
