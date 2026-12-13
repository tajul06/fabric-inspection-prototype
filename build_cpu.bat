@echo off
setlocal

if not exist .venv (
    uv venv --python 3.12 .venv
    if errorlevel 1 exit /b %errorlevel%
)

uv pip install --python .venv\Scripts\python.exe -r requirements.txt pyinstaller==6.14.1
if errorlevel 1 exit /b %errorlevel%

.venv\Scripts\pyinstaller.exe --clean --noconfirm main.spec
if errorlevel 1 exit /b %errorlevel%

if not exist dist\models\onnx mkdir dist\models\onnx
if not exist dist\models\banks mkdir dist\models\banks
if not exist dist\models\cache mkdir dist\models\cache
if not exist dist\models\support mkdir dist\models\support

echo CPU build complete. Output in dist\main.exe (keep models\ external alongside main.exe)
