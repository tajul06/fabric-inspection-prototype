# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller --onedir spec for Fabric-QC."""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT_DIR = Path(SPECPATH).resolve()

datas = [
    (str(ROOT_DIR / "app" / "templates"), str(Path("app") / "templates")),
    (str(ROOT_DIR / "app" / "static"), str(Path("app") / "static")),
]
binaries = []
hiddenimports = []

for pkg in ("onnxruntime", "cv2", "numpy"):
    hiddenimports += collect_submodules(pkg)
    datas += collect_data_files(pkg)
    binaries += collect_dynamic_libs(pkg)

try:
    hiddenimports += collect_submodules("webview")
    datas += collect_data_files("webview")
    binaries += collect_dynamic_libs("webview")
except Exception:
    pass

a = Analysis(
    [str(ROOT_DIR / "desktop_app.py")],
    pathex=[str(ROOT_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "torch",
        "torchvision",
        "anomalib",
        "lightning",
        "matplotlib",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FabricQC",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="FabricQC",
)
