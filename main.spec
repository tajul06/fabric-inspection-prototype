# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Fabric Inspection HMI.

Bundles Flask templates and static assets inside dist/main.exe while keeping
all ML artifacts (models/onnx, models/cache, models/support) externalized next
to the executable.
"""

from PyInstaller.utils.hooks import collect_dynamic_libs

onnxruntime_binaries = collect_dynamic_libs("onnxruntime")

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=onnxruntime_binaries,
    datas=[
        ("app/templates", "app/templates"),
        ("app/static", "app/static"),
    ],
    hiddenimports=[
        "waitress",
        "onnxruntime",
        "app.camera",
        "app.onnx_runner",
        "app.adapters",
        "app.classifiers",
        "app.detectors",
        "app.repositories",
        "app.routes",
        "app.routes.main",
        "app.routes.profiles",
        "app.routes.adapt",
        "app.routes.inspection_helpers",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="main",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
