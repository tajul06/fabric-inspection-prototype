import ast
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT_DIR / "FabricQC.spec"
BUILD_WINDOWS_PATH = ROOT_DIR / "scripts" / "build_windows.ps1"
BUILD_LINUX_PATH = ROOT_DIR / "scripts" / "build_linux.sh"


def test_fabricqc_spec_bundles_ui_excludes_training_deps_and_uses_onedir():
    assert SPEC_PATH.is_file(), "FabricQC.spec must exist at repository root"
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(spec_text, filename=str(SPEC_PATH))

    assert "desktop_app.py" in spec_text
    assert "app" in spec_text and "templates" in spec_text and "static" in spec_text
    assert "onnxruntime" in spec_text
    assert "cv2" in spec_text
    assert "numpy" in spec_text

    for excluded in ("pytest", "torch", "torchvision", "anomalib", "lightning", "matplotlib"):
        assert excluded in spec_text, f"FabricQC.spec should exclude {excluded}"

    exe_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "EXE"
    ]
    assert exe_calls, "FabricQC.spec must define an EXE(...) call"
    exe_names = [
        kw.value.value
        for call in exe_calls
        for kw in call.keywords
        if kw.arg == "name" and isinstance(kw.value, ast.Constant)
    ]
    assert "FabricQC" in exe_names

    collect_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "COLLECT"
    ]
    assert collect_calls, "FabricQC.spec must define COLLECT(...) for --onedir output"


def test_desktop_build_scripts_use_fabricqc_spec():
    assert BUILD_WINDOWS_PATH.is_file(), "scripts/build_windows.ps1 must exist"
    win_text = BUILD_WINDOWS_PATH.read_text(encoding="utf-8")
    assert "FabricQC.spec" in win_text
    assert "FabricQC-win64.zip" in win_text
    assert "processed" in win_text

    assert BUILD_LINUX_PATH.is_file(), "scripts/build_linux.sh must exist"
    linux_text = BUILD_LINUX_PATH.read_text(encoding="utf-8")
    assert "FabricQC.spec" in linux_text
    assert "FabricQC-linux-x64.tar.gz" in linux_text
    assert "run.sh" in linux_text
    assert "processed" in linux_text
