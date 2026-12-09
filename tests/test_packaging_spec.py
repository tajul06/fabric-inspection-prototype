import ast
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT_DIR / "main.spec"
BUILD_CPU_PATH = ROOT_DIR / "build_cpu.bat"
BUILD_CUDA_PATH = ROOT_DIR / "build_cuda.bat"


def _extract_analysis_kwargs(spec_text: str) -> tuple[list[str], dict[str, ast.AST]]:
    tree = ast.parse(spec_text, filename=str(SPEC_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Analysis":
            scripts: list[str] = []
            if node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
                scripts = [
                    elt.value
                    for elt in node.args[0].elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
            kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            return scripts, kwargs
    raise AssertionError("main.spec must define an Analysis(...) call")


def _extract_string_pairs(node: ast.AST) -> list[tuple[str, str]]:
    assert isinstance(node, (ast.List, ast.Tuple)), "datas must be a list or tuple"
    pairs: list[tuple[str, str]] = []
    for elt in node.elts:
        assert isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) == 2
        src, dst = elt.elts
        assert isinstance(src, ast.Constant) and isinstance(src.value, str)
        assert isinstance(dst, ast.Constant) and isinstance(dst.value, str)
        pairs.append((src.value.replace("\\", "/"), dst.value.replace("\\", "/")))
    return pairs


def _extract_string_list(node: ast.AST) -> list[str]:
    assert isinstance(node, (ast.List, ast.Tuple)), "hiddenimports must be a list or tuple"
    items: list[str] = []
    for elt in node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str)
        items.append(elt.value)
    return items


def test_main_spec_bundles_ui_and_keeps_models_external():
    assert SPEC_PATH.is_file(), "main.spec must exist at repository root"
    spec_text = SPEC_PATH.read_text(encoding="utf-8")

    scripts, kwargs = _extract_analysis_kwargs(spec_text)
    assert "run.py" in scripts

    assert "datas" in kwargs, "Analysis(...) must define datas"
    datas = _extract_string_pairs(kwargs["datas"])
    assert ("app/templates", "app/templates") in datas
    assert ("app/static", "app/static") in datas

    for src, dst in datas:
        assert "models" not in src.lower().split("/"), f"models/ must stay external, found src={src!r}"
        assert "models" not in dst.lower().split("/"), f"models/ must stay external, found dst={dst!r}"

    assert "hiddenimports" in kwargs, "Analysis(...) must define hiddenimports"
    hiddenimports = set(_extract_string_list(kwargs["hiddenimports"]))
    for required in ("waitress", "onnxruntime", "app.camera", "app.onnx_runner"):
        assert required in hiddenimports, f"Missing required hidden import: {required}"

    tree = ast.parse(spec_text, filename=str(SPEC_PATH))
    exe_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "EXE"
    ]
    assert exe_calls, "main.spec must define an EXE(...) call"
    exe_names = [
        kw.value.value
        for call in exe_calls
        for kw in call.keywords
        if kw.arg == "name" and isinstance(kw.value, ast.Constant)
    ]
    assert "main" in exe_names, "EXE(...) must produce name='main' (dist/main.exe)"

    tree_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Tree"
    ]
    for call in tree_calls:
        for arg in call.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                assert "models" not in arg.value.lower(), "Tree(...) must not bundle models/"


def test_build_scripts_use_uv_and_main_spec():
    for script_path in (BUILD_CPU_PATH, BUILD_CUDA_PATH):
        assert script_path.is_file(), f"{script_path.name} must exist"
        content = script_path.read_text(encoding="utf-8")
        assert "uv venv --python 3.12 .venv" in content
        assert "uv pip install --python .venv\\Scripts\\python.exe" in content
        assert ".venv\\Scripts\\pyinstaller.exe" in content
        assert "main.spec" in content
        assert "--add-data" not in content.lower()
        assert "dist\\models\\onnx" in content
        assert "dist\\models\\cache" in content
        assert "dist\\models\\support" in content
