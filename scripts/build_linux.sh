#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -x ".venv/bin/pyinstaller" ]; then
    PYINSTALLER=".venv/bin/pyinstaller"
else
    PYINSTALLER="pyinstaller"
fi

"$PYINSTALLER" FabricQC.spec --noconfirm --clean

DIST_DIR="$ROOT_DIR/dist/FabricQC"

for rel in "models/onnx" "models/banks" "models/support" "samples"; do
    if [ -d "$ROOT_DIR/$rel" ]; then
        mkdir -p "$DIST_DIR/$rel"
        if [ "$rel" = "models/onnx" ]; then
            find "$ROOT_DIR/$rel" -maxdepth 1 -type f ! -name 'patchcore_knitted.onnx' ! -name 'patchcore_woven.onnx' -exec cp {} "$DIST_DIR/$rel/" \;
        else
            cp -r "$ROOT_DIR/$rel/." "$DIST_DIR/$rel/" 2>/dev/null || true
        fi
    fi
done

mkdir -p "$DIST_DIR/processed"

cat > "$DIST_DIR/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/FabricQC" "$@"
EOF
chmod +x "$DIST_DIR/run.sh"

tar -C "$ROOT_DIR/dist" -czf "$ROOT_DIR/dist/FabricQC-linux-x64.tar.gz" FabricQC
echo "Linux bundle created: $ROOT_DIR/dist/FabricQC-linux-x64.tar.gz"
