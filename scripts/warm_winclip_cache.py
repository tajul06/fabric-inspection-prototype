"""One-time warmup script to download and cache WinCLIP weights under models/cache."""

from __future__ import annotations

import os
from pathlib import Path


def _directory_size_bytes(path: Path) -> tuple[int, int]:
    total_bytes = 0
    file_count = 0
    for entry in path.rglob("*"):
        if entry.is_file():
            total_bytes += entry.stat().st_size
            file_count += 1
    return total_bytes, file_count


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cache_dir = project_root / "models" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["ONLINE_CACHE_WARMUP"] = "1"
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir)
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    print(f"Warming WinCLIP cache in: {cache_dir}")
    from anomalib.models.image.winclip import WinClipModel

    model = WinClipModel(class_name="fabric", apply_transform=False)
    model.eval()

    total_bytes, file_count = _directory_size_bytes(cache_dir)
    size_mb = total_bytes / (1024 * 1024)
    print(f"WinCLIP weights cached successfully ({file_count} files, {size_mb:.2f} MB / {total_bytes} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
