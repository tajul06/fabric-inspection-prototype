"""Support library resolution, crop persistence, and prototype reload helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import uuid

import cv2
import numpy as np


_VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _canonical_fabric(raw_label: str) -> str:
    normalized = str(raw_label).strip().lower()
    if normalized in {"knit", "knitted", "knitten"}:
        return "knitted"
    if normalized in {"woven", "weave"}:
        return "woven"
    return normalized


class SupportLibraryManager:
    """Manages Prototypical Network support directories and HITL crop persistence."""

    def __init__(self, model_dir: Path, workspace_roots: list[Path]) -> None:
        self.model_dir = Path(model_dir)
        self.workspace_roots = list(workspace_roots)

    @staticmethod
    def _find_first_existing(candidates: list[Path]) -> Path | None:
        for path in candidates:
            if path.exists():
                return path
        return None

    def resolve_support_root(self, fabric_type: str) -> Path | None:
        fabric = _canonical_fabric(fabric_type)
        if fabric == "knitted":
            candidates: list[Path] = [self.model_dir / "support" / "knitted"]
            for root in self.workspace_roots:
                candidates.extend(
                    [
                        root / "knitten anomaly classifier" / "support",
                        root / "knitted anomaly classifier" / "support",
                        root / "Novel Fabric" / "knitted",
                        root / "Novel Fabric" / "knitten",
                    ]
                )
            return self._find_first_existing(candidates)
        if fabric == "woven":
            candidates = [self.model_dir / "support" / "woven"]
            for root in self.workspace_roots:
                candidates.extend(
                    [
                        root / "woven  anomaly classifier" / "support",
                        root / "woven anomaly classifier" / "support",
                        root / "woven_anomaly_classifier" / "support",
                        root / "Novel Fabric" / "woven",
                    ]
                )
            return self._find_first_existing(candidates)
        return None

    def get_support_counts(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {"knitted": {}, "woven": {}}
        for fabric in ("knitted", "woven"):
            support_root = self.resolve_support_root(fabric)
            if support_root is None or not support_root.exists():
                continue
            counts: dict[str, int] = {}
            for class_dir in sorted(support_root.iterdir()):
                if not class_dir.is_dir():
                    continue
                img_count = sum(
                    1
                    for p in class_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in _VALID_IMAGE_SUFFIXES
                )
                if img_count > 0:
                    counts[class_dir.name] = img_count
            result[fabric] = counts
        return result

    def save_support_crop(
        self,
        fabric_type: str,
        defect_class: str,
        crop_bgr: np.ndarray,
        filename: str | None = None,
    ) -> Path:
        fabric = _canonical_fabric(fabric_type)
        if fabric not in {"knitted", "woven"}:
            raise ValueError(f"Unsupported fabric_type for support crop: {fabric_type}")
        clean_class = str(defect_class or "").strip().lower().replace(" ", "_")
        clean_class = Path(clean_class).name
        if not clean_class or clean_class in {".", ".."}:
            raise ValueError("defect_class must be a valid non-empty class name")

        target_dir = self.model_dir / "support" / fabric / clean_class
        target_dir.mkdir(parents=True, exist_ok=True)

        if filename:
            safe_name = Path(filename).name
            if not Path(safe_name).suffix:
                safe_name = f"{safe_name}.png"
        else:
            safe_name = f"hitl_{uuid.uuid4().hex[:12]}.png"

        target_path = target_dir / safe_name
        ok = cv2.imwrite(str(target_path), crop_bgr)
        if not ok:
            raise RuntimeError(f"Failed to write support crop to {target_path}")
        return target_path

    def reload_classifier_support(self, fabric_type: str, classifier: Any | None) -> dict[str, int]:
        fabric = _canonical_fabric(fabric_type)
        canonical_root = self.model_dir / "support" / fabric
        if classifier is None:
            return self.get_support_counts().get(fabric, {})

        if canonical_root.exists() and hasattr(classifier, "support_root"):
            if Path(classifier.support_root) != canonical_root:
                classifier.support_root = canonical_root
                if hasattr(classifier, "_support_signature"):
                    classifier._support_signature = (0, 0)

        if hasattr(classifier, "reload_support"):
            return classifier.reload_support()

        if hasattr(classifier, "_load_support_prototypes"):
            lock = getattr(classifier, "_lock", None)
            if lock is not None:
                with lock:
                    classifier._support_signature = classifier._compute_support_signature()
                    classifier._load_support_prototypes()
            else:
                classifier._support_signature = classifier._compute_support_signature()
                classifier._load_support_prototypes()
            return self.get_support_counts().get(fabric, {})

        return self.get_support_counts().get(fabric, {})
