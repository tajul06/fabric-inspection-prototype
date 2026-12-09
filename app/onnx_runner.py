"""Server-side ONNX Runtime inference runners and pure-NumPy ProtoNet classifier."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from .utils import normalize_map

try:
    import onnxruntime as ort

    HAS_ONNXRUNTIME = True
except Exception:  # pragma: no cover
    ort = None  # type: ignore
    HAS_ONNXRUNTIME = False


LOGGER = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 0.0:
        return np.full_like(arr, 1.0 / float(arr.size), dtype=np.float32)
    return (exps / denom).astype(np.float32)


def load_onnx_session_safe(onnx_path: Path) -> Any | None:
    """Load an ONNX Runtime InferenceSession, returning None on any error."""
    path = Path(onnx_path)
    if not HAS_ONNXRUNTIME or ort is None:
        LOGGER.warning("onnxruntime is not available; cannot load %s", path)
        return None

    if not path.exists() or not path.is_file():
        LOGGER.warning("ONNX model file not found: %s", path)
        return None

    try:
        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        return ort.InferenceSession(str(path), providers=providers)
    except Exception as exc:
        LOGGER.warning("Failed to load ONNX session from %s: %s", path, exc)
        return None


def preprocess_imagenet_nchw(
    image_bgr: np.ndarray,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Convert BGR uint8 image to ImageNet-normalized float32 NCHW tensor."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    target_h, target_w = int(size[0]), int(size[1])
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def preprocess_unit_nchw(
    image_bgr: np.ndarray,
    size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Convert BGR uint8 image to [0.0, 1.0] float32 NCHW tensor for PatchCore."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    target_h, target_w = int(size[0]), int(size[1])
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    unit = resized.astype(np.float32) / 255.0
    chw = np.transpose(unit, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def _infer_session_hw(session: Any, default_size: tuple[int, int]) -> tuple[int, int]:
    try:
        shape = session.get_inputs()[0].shape
        if (
            isinstance(shape, (list, tuple))
            and len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            return int(shape[2]), int(shape[3])
    except Exception:
        pass
    return default_size


class OnnxClassifierSession:
    """ONNX Runtime image classifier using ImageNet-normalized NCHW inputs."""

    def __init__(
        self,
        onnx_path: Path,
        class_names: list[str],
        input_size: tuple[int, int] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.class_names = list(class_names)
        if not self.class_names:
            raise ValueError("class_names must not be empty")

        self.session = load_onnx_session_safe(self.onnx_path)
        if self.session is None:
            raise RuntimeError(f"Could not load ONNX classifier session: {self.onnx_path}")

        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size or _infer_session_hw(self.session, (224, 224))

    def predict(self, image_bgr: np.ndarray) -> tuple[str, float]:
        tensor = preprocess_imagenet_nchw(image_bgr, size=self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        probs = _softmax(np.asarray(outputs[0], dtype=np.float32))
        idx = int(np.argmax(probs))
        idx = int(np.clip(idx, 0, len(self.class_names) - 1))
        return self.class_names[idx], float(probs[idx])


class OnnxProtoClassifier:
    """Pure-NumPy Prototypical Network classifier backed by an ONNX embedding backbone."""

    def __init__(
        self,
        onnx_path: Path,
        support_root: Path,
        class_order: list[str] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.support_root = Path(support_root)
        self.class_order = [name.strip().lower() for name in (class_order or []) if name.strip()]

        self.session = load_onnx_session_safe(self.onnx_path)
        if self.session is None:
            raise RuntimeError(f"Could not load ONNX ProtoNet session: {self.onnx_path}")

        self.input_name = self.session.get_inputs()[0].name
        self.input_size = _infer_session_hw(self.session, (224, 224))
        self.class_names: list[str] = []
        self.prototypes: np.ndarray | None = None
        self._support_signature: tuple[int, int] = (0, 0)
        self._lock = threading.RLock()
        self.reload_support()

    def _embed(self, image_bgr: np.ndarray) -> np.ndarray:
        tensor = preprocess_imagenet_nchw(image_bgr, size=self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

    def _compute_support_signature(self) -> tuple[int, int]:
        if not self.support_root.exists():
            return (0, 0)

        files = [
            p
            for p in self.support_root.rglob("*")
            if p.is_file() and p.suffix.lower() in _VALID_IMAGE_SUFFIXES
        ]
        if not files:
            return (0, 0)

        latest_mtime_ns = max(int(p.stat().st_mtime_ns) for p in files)
        return (len(files), latest_mtime_ns)

    def reload_support(self) -> dict[str, int]:
        with self._lock:
            self._support_signature = self._compute_support_signature()
            if not self.support_root.exists():
                LOGGER.warning("Support root not found for ONNX proto classifier: %s", self.support_root)
                self.class_names = []
                self.prototypes = None
                return {}

            class_dirs: list[Path] = []
            used_names: set[str] = set()

            for class_name in self.class_order:
                candidate = self.support_root / class_name
                if candidate.is_dir():
                    class_dirs.append(candidate)
                    used_names.add(candidate.name)

            for class_dir in sorted(self.support_root.iterdir()):
                if not class_dir.is_dir() or class_dir.name in used_names:
                    continue
                class_dirs.append(class_dir)

            class_names: list[str] = []
            prototypes: list[np.ndarray] = []
            counts: dict[str, int] = {}

            for class_dir in class_dirs:
                image_paths = [
                    p
                    for p in sorted(class_dir.iterdir())
                    if p.is_file() and p.suffix.lower() in _VALID_IMAGE_SUFFIXES
                ]
                if not image_paths:
                    continue

                embeddings: list[np.ndarray] = []
                for image_path in image_paths:
                    try:
                        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                        if image_bgr is None:
                            continue
                        embeddings.append(self._embed(image_bgr))
                    except Exception as exc:  # pragma: no cover
                        LOGGER.debug("Could not embed support image %s: %s", image_path, exc)

                if not embeddings:
                    continue

                class_names.append(class_dir.name)
                prototypes.append(np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32))
                counts[class_dir.name] = len(embeddings)

            if not prototypes:
                self.class_names = []
                self.prototypes = None
                LOGGER.warning("No valid ONNX support prototypes built from %s", self.support_root)
                return {}

            self.class_names = class_names
            self.prototypes = np.stack(prototypes, axis=0).astype(np.float32)
            LOGGER.info(
                "Loaded ONNX proto support with %d classes from %s",
                len(self.class_names),
                self.support_root,
            )
            return counts

    def reload_support_if_needed(self) -> None:
        with self._lock:
            signature = self._compute_support_signature()
            if signature != self._support_signature:
                self.reload_support()

    def predict_topk(self, image_bgr: np.ndarray, k: int = 2) -> list[tuple[str, float]]:
        with self._lock:
            self.reload_support_if_needed()
            if self.prototypes is None or not self.class_names:
                return []

            query = self._embed(image_bgr)
            distances = np.linalg.norm(self.prototypes - query[None, :], axis=1)
            probs = _softmax(-distances)
            limit = min(max(1, int(k)), len(self.class_names))
            order = np.argsort(-probs)[:limit]
            return [(self.class_names[int(idx)], float(probs[int(idx)])) for idx in order]

    def predict(self, image_bgr: np.ndarray) -> tuple[str, float] | None:
        topk = self.predict_topk(image_bgr, k=1)
        return topk[0] if topk else None


class OnnxPatchcoreSession:
    """ONNX Runtime PatchCore anomaly detector using [0.0, 1.0] NCHW inputs."""

    def __init__(
        self,
        onnx_path: Path,
        input_size: tuple[int, int] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.session = load_onnx_session_safe(self.onnx_path)
        if self.session is None:
            raise RuntimeError(f"Could not load ONNX PatchCore session: {self.onnx_path}")

        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size or _infer_session_hw(self.session, (256, 256))
        try:
            self.output_names = [out.name for out in self.session.get_outputs()]
        except Exception:
            self.output_names = []

    def predict(self, image_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        tensor = preprocess_unit_nchw(image_bgr, size=self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})

        named_outputs = {
            name.lower(): np.asarray(val)
            for name, val in zip(self.output_names, outputs)
        }

        score_arr = named_outputs.get("pred_score")
        if score_arr is None:
            score_arr = named_outputs.get("anomaly_score")

        map_arr = named_outputs.get("anomaly_map")

        if score_arr is None or map_arr is None:
            for raw in outputs:
                arr = np.asarray(raw)
                if score_arr is None and arr.size == 1 and np.issubdtype(arr.dtype, np.floating):
                    score_arr = arr
                elif (
                    map_arr is None
                    and arr.ndim >= 2
                    and arr.shape[-1] > 4
                    and arr.shape[-2] > 4
                    and np.issubdtype(arr.dtype, np.floating)
                ):
                    map_arr = arr

        target_h, target_w = image_bgr.shape[:2]
        if map_arr is not None:
            anomaly_map = np.squeeze(map_arr).astype(np.float32)
            if anomaly_map.ndim != 2:
                anomaly_map = np.zeros((target_h, target_w), dtype=np.float32)
            elif anomaly_map.shape != (target_h, target_w):
                anomaly_map = cv2.resize(
                    anomaly_map,
                    (target_w, target_h),
                    interpolation=cv2.INTER_LINEAR,
                )
            raw_max = float(np.max(anomaly_map))
            anomaly_map = normalize_map(anomaly_map)
        else:
            raw_max = 0.0
            anomaly_map = np.zeros((target_h, target_w), dtype=np.float32)

        if score_arr is not None and score_arr.size > 0:
            anomaly_score = float(np.clip(float(score_arr.reshape(-1)[0]), 0.0, 1.0))
        else:
            anomaly_score = float(np.clip(raw_max, 0.0, 1.0))

        return anomaly_score, anomaly_map
