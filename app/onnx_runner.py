"""Server-side ONNX Runtime inference runners and pure-NumPy ProtoNet classifier."""

from __future__ import annotations

import json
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


def _l2_normalize(arr: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array along the given axis."""
    vec = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(vec, axis=axis, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(eps))
    return (vec / safe_norms).astype(np.float32)


class OnnxProtoClassifier:
    """Pure-NumPy Prototypical Network classifier backed by an ONNX embedding backbone."""

    def __init__(
        self,
        onnx_path: Path,
        support_root: Path | None = None,
        class_order: list[str] | None = None,
        prototypes_path: Path | None = None,
        classes_config_path: Path | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.support_root = Path(support_root) if support_root is not None else None
        self.prototypes_path = Path(prototypes_path) if prototypes_path is not None else None
        self.classes_config_path = Path(classes_config_path) if classes_config_path is not None else None
        self.class_order = [name.strip().lower() for name in (class_order or []) if name.strip()]

        self.session = load_onnx_session_safe(self.onnx_path)
        if self.session is None:
            raise RuntimeError(f"Could not load ONNX ProtoNet session: {self.onnx_path}")

        self.input_name = self.session.get_inputs()[0].name
        self.input_size = _infer_session_hw(self.session, (224, 224))
        self.unknown_similarity_threshold: float = 0.45
        self.logit_scale: float = 16.0
        self.config_class_names: list[str] = []
        self.class_names: list[str] = []
        self.prototypes: np.ndarray | None = None
        self._using_precomputed_bank: bool = False
        self._support_signature: tuple[int, int] = (0, 0)
        self._lock = threading.RLock()
        self.last_prediction_meta: dict[str, Any] = {}

        self._load_classes_config()
        if not self._load_precomputed_prototypes():
            self.reload_support()

    def _load_classes_config(self) -> None:
        if self.classes_config_path is None or not self.classes_config_path.is_file():
            return
        try:
            cfg = json.loads(self.classes_config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            LOGGER.warning("Failed to read proto classes config %s: %s", self.classes_config_path, exc)
            return

        if not isinstance(cfg, dict):
            return

        raw_names = cfg.get("class_names")
        if isinstance(raw_names, list):
            self.config_class_names = [str(name) for name in raw_names if str(name).strip()]

        raw_size = cfg.get("image_size")
        if isinstance(raw_size, int) and raw_size > 0:
            self.input_size = (int(raw_size), int(raw_size))
        elif (
            isinstance(raw_size, (list, tuple))
            and len(raw_size) == 2
            and all(isinstance(v, int) and v > 0 for v in raw_size)
        ):
            self.input_size = (int(raw_size[0]), int(raw_size[1]))

        raw_thresh = cfg.get("unknown_similarity_threshold")
        if isinstance(raw_thresh, (int, float)):
            self.unknown_similarity_threshold = float(raw_thresh)

        raw_scale = cfg.get("scale")
        if isinstance(raw_scale, (int, float)) and float(raw_scale) > 0:
            self.logit_scale = float(raw_scale)

    def _load_precomputed_prototypes(self) -> bool:
        if self.prototypes_path is None or not self.prototypes_path.is_file():
            return False
        try:
            with np.load(self.prototypes_path, allow_pickle=False) as data:
                available_keys = list(data.files)
                if not available_keys:
                    return False

                ordered_keys: list[str] = []
                seen: set[str] = set()
                for name in self.config_class_names:
                    if name in available_keys and name not in seen:
                        ordered_keys.append(name)
                        seen.add(name)
                for key in available_keys:
                    if key not in seen:
                        ordered_keys.append(key)
                        seen.add(key)

                vectors = [np.asarray(data[key], dtype=np.float32).reshape(-1) for key in ordered_keys]
        except Exception as exc:
            LOGGER.warning("Failed to load precomputed prototypes from %s: %s", self.prototypes_path, exc)
            return False

        self.class_names = ordered_keys
        self.prototypes = _l2_normalize(np.stack(vectors, axis=0), axis=1)
        self._using_precomputed_bank = True
        LOGGER.info(
            "Loaded precomputed ONNX prototypes with %d classes from %s",
            len(self.class_names),
            self.prototypes_path,
        )
        return True

    def _embed(self, image_bgr: np.ndarray) -> np.ndarray:
        tensor = preprocess_imagenet_nchw(image_bgr, size=self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

    def _compute_support_signature(self) -> tuple[int, int]:
        if self.support_root is None or not self.support_root.exists():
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
            if self.support_root is None or not self.support_root.exists():
                if self._using_precomputed_bank and self.prototypes is not None:
                    return {}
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
                if self._using_precomputed_bank and self.prototypes is not None:
                    return {}
                self.class_names = []
                self.prototypes = None
                LOGGER.warning("No valid ONNX support prototypes built from %s", self.support_root)
                return {}

            self.class_names = class_names
            self.prototypes = _l2_normalize(np.stack(prototypes, axis=0), axis=1)
            self._using_precomputed_bank = False
            LOGGER.info(
                "Loaded ONNX proto support with %d classes from %s",
                len(self.class_names),
                self.support_root,
            )
            return counts

    def reload_support_if_needed(self) -> None:
        with self._lock:
            if self._using_precomputed_bank and (self.support_root is None or not self.support_root.exists()):
                return
            signature = self._compute_support_signature()
            if signature != self._support_signature:
                self.reload_support()

    def predict_topk(self, image_bgr: np.ndarray, k: int = 2) -> list[tuple[str, float]]:
        with self._lock:
            self.reload_support_if_needed()
            if self.prototypes is None or not self.class_names:
                return []

            query_norm = _l2_normalize(self._embed(image_bgr), axis=0)
            proto_norm = _l2_normalize(self.prototypes, axis=1)
            similarities = (proto_norm @ query_norm).astype(np.float32)

            best_idx = int(np.argmax(similarities))
            top_similarity = float(similarities[best_idx])
            is_unknown = bool(top_similarity < self.unknown_similarity_threshold)
            self.last_prediction_meta = {
                "is_unknown": is_unknown,
                "top_similarity": top_similarity,
                "top_class": self.class_names[best_idx],
            }

            if is_unknown:
                return [("unknown", top_similarity)]

            probs = _softmax(similarities * np.float32(self.logit_scale))
            limit = min(max(1, int(k)), len(self.class_names))
            order = np.argsort(-similarities)[:limit]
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


def _euclidean_distances(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distances using BLAS matrix multiplication."""
    q_sq = np.sum(query * query, axis=1, keepdims=True)
    b_sq = np.sum(bank * bank, axis=1, keepdims=True).T
    dist_sq = np.maximum(0.0, q_sq + b_sq - 2.0 * (query @ bank.T))
    return np.sqrt(dist_sq, dtype=np.float32)


def _calibrate_value(
    value: np.ndarray | float,
    min_val: float | None,
    max_val: float | None,
    threshold: float | None,
) -> np.ndarray | float:
    """Apply Anomalib min/max/threshold normalization when finite stats are available."""
    if min_val is None or max_val is None or max_val <= min_val:
        return value
    span = float(max_val - min_val)
    if threshold is not None and np.isfinite(threshold):
        normed = ((value - float(threshold)) / span) + 0.5
    else:
        normed = (value - float(min_val)) / span
    return np.clip(normed, 0.0, 1.0)


class SharedPatchCoreRunner:
    """Shared wide_resnet50_2 ONNX backbone + cached float16 .npz memory bank runner."""

    def __init__(
        self,
        backbone_onnx: Path | str,
        banks_dir: Path | str = "models/banks",
        num_neighbors: int = 9,
    ) -> None:
        self.backbone_onnx = Path(backbone_onnx)
        self.banks_dir = Path(banks_dir)
        self.num_neighbors = max(1, int(num_neighbors))

        self.session = load_onnx_session_safe(self.backbone_onnx)
        if self.session is None:
            raise RuntimeError(f"Could not load shared PatchCore backbone ONNX: {self.backbone_onnx}")

        self.input_name = self.session.get_inputs()[0].name
        self.input_size = _infer_session_hw(self.session, (256, 256))
        self._bank_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def has_bank(self, pattern_id: str) -> bool:
        key = pattern_id.strip().lower()
        with self._lock:
            if key in self._bank_cache:
                return True
        return (self.banks_dir / f"{key}.npz").is_file()

    def load_bank(self, pattern_id: str) -> dict[str, Any]:
        key = pattern_id.strip().lower()
        with self._lock:
            cached = self._bank_cache.get(key)
            if cached is not None:
                return cached

            bank_path = self.banks_dir / f"{key}.npz"
            if not bank_path.is_file():
                raise FileNotFoundError(f"Memory bank not found: {bank_path}")

            with np.load(bank_path) as data:
                if "memory_bank" not in data:
                    raise KeyError(f"'memory_bank' missing from {bank_path}")
                memory_bank = np.ascontiguousarray(data["memory_bank"].astype(np.float32))
                stats: dict[str, float] = {}
                for stat_key in (
                    "image_threshold",
                    "pixel_threshold",
                    "image_min",
                    "image_max",
                    "pixel_min",
                    "pixel_max",
                    "min",
                    "max",
                ):
                    if stat_key in data:
                        val = float(np.asarray(data[stat_key]).reshape(-1)[0])
                        if np.isfinite(val):
                            stats[stat_key] = val

            entry = {"memory_bank": memory_bank, "stats": stats}
            self._bank_cache[key] = entry
            return entry

    def extract_patches(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run shared ONNX backbone on a BGR image and return (1024, 1536) float32 patches."""
        tensor = preprocess_imagenet_nchw(image_bgr, size=self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        patches = np.asarray(outputs[0], dtype=np.float32)
        if patches.ndim == 3:
            patches = patches[0]
        return np.ascontiguousarray(patches, dtype=np.float32)

    def build_ephemeral_bank(self, support_images_bgr: list[np.ndarray]) -> np.ndarray:
        """Extract and concatenate patch embeddings from normal support images."""
        if not support_images_bgr:
            raise ValueError("support_images_bgr must not be empty")
        all_patches = [self.extract_patches(img) for img in support_images_bgr]
        return np.ascontiguousarray(np.concatenate(all_patches, axis=0), dtype=np.float32)

    def _compute_image_score(
        self,
        query: np.ndarray,
        bank: np.ndarray,
        patch_scores: np.ndarray,
        locations: np.ndarray,
    ) -> float:
        max_patch = int(np.argmax(patch_scores))
        s_star = float(patch_scores[max_patch])
        if self.num_neighbors <= 1 or bank.shape[0] <= 1:
            return s_star

        m_test_star = query[max_patch : max_patch + 1]
        m_star = bank[int(locations[max_patch]) : int(locations[max_patch]) + 1]
        d_m_star = _euclidean_distances(m_star, bank).reshape(-1)
        k = min(self.num_neighbors, bank.shape[0])
        support_idx = np.argpartition(d_m_star, k - 1)[:k]
        support_idx = support_idx[np.argsort(d_m_star[support_idx])]

        d_support = _euclidean_distances(m_test_star, bank[support_idx]).reshape(-1)
        weight = float(1.0 - _softmax(d_support)[0])
        return weight * s_star

    def predict(
        self,
        image_bgr: np.ndarray,
        pattern_id: str | None = None,
        bank_override: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute anomaly score and (256, 256) float32 anomaly map."""
        if bank_override is not None:
            bank = np.ascontiguousarray(np.asarray(bank_override, dtype=np.float32))
            stats: dict[str, float] = {}
        elif pattern_id is not None:
            entry = self.load_bank(pattern_id)
            bank = entry["memory_bank"]
            stats = entry["stats"]
        else:
            raise ValueError("Either pattern_id or bank_override must be provided")

        query = self.extract_patches(image_bgr)
        dists = _euclidean_distances(query, bank)
        locations = np.argmin(dists, axis=1)
        patch_scores = dists[np.arange(query.shape[0]), locations]

        raw_score = self._compute_image_score(query, bank, patch_scores, locations)
        img_min = stats.get("image_min", stats.get("min"))
        img_max = stats.get("image_max", stats.get("max"))
        img_thr = stats.get("image_threshold")
        cal_score = _calibrate_value(raw_score, img_min, img_max, img_thr)
        anomaly_score = float(cal_score)

        side = int(round(np.sqrt(patch_scores.shape[0])))
        grid = patch_scores.reshape(side, side).astype(np.float32)
        upsampled = cv2.resize(grid, (256, 256), interpolation=cv2.INTER_LINEAR)
        sigma = 4.0
        ksize = 2 * int(4.0 * sigma + 0.5) + 1
        blurred = cv2.GaussianBlur(upsampled, (ksize, ksize), sigmaX=sigma, sigmaY=sigma).astype(np.float32)

        px_min = stats.get("pixel_min", stats.get("min"))
        px_max = stats.get("pixel_max", stats.get("max"))
        px_thr = stats.get("pixel_threshold", stats.get("image_threshold"))
        if px_min is not None and px_max is not None and px_max > px_min:
            anomaly_map = np.asarray(_calibrate_value(blurred, px_min, px_max, px_thr), dtype=np.float32)
        else:
            anomaly_map = normalize_map(blurred)

        return anomaly_score, anomaly_map

