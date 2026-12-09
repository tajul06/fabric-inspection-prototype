"""Standalone fabric (woven/knitted) classifier extracted from :class:`MLModelManager`.

The logic here is a verbatim extraction of ``MLModelManager.classify_fabric``
(``app/ml_models.py`` lines 955-967) and its ``_heuristic_fabric_guess``
fallback (lines 1025-1033). Behaviour must remain bit-for-bit identical to the
manager implementation so the ``USE_NEW_FABRIC_CLASSIFIER`` feature flag can be
flipped without changing inference results.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50

from app.onnx_runner import OnnxClassifierSession

LOGGER = logging.getLogger(__name__)

DEFAULT_FABRIC_LABELS: list[str] = ["woven", "knitted"]
DEFAULT_CONFIDENCE_THRESHOLD = 0.51
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _canonical_fabric_label(raw_label: str) -> str:
    """Mirror of ``app.ml_models._canonical_fabric_label`` for standalone use."""
    normalized = str(raw_label).strip().lower()
    if normalized in {"knit", "knitted", "knitten"}:
        return "knitted"
    if normalized in {"woven", "weave"}:
        return "woven"
    return normalized


def _build_default_transform() -> Any:
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


class FabricClassifier:
    """ResNet50-backed woven/knitted fabric classifier.

    Parameters
    ----------
    model:
        A ResNet50 whose final ``fc`` layer emits ``len(fabric_labels)`` logits.
    fabric_labels:
        Class labels indexed by the model's output index.
    transform:
        Preprocessing transform applied to the RGB image.
    device:
        Torch device used for inference.
    confidence_threshold:
        Below this maximum softmax probability the Sobel-based heuristic
        fallback is used, matching ``MLModelManager.classify_fabric``.
    """

    def __init__(
        self,
        model: nn.Module | OnnxClassifierSession,
        fabric_labels: list[str] | None = None,
        transform: Any | None = None,
        device: str | torch.device = "cpu",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        model_path: str | Path | None = None,
    ) -> None:
        self.device = torch.device(device) if isinstance(device, str) else device
        self.fabric_labels = list(fabric_labels) if fabric_labels else list(DEFAULT_FABRIC_LABELS)
        self.transform = transform if transform is not None else _build_default_transform()
        self.confidence_threshold = float(confidence_threshold)
        self.model_path = Path(model_path) if model_path is not None else None
        self.model = self._prepare_model(model)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _prepare_model(
        self, model: nn.Module | OnnxClassifierSession
    ) -> nn.Module | OnnxClassifierSession:
        if isinstance(model, OnnxClassifierSession):
            return model
        try:
            model.to(self.device)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning("FabricClassifier could not move model to %s: %s", self.device, exc)
        model.eval()
        return model

    @property
    def fabric_classifier(self) -> nn.Module:
        """Backwards-compatible alias matching MLModelManager attribute names."""
        return self.model

    @classmethod
    def from_manager(cls, manager: Any) -> "FabricClassifier":
        """Build a classifier that reuses an existing ``MLModelManager``'s model.

        The manager's model, labels, transform and device are shared (not
        copied) so results are guaranteed identical to the manager's own
        ``classify_fabric`` for the lifetime of both objects.
        """
        return cls(
            model=manager.fabric_classifier,
            fabric_labels=getattr(manager, "fabric_labels", DEFAULT_FABRIC_LABELS),
            transform=getattr(manager, "transform", None),
            device=getattr(manager, "device", "cpu"),
        )

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str | Path,
        device: str | torch.device = "cpu",
        fabric_labels: list[str] | None = None,
    ) -> "FabricClassifier":
        """Load a ResNet50 fabric checkpoint from disk for standalone use."""
        path = Path(model_path)
        labels = list(fabric_labels) if fabric_labels else list(DEFAULT_FABRIC_LABELS)

        loaded = torch.load(path, map_location="cpu", weights_only=False)
        class_to_idx: dict[str, int] = {}
        state_dict: dict[str, Any] = {}

        if isinstance(loaded, dict):
            raw_mapping = loaded.get("class_to_idx") or loaded.get("classes")
            if isinstance(raw_mapping, dict):
                class_to_idx = {str(name): int(index) for name, index in raw_mapping.items()}
            elif isinstance(raw_mapping, list):
                class_to_idx = {str(name): index for index, name in enumerate(raw_mapping)}

            nested = loaded.get("model_state_dict") or loaded.get("state_dict")
            state_dict = nested if isinstance(nested, dict) else loaded
        else:  # pragma: no cover - unexpected format
            state_dict = {}

        if class_to_idx:
            idx_to_class = {int(index): _canonical_fabric_label(name) for name, index in class_to_idx.items()}
            labels = [idx_to_class[index] for index in sorted(idx_to_class)]

        model = resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(labels))
        if state_dict:
            cleaned = {key.replace("module.", ""): value for key, value in state_dict.items()}
            model.load_state_dict(cleaned, strict=False)

        return cls(
            model=model,
            fabric_labels=labels,
            transform=_build_default_transform(),
            device=device,
            model_path=path,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def classify_fabric(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Classify a BGR image as ``woven``/``knitted`` with a confidence score.

        Verbatim behaviour of ``MLModelManager.classify_fabric``: run the
        ResNet50, and if the top softmax probability is below the threshold use
        the orientation-ratio heuristic instead.
        """
        if isinstance(self.model, OnnxClassifierSession):
            label, conf = self.model.predict(image_bgr)
            if float(conf) < self.confidence_threshold:
                return self._heuristic_fabric_guess(image_bgr)
            return label, float(conf)

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        with torch.inference_mode():
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        if float(np.max(probs)) < self.confidence_threshold:
            return self._heuristic_fabric_guess(image_bgr)

        idx = int(np.argmax(probs))
        return self.fabric_labels[idx], float(probs[idx])

    def _heuristic_fabric_guess(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Mirror of ``MLModelManager._heuristic_fabric_guess`` (lines 1025-1033)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        orientation_ratio = float(np.mean(np.abs(grad_x)) / (np.mean(np.abs(grad_y)) + 1e-6))

        if orientation_ratio > 1.1:
            return "woven", 0.58
        return "knitted", 0.58
