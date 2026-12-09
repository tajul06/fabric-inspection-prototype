"""Standalone pattern classifier extracted from :class:`MLModelManager`.

The logic here is a verbatim extraction of ``MLModelManager.classify_pattern``
(``app/ml_models.py`` lines 969-998). Behaviour must remain bit-for-bit identical
to the manager implementation so the ``USE_NEW_PATTERN_CLASSIFIER`` feature flag
can be flipped without changing inference results.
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

from app.onnx_runner import OnnxClassifierSession

LOGGER = logging.getLogger(__name__)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 224


def _canonical_fabric_label(raw_label: str) -> str:
    """Mirror of ``app.ml_models._canonical_fabric_label`` for standalone use."""
    normalized = str(raw_label).strip().lower()
    if normalized in {"knit", "knitted", "knitten"}:
        return "knitted"
    if normalized in {"woven", "weave"}:
        return "woven"
    return normalized


class PatternClassifier:
    """EfficientNet-backed pattern classifier for a specific fabric type.

    Parameters
    ----------
    fabric_type:
        The fabric type this classifier is specialized for (e.g., "knitted", "woven").
    model:
        The pattern classification model for this fabric type.
    pattern_labels:
        Class labels indexed by the model's output index.
    image_size:
        Input image size the model expects (e.g., 224).
    device:
        Torch device used for inference.
    model_path:
        Optional path to the model checkpoint.
    """

    def __init__(
        self,
        fabric_type: str,
        model: nn.Module | OnnxClassifierSession | None = None,
        pattern_labels: list[str] | None = None,
        image_size: int = DEFAULT_IMAGE_SIZE,
        device: str | torch.device = "cpu",
        model_path: str | Path | None = None,
    ) -> None:
        self.fabric_type = _canonical_fabric_label(fabric_type)
        self.model = model
        self.pattern_labels = list(pattern_labels) if pattern_labels else ["plain"]
        self.image_size = int(image_size)
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model_path = Path(model_path) if model_path is not None else None

        if self.model is not None:
            self._prepare_model()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _prepare_model(self) -> None:
        """Move model to device and set to eval mode."""
        if isinstance(self.model, OnnxClassifierSession):
            return
        try:
            self.model.to(self.device)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning(
                "PatternClassifier could not move model to %s: %s", self.device, exc
            )
        self.model.eval()

    @classmethod
    def from_manager(cls, manager: Any, fabric_type: str) -> "PatternClassifier":
        """Build a classifier that reuses an existing ``MLModelManager``'s model.

        The manager's model, labels, image size and device are shared (not
        copied) so results are guaranteed identical to the manager's own
        ``classify_pattern`` for the lifetime of both objects.

        Parameters
        ----------
        manager:
            The MLModelManager instance to extract from.
        fabric_type:
            The fabric type this classifier will handle (e.g., "knitted", "woven").
        """
        normalized_fabric = _canonical_fabric_label(fabric_type)

        # Extract fabric-specific attributes from manager
        pattern_classifiers = getattr(manager, "pattern_classifiers", {})
        pattern_labels_map = getattr(manager, "pattern_labels", {})
        pattern_image_size_map = getattr(manager, "pattern_image_size", {})

        model = pattern_classifiers.get(normalized_fabric)
        labels = pattern_labels_map.get(normalized_fabric, ["plain"])
        image_size = int(pattern_image_size_map.get(normalized_fabric, DEFAULT_IMAGE_SIZE))

        return cls(
            fabric_type=normalized_fabric,
            model=model,
            pattern_labels=labels,
            image_size=image_size,
            device=getattr(manager, "device", "cpu"),
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def classify_pattern(
        self, image_bgr: np.ndarray, fabric_type: str
    ) -> tuple[str, float]:
        """Classify a BGR image's pattern type with a confidence score.

        Verbatim behaviour of ``MLModelManager.classify_pattern`` (lines 969-998):
        if no model exists for this fabric type, return the first label with 0.5
        confidence. Otherwise run the model and return the highest-scoring pattern.

        Parameters
        ----------
        image_bgr:
            Input image in BGR format (OpenCV convention).
        fabric_type:
            The fabric type for this classification (should match self.fabric_type).

        Returns
        -------
        pattern_type:
            The predicted pattern type (e.g., "plain", "stripe", "floral").
        confidence:
            Confidence score in [0, 1].
        """
        normalized_fabric = _canonical_fabric_label(fabric_type)

        # If model is None, return default
        if self.model is None:
            return (self.pattern_labels[0], 0.5)

        if isinstance(self.model, OnnxClassifierSession):
            return self.model.predict(image_bgr)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Build transform matching MLModelManager.classify_pattern
        transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )

        # Run inference
        with torch.inference_mode():
            tensor = transform(rgb).unsqueeze(0).to(self.device)
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        # Get top prediction with clipping (verbatim from lines 996-998)
        idx = int(np.argmax(probs))
        idx = int(np.clip(idx, 0, max(0, len(self.pattern_labels) - 1)))
        return self.pattern_labels[idx], float(probs[idx])
