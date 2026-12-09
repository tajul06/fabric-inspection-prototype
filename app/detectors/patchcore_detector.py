"""PatchCore-based anomaly detector extracted from :class:`MLModelManager`.

Verbatim extraction of:
- ``detect_anomaly`` (lines 1035-1048): fabric-based PatchCore detection
- ``detect_pattern_anomaly`` (lines 1005-1023): pattern-routed PatchCore detection
- ``_fallback_anomaly_map`` (lines 1050-1060): heuristic fallback when model unavailable
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.utils import normalize_map, build_heatmap

LOGGER = logging.getLogger(__name__)


def _canonical_fabric_label(raw_label: str) -> str:
    """Mirror of ``app.ml_models._canonical_fabric_label``."""
    normalized = str(raw_label).strip().lower()
    if normalized in {"knit", "knitted", "knitten"}:
        return "knitted"
    if normalized in {"woven", "weave"}:
        return "woven"
    return normalized


def _fabric_to_subset_name(fabric_type: str) -> str:
    """Mirror of ``app.ml_models._fabric_to_subset_name``."""
    normalized = str(fabric_type).strip().lower()
    if normalized in {"knit", "knitted", "knitten"}:
        return "knitten"
    if normalized in {"woven", "weave"}:
        return "woven"
    return normalized


def _canonical_pattern_label(pattern_type: str) -> str:
    """Mirror of ``app.ml_models._canonical_pattern_label``."""
    normalized = str(pattern_type).strip().lower()
    if normalized in {"plain", "solid"}:
        return "plain"
    if normalized in {"stripe", "striped", "stripes"}:
        return "stripe"
    if normalized in {"floral", "flower", "flowers"}:
        return "floral"
    return normalized


class PatchcoreDetector:
    """PatchCore-based anomaly detector for fabric inspection.

    Implements two detection modes:
    1. Fabric-based: Uses fabric type to route to PatchCore model
    2. Pattern-based: Uses fabric+pattern to route to specialized model, falls back to fabric-based

    Parameters
    ----------
    fabric_type:
        The fabric type this detector handles (e.g., "knitted", "woven").
    patchcore_model:
        The PatchCore inferencer for this fabric type (from anomalib).
    pattern_anomaly_models:
        Dict mapping pattern keys (e.g., "knitten_plain") to PatchCore inferencers.
    """

    def __init__(
        self,
        fabric_type: str,
        patchcore_model: Any | None = None,
        pattern_anomaly_models: dict[str, Any] | None = None,
    ) -> None:
        self.fabric_type = _canonical_fabric_label(fabric_type)
        self.patchcore_model = patchcore_model
        self.pattern_anomaly_models = pattern_anomaly_models or {}

    @classmethod
    def from_manager(cls, manager: Any, fabric_type: str) -> "PatchcoreDetector":
        """Build a detector that reuses an existing ``MLModelManager``'s models.

        The manager's PatchCore models and pattern anomaly models are shared
        (not copied) so results are guaranteed identical to the manager's own
        detection methods.

        Parameters
        ----------
        manager:
            The MLModelManager instance to extract from.
        fabric_type:
            The fabric type this detector will handle.
        """
        normalized_fabric = _canonical_fabric_label(fabric_type)

        patchcore_models = getattr(manager, "patchcore_models", {})
        pattern_anomaly_models = getattr(manager, "pattern_anomaly_models", {})

        return cls(
            fabric_type=normalized_fabric,
            patchcore_model=patchcore_models.get(normalized_fabric),
            pattern_anomaly_models=pattern_anomaly_models,
        )

    def _build_pattern_key(self, fabric_type: str, pattern_type: str) -> str:
        """Build pattern routing key (verbatim from MLModelManager line 1000-1003)."""
        subset_fabric = _fabric_to_subset_name(fabric_type)
        normalized_pattern = _canonical_pattern_label(pattern_type)
        return f"{subset_fabric}_{normalized_pattern}"

    def detect_anomaly(
        self, image_bgr: np.ndarray, fabric_type: str
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Detect anomalies using fabric-based PatchCore model.

        Verbatim behaviour of ``MLModelManager.detect_anomaly`` (lines 1035-1048):
        attempt PatchCore inference, fall back to heuristic if unavailable or failed.

        Parameters
        ----------
        image_bgr:
            Input image in BGR format (OpenCV convention).
        fabric_type:
            The fabric type for routing (should match self.fabric_type).

        Returns
        -------
        anomaly_score:
            Scalar anomaly score in [0, 1].
        anomaly_map:
            2D anomaly heatmap matching input image dimensions.
        heatmap:
            3-channel BGR heatmap for visualization.
        """
        inferencer = self.patchcore_model
        if inferencer is not None:
            try:
                score, anomaly_map = inferencer.predict(image_bgr)
                heatmap = build_heatmap(anomaly_map)
                return score, anomaly_map, heatmap
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("PatchCore inference failed, using fallback: %s", exc)

        fallback_map = self._fallback_anomaly_map(image_bgr)
        score = float(np.quantile(fallback_map, 0.99))
        heatmap = build_heatmap(fallback_map)
        return score, fallback_map, heatmap

    def detect_pattern_anomaly(
        self,
        image_bgr: np.ndarray,
        fabric_type: str,
        pattern_type: str,
    ) -> tuple[float, np.ndarray, np.ndarray, str]:
        """Detect anomalies using pattern-routed PatchCore model.

        Verbatim behaviour of ``MLModelManager.detect_pattern_anomaly`` (lines 1005-1023):
        attempt pattern-specific model, fall back to fabric-based detection if unavailable.

        Parameters
        ----------
        image_bgr:
            Input image in BGR format.
        fabric_type:
            The fabric type for routing.
        pattern_type:
            The pattern type for routing.

        Returns
        -------
        anomaly_score:
            Scalar anomaly score in [0, 1].
        anomaly_map:
            2D anomaly heatmap.
        heatmap:
            3-channel BGR heatmap.
        route_key:
            String describing which detection path was taken (for debugging).
        """
        pattern_key = self._build_pattern_key(fabric_type, pattern_type)
        inferencer = self.pattern_anomaly_models.get(pattern_key)

        if inferencer is not None:
            try:
                score, anomaly_map = inferencer.predict(image_bgr)
                heatmap = build_heatmap(anomaly_map)
                return score, anomaly_map, heatmap, pattern_key
            except Exception as exc:  # pragma: no cover
                LOGGER.warning(
                    "Pattern-routed PatchCore inference failed for %s: %s",
                    pattern_key,
                    exc,
                )

        fallback_score, fallback_map, fallback_heatmap = self.detect_anomaly(
            image_bgr, fabric_type
        )
        return fallback_score, fallback_map, fallback_heatmap, f"{pattern_key}:fallback"

    def _fallback_anomaly_map(self, image_bgr: np.ndarray) -> np.ndarray:
        """Generate heuristic anomaly map when PatchCore unavailable.

        Verbatim extraction of ``MLModelManager._fallback_anomaly_map`` (lines 1050-1060).
        Combines high-frequency content (Gaussian blur difference) with gradient magnitude.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (0, 0), 2.5)
        high_freq = cv2.absdiff(gray, blur)

        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(sobel_x, sobel_y)

        combined = 0.65 * high_freq + 0.35 * gradient
        return normalize_map(combined)
