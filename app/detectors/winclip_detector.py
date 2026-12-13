"""WinCLIP-based few-shot anomaly detector extracted from :class:`MLModelManager`.

Verbatim extraction of ``detect_winclip`` (lines 838-861): few-shot anomaly detection
using support images and WinCLIP model.
"""

from __future__ import annotations

import logging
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


class WinClipDetector:
    """WinCLIP-based few-shot anomaly detector.

    Uses support images (normal samples) for few-shot anomaly detection.
    Suitable for unknown patterns where supervised models are unavailable.

    Parameters
    ----------
    fabric_type:
        The fabric type this detector handles (e.g., "knitted", "woven").
    winclip_model:
        The WinCLIP runner instance for this fabric type.
    """

    def __init__(
        self,
        fabric_type: str,
        winclip_model: Any | None = None,
        load_error: str | None = None,
    ) -> None:
        self.fabric_type = _canonical_fabric_label(fabric_type)
        self.winclip_model = winclip_model
        self.load_error = load_error

    @classmethod
    def from_manager(cls, manager: Any, fabric_type: str) -> "WinClipDetector":
        """Build a detector that reuses an existing ``MLModelManager``'s WinCLIP model.

        Parameters
        ----------
        manager:
            The MLModelManager instance to extract from.
        fabric_type:
            The fabric type this detector will handle.
        """
        normalized_fabric = _canonical_fabric_label(fabric_type)

        # Get WinCLIP model via manager's helper method
        winclip_model = None
        if hasattr(manager, "_get_winclip_model"):
            try:
                winclip_model = manager._get_winclip_model(normalized_fabric)
            except Exception as exc:
                LOGGER.warning(
                    "Could not extract WinCLIP model for %s: %s", normalized_fabric, exc
                )

        return cls(
            fabric_type=normalized_fabric,
            winclip_model=winclip_model,
            load_error=getattr(manager, "_winclip_load_error", None),
        )

    def detect_anomaly(
        self,
        image_bgr: np.ndarray,
        fabric_type: str,
        support_images: list[np.ndarray],
        k_shot: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Detect anomalies using WinCLIP few-shot learning.

        Verbatim behaviour of ``MLModelManager.detect_winclip`` (lines 838-861):
        use k support images to perform few-shot anomaly detection.

        Parameters
        ----------
        image_bgr:
            Input image in BGR format (OpenCV convention).
        fabric_type:
            The fabric type for class name selection.
        support_images:
            List of normal sample images (k_shot required).
        k_shot:
            Number of support images to use.

        Returns
        -------
        anomaly_score:
            Scalar anomaly score in [0, 1].
        anomaly_map:
            2D anomaly heatmap matching input image dimensions.
        heatmap:
            3-channel BGR heatmap for visualization.

        Raises
        ------
        ValueError:
            If WinCLIP model is unavailable for this fabric type.
        """
        runner = self.winclip_model
        if runner is None:
            raise ValueError(self.load_error or f"WinCLIP model not available for {fabric_type}.")
        if len(support_images) < k_shot:
            raise ValueError(f"WinCLIP requires {k_shot} support images.")

        class_name = "woven fabric" if fabric_type == "woven" else "knitted fabric"
        score, anomaly_map = runner.predict(
            image_bgr, support_images, k_shot, class_name=class_name
        )
        target_h, target_w = image_bgr.shape[:2]
        if anomaly_map.shape[:2] != (target_h, target_w):
            anomaly_map = cv2.resize(
                anomaly_map,
                (target_w, target_h),
                interpolation=cv2.INTER_LINEAR,
            )
            anomaly_map = normalize_map(anomaly_map)

        heatmap = build_heatmap(anomaly_map)
        return score, anomaly_map, heatmap
