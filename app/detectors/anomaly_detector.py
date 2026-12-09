"""Base protocol for anomaly detection strategies."""

from typing import Protocol
import numpy as np


class IAnomalyDetector(Protocol):
    """Base protocol for anomaly detection strategies (PatchCore, WinCLIP, etc.)."""

    def detect_anomaly(
        self,
        image_bgr: np.ndarray,
        fabric_type: str,
        support_images: list[np.ndarray] | None = None,
        k_shot: int | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Detect anomalies in fabric image.

        Returns
        -------
        anomaly_score:
            Scalar anomaly score in [0, 1].
        anomaly_map:
            2D anomaly heatmap matching input dimensions.
        heatmap:
            3-channel BGR heatmap for visualization.
        """
        ...
