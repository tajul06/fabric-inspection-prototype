from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class InspectionOutput:
    """Typed output contract returned by :class:`IInspectionPipeline.inspect`."""

    fabric_type: str
    fabric_confidence: float
    pattern_type: str
    pattern_confidence: float
    anomaly_route: str
    anomaly_score: float
    anomaly_map: np.ndarray
    heatmap: np.ndarray
    anomaly_class: str
    anomaly_confidence: float
    top_predictions: list[tuple[str, float]] = field(default_factory=list)
    proto_crop_bgr: np.ndarray | None = None

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if hasattr(self, key):
            setattr(self, key, value)
            return
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


class IFabricClassifier(Protocol):
    def classify_fabric(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Returns (fabric_type, confidence)."""
        ...


class IPatternClassifier(Protocol):
    def classify_pattern(self, image_bgr: np.ndarray, fabric_type: str) -> tuple[str, float]:
        """Returns (pattern_type, confidence)."""
        ...


class IAnomalyDetector(Protocol):
    def detect_anomaly(self, image_bgr: np.ndarray, fabric_type: str) -> tuple[float, np.ndarray, np.ndarray]:
        """Returns (score, anomaly_map, heatmap)."""
        ...


class IInspectionPipeline(Protocol):
    def inspect(
        self,
        original_bgr: np.ndarray,
        preprocessed_bgr: np.ndarray,
        normal_samples: list[np.ndarray] | None = None,
        pattern_mode: str = "auto",
        fabric_override: str | None = None,
        winclip_support: list[np.ndarray] | None = None,
        winclip_shots: int | None = None,
        roll_id: str | None = None,
    ) -> InspectionOutput:
        """Returns typed inspection result."""
        ...
