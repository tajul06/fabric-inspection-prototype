from typing import Protocol, Any
import numpy as np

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
    ) -> dict[str, Any]:
        """Returns full inspection result dictionary."""
        ...
