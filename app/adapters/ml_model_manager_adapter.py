from typing import Any
import numpy as np
from app.ml_models import MLModelManager


class MLModelManagerAdapter:
    """Adapter wrapping MLModelManager, implements IInspectionPipeline with an orchestration skeleton."""

    def __init__(self, manager: MLModelManager) -> None:
        self._manager = manager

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
        """Orchestrate inspection pipeline using extracted classifiers and detectors."""
        normalized_mode = (pattern_mode or "auto").strip().lower()
        if normalized_mode not in {"auto", "unknown"}:
            normalized_mode = "auto"

        normalized_override = self._manager._normalize_fabric_override(fabric_override)
        if normalized_override:
            fabric_type = normalized_override
            fabric_conf = 1.0
        else:
            if not hasattr(self, "_fabric_classifier"):
                from app.classifiers.fabric_classifier import FabricClassifier

                self._fabric_classifier = FabricClassifier.from_manager(self._manager)
            fabric_type, fabric_conf = self._fabric_classifier.classify_fabric(preprocessed_bgr)

        support_images = winclip_support or normal_samples or []
        support_shots = self._manager._normalize_winclip_shots(winclip_shots)

        if normalized_mode == "unknown":
            if len(support_images) < support_shots:
                raise ValueError(f"WinCLIP requires {support_shots} support images.")
            pattern_type = "unknown"
            pattern_conf = 0.0

            if not hasattr(self, "_winclip_detectors"):
                self._winclip_detectors = {}
            if fabric_type not in self._winclip_detectors:
                from app.detectors.winclip_detector import WinClipDetector

                self._winclip_detectors[fabric_type] = WinClipDetector.from_manager(
                    self._manager, fabric_type
                )
            anomaly_score, anomaly_map, heatmap = self._winclip_detectors[fabric_type].detect_anomaly(
                preprocessed_bgr,
                fabric_type,
                support_images,
                support_shots,
            )
            route_key = f"winclip_{fabric_type}_k{support_shots}"
        else:
            if not hasattr(self, "_pattern_classifiers"):
                self._pattern_classifiers = {}
            if fabric_type not in self._pattern_classifiers:
                from app.classifiers.pattern_classifier import PatternClassifier

                self._pattern_classifiers[fabric_type] = PatternClassifier.from_manager(
                    self._manager, fabric_type
                )
            pattern_type, pattern_conf = self._pattern_classifiers[fabric_type].classify_pattern(
                preprocessed_bgr, fabric_type
            )

            if not hasattr(self, "_patchcore_detectors"):
                self._patchcore_detectors = {}
            if fabric_type not in self._patchcore_detectors:
                from app.detectors.patchcore_detector import PatchcoreDetector

                self._patchcore_detectors[fabric_type] = PatchcoreDetector.from_manager(
                    self._manager, fabric_type
                )
            anomaly_score, anomaly_map, heatmap, route_key = self._patchcore_detectors[
                fabric_type
            ].detect_pattern_anomaly(
                preprocessed_bgr,
                fabric_type,
                pattern_type,
            )

        anomaly_class, anomaly_conf = self._manager.classify_anomaly(anomaly_map, fabric_type)

        if fabric_type == "knitted" and self._manager.knitted_proto_classifier is not None:
            proto_query_bgr, used_crop = self._manager._extract_proto_query_crop(preprocessed_bgr, anomaly_map)
            proto_prediction = self._manager.knitted_proto_classifier.predict(proto_query_bgr)
            if proto_prediction is not None:
                anomaly_class, anomaly_conf = proto_prediction
                route_key = (
                    f"{route_key}:knitted_proto_crop"
                    if used_crop
                    else f"{route_key}:knitted_proto_full"
                )

        if fabric_type == "woven" and self._manager.woven_proto_classifier is not None:
            proto_query_bgr, used_crop = self._manager._extract_proto_query_crop(preprocessed_bgr, anomaly_map)
            proto_prediction = self._manager.woven_proto_classifier.predict(proto_query_bgr)
            if proto_prediction is not None:
                anomaly_class, anomaly_conf = proto_prediction
                route_key = (
                    f"{route_key}:woven_proto_crop"
                    if used_crop
                    else f"{route_key}:woven_proto_full"
                )

        return {
            "fabric_type": fabric_type,
            "fabric_confidence": fabric_conf,
            "pattern_type": pattern_type,
            "pattern_confidence": float(np.clip(pattern_conf, 0.0, 1.0)),
            "anomaly_route": route_key,
            "anomaly_score": float(np.clip(anomaly_score, 0.0, 1.0)),
            "anomaly_map": anomaly_map.astype(np.float32),
            "heatmap": heatmap,
            "anomaly_class": anomaly_class,
            "anomaly_confidence": float(np.clip(anomaly_conf, 0.0, 1.0)),
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)
