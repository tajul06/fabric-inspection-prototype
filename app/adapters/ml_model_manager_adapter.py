import threading
from typing import Any
import numpy as np
from app.interfaces import InspectionOutput
from app.ml_models import MLModelManager


class MLModelManagerAdapter:
    """Adapter wrapping MLModelManager, implements IInspectionPipeline with an orchestration skeleton."""

    def __init__(self, manager: MLModelManager) -> None:
        self._manager = manager
        self._init_lock = threading.Lock()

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
        """Orchestrate inspection pipeline using extracted classifiers and detectors."""
        normalized_mode = (pattern_mode or "auto").strip().lower()
        if normalized_mode not in {"auto", "unknown"}:
            normalized_mode = "auto"

        normalized_override = self._manager._normalize_fabric_override(fabric_override)
        locked_roll = (
            self._manager.get_roll_lock(roll_id)
            if roll_id and normalized_override is None and normalized_mode == "auto"
            else None
        )

        if locked_roll is not None:
            fabric_type, locked_pattern = locked_roll
            fabric_conf = 1.0
        elif normalized_override:
            fabric_type = normalized_override
            fabric_conf = 1.0
            locked_pattern = None
        else:
            if not hasattr(self, "_fabric_classifier"):
                with self._init_lock:
                    if not hasattr(self, "_fabric_classifier"):
                        from app.classifiers.fabric_classifier import FabricClassifier

                        self._fabric_classifier = FabricClassifier.from_manager(self._manager)
            fabric_type, fabric_conf = self._fabric_classifier.classify_fabric(preprocessed_bgr)
            locked_pattern = None

        support_images = winclip_support or normal_samples or []
        support_shots = self._manager._normalize_winclip_shots(winclip_shots)

        if normalized_mode == "unknown":
            if len(support_images) < support_shots:
                raise ValueError(f"WinCLIP requires {support_shots} support images.")
            pattern_type = "unknown"
            pattern_conf = 0.0

            if not hasattr(self, "_winclip_detectors") or fabric_type not in self._winclip_detectors:
                with self._init_lock:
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
            if locked_pattern is not None:
                pattern_type = locked_pattern
                pattern_conf = 1.0
            else:
                if not hasattr(self, "_pattern_classifiers") or fabric_type not in self._pattern_classifiers:
                    with self._init_lock:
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
                if roll_id and normalized_override is None:
                    self._manager.set_roll_lock(roll_id, fabric_type, pattern_type)

            if not hasattr(self, "_patchcore_detectors") or fabric_type not in self._patchcore_detectors:
                with self._init_lock:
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
        top_predictions: list[tuple[str, float]] = [
            (anomaly_class, float(np.clip(anomaly_conf, 0.0, 1.0)))
        ]
        proto_query_bgr, used_crop = self._manager._extract_proto_query_crop(
            preprocessed_bgr, anomaly_map
        )
        proto_crop_bgr: np.ndarray | None = proto_query_bgr

        proto_classifier = (
            self._manager.knitted_proto_classifier
            if fabric_type == "knitted"
            else self._manager.woven_proto_classifier
            if fabric_type == "woven"
            else None
        )
        if proto_classifier is not None:
            if hasattr(proto_classifier, "predict_topk"):
                topk = proto_classifier.predict_topk(proto_query_bgr, k=2)
            else:
                pred = proto_classifier.predict(proto_query_bgr)
                topk = [pred] if pred is not None else []
            if topk:
                top_predictions = [(str(lbl), float(np.clip(prob, 0.0, 1.0))) for lbl, prob in topk]
                anomaly_class, anomaly_conf = top_predictions[0]
                route_key = (
                    f"{route_key}:{fabric_type}_proto_crop"
                    if used_crop
                    else f"{route_key}:{fabric_type}_proto_full"
                )

        return InspectionOutput(
            fabric_type=fabric_type,
            fabric_confidence=fabric_conf,
            pattern_type=pattern_type,
            pattern_confidence=float(np.clip(pattern_conf, 0.0, 1.0)),
            anomaly_route=route_key,
            anomaly_score=float(np.clip(anomaly_score, 0.0, 1.0)),
            anomaly_map=anomaly_map.astype(np.float32),
            heatmap=heatmap,
            anomaly_class=anomaly_class,
            anomaly_confidence=float(np.clip(anomaly_conf, 0.0, 1.0)),
            top_predictions=top_predictions,
            proto_crop_bgr=proto_crop_bgr,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)
