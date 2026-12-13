"""Helper functions for inspection route extracted from main.py.

Extracted to improve testability and separation of concerns following
Single Responsibility Principle from SOLID refactoring.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any
import uuid

import numpy as np
from flask import Request, current_app, url_for

from app.models import FabricProfile, InspectionRecord, db
from app.repositories import InspectionRepository
from app.utils import (
    apply_clahe_only,
    build_hysteresis_mask,
    blend_heatmap_on_original,
    compute_four_point_score,
    draw_defect_bounding_boxes,
    normalize_decision_label,
    save_bgr_image,
)

_MAX_PROTO_CROP_CACHE = 64
_proto_crop_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_proto_crop_lock = threading.Lock()


def cache_proto_crop(result_id: str, crop_bgr: np.ndarray | None) -> None:
    """Store a bounded in-memory proto crop keyed by result_id for HITL support addition."""
    if crop_bgr is None:
        return
    with _proto_crop_lock:
        if result_id in _proto_crop_cache:
            _proto_crop_cache.move_to_end(result_id)
        _proto_crop_cache[result_id] = crop_bgr.copy()
        while len(_proto_crop_cache) > _MAX_PROTO_CROP_CACHE:
            _proto_crop_cache.popitem(last=False)


def get_cached_proto_crop(result_id: str) -> np.ndarray | None:
    """Retrieve a cached proto crop by result_id, or None if absent/evicted."""
    with _proto_crop_lock:
        crop = _proto_crop_cache.get(result_id)
        if crop is None:
            return None
        _proto_crop_cache.move_to_end(result_id)
        return crop.copy()


@dataclass
class InspectionRequest:
    """Parsed and validated inspection request parameters.

    Attributes
    ----------
    measurement_mode:
        Either "auto_ratio" or "manual_area".
    pattern_mode:
        Either "auto" or "unknown".
    fabric_override:
        Either "auto", "knitted", or "woven".
    support_shots:
        Number of support images for WinCLIP (default 5).
    fabric_width_cm:
        Fabric width in cm (manual_area mode only).
    fabric_height_cm:
        Fabric height in cm (manual_area mode only).
    warnings:
        Non-fatal validation warnings to surface to the user.
    """

    measurement_mode: str
    pattern_mode: str
    fabric_override: str
    support_shots: int
    fabric_width_cm: float | None
    fabric_height_cm: float | None
    profile_id: int | None = None
    profile_preset: str | None = None
    warnings: list[str] = field(default_factory=list)


def parse_inspection_request(request: Request) -> InspectionRequest:
    """Parse and validate inspection request form parameters.

    Extracts form data, applies validation rules, and normalizes values.
    Verbatim extraction of form parsing logic from inspection() route
    (app/routes/main.py lines 84-127).

    Parameters
    ----------
    request:
        Flask request object containing form data.

    Returns
    -------
    parsed:
        Validated inspection request parameters.
    """
    warnings: list[str] = []

    # Measurement mode validation
    measurement_mode = (request.form.get("measurement_mode", "auto_ratio") or "auto_ratio").strip().lower()
    if measurement_mode not in {"auto_ratio", "manual_area"}:
        measurement_mode = "auto_ratio"

    # Pattern mode validation
    pattern_mode = (request.form.get("pattern_mode", "auto") or "auto").strip().lower()
    if pattern_mode not in {"auto", "unknown"}:
        pattern_mode = "auto"

    # Fabric override validation
    fabric_override = (request.form.get("fabric_override", "auto") or "auto").strip().lower()
    if fabric_override not in {"auto", "knitted", "woven"}:
        fabric_override = "auto"

    # Support shots parsing
    support_shots = 5
    if pattern_mode == "unknown":
        try:
            support_shots = _parse_support_shots(request.form.get("support_shots", "5"))
        except ValueError as exc:
            warnings.append(str(exc))
            support_shots = 5

    # Fabric dimensions parsing
    width_raw = request.form.get("fabric_width_cm", "")
    height_raw = request.form.get("fabric_height_cm", "")
    fabric_width_cm: float | None = None
    fabric_height_cm: float | None = None

    if measurement_mode == "manual_area":
        try:
            fabric_width_cm = _parse_positive_float(width_raw)
            fabric_height_cm = _parse_positive_float(height_raw)
        except ValueError:
            warnings.append("Fabric width/height must be positive numbers. Switched to Auto Ratio.")
            measurement_mode = "auto_ratio"
            fabric_width_cm = None
            fabric_height_cm = None

        # Both dimensions required for manual_area
        if (fabric_width_cm is None) != (fabric_height_cm is None):
            warnings.append("Manual Area mode needs both width and height. Switched to Auto Ratio.")
            measurement_mode = "auto_ratio"
            fabric_width_cm = None
            fabric_height_cm = None

    # Optional FabricProfile ID or built-in preset parsing
    profile_id: int | None = None
    profile_preset: str | None = None
    profile_raw = request.form.get("profile_id", "")
    if profile_raw is not None and str(profile_raw).strip() != "":
        raw_str = str(profile_raw).strip()
        if raw_str.lower().startswith("preset:"):
            profile_preset = raw_str.split(":", 1)[1].strip().lower()
        else:
            try:
                profile_id = int(raw_str)
            except (TypeError, ValueError):
                warnings.append("Invalid profile_id ignored.")
                profile_id = None

    preset_raw = request.form.get("profile_preset")
    if preset_raw is not None and str(preset_raw).strip() != "":
        profile_preset = str(preset_raw).strip().lower()

    return InspectionRequest(
        measurement_mode=measurement_mode,
        pattern_mode=pattern_mode,
        fabric_override=fabric_override,
        support_shots=support_shots,
        fabric_width_cm=fabric_width_cm,
        fabric_height_cm=fabric_height_cm,
        profile_id=profile_id,
        profile_preset=profile_preset,
        warnings=warnings,
    )


BUILTIN_PROFILE_PRESETS: dict[str, tuple[float, float, float]] = {
    "balanced": (0.50, 0.55, 0.001),
    "strict": (0.40, 0.45, 0.001),
    "lenient": (0.65, 0.70, 0.001),
}


def resolve_profile_thresholds(
    profile_id: int | str | None,
    *,
    profile_preset: str | None = None,
    default_image_threshold: float = 0.50,
    default_mask_threshold: float = 0.55,
    default_min_component_area: float = 0.001,
) -> tuple[float, float, float, int | None]:
    """Resolve (image_threshold, mask_threshold, min_component_area, active_profile_id) from DB, preset, or defaults."""
    resolved_preset = (
        profile_preset.strip().lower()
        if isinstance(profile_preset, str) and profile_preset.strip()
        else None
    )
    numeric_profile_id: int | None = None
    if isinstance(profile_id, str):
        raw = profile_id.strip()
        if raw.lower().startswith("preset:"):
            resolved_preset = raw.split(":", 1)[1].strip().lower()
        elif raw.lower() in BUILTIN_PROFILE_PRESETS:
            resolved_preset = raw.lower()
        elif raw:
            try:
                numeric_profile_id = int(raw)
            except ValueError:
                numeric_profile_id = None
    else:
        numeric_profile_id = profile_id

    if numeric_profile_id is not None:
        profile = db.session.get(FabricProfile, numeric_profile_id)
        if profile is not None:
            return (
                float(profile.image_threshold),
                float(profile.pixel_threshold),
                float(profile.min_component_area),
                profile.id,
            )

    if resolved_preset and resolved_preset in BUILTIN_PROFILE_PRESETS:
        img_t, pix_t, min_area = BUILTIN_PROFILE_PRESETS[resolved_preset]
        return (float(img_t), float(pix_t), float(min_area), None)

    return (
        float(default_image_threshold),
        float(default_mask_threshold),
        float(default_min_component_area),
        None,
    )


def process_inspection_result(
    inference: dict[str, Any],
    original_bgr: np.ndarray,
    preprocessed_bgr: np.ndarray,
    result_id: str,
    output_dir: Path,
    fabric_width_cm: float | None = None,
    fabric_height_cm: float | None = None,
    mask_threshold: float = 0.60,
    min_component_area: float = 0.0,
    blend_alpha: float = 0.45,
    image_threshold: float = 0.50,
    model_manager: Any | None = None,
) -> dict[str, Any]:
    """Process inspection inference results and generate output files.

    Extracts result processing logic from inspection() route
    (app/routes/main.py lines 172-215). Generates anomaly mask, bounding
    box visualization, blended heatmap, and computes four-point score.

    Parameters
    ----------
    inference:
        ML model inference results containing fabric_type, anomaly_score,
        anomaly_map, heatmap, anomaly_class, etc.
    original_bgr:
        Original input image (BGR format).
    preprocessed_bgr:
        Preprocessed image (after CLAHE).
    result_id:
        Unique identifier for this inspection result.
    output_dir:
        Directory to save output files.
    fabric_width_cm:
        Fabric width in cm (optional, for manual_area mode).
    fabric_height_cm:
        Fabric height in cm (optional, for manual_area mode).
    mask_threshold:
        Threshold for anomaly mask generation (default 0.60).
    blend_alpha:
        Alpha blending factor for heatmap overlay (default 0.45).

    Returns
    -------
    result:
        Dictionary containing file paths, scores, and defect information.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate file names
    original_name = f"{result_id}_original.png"
    preprocessed_name = f"{result_id}_preprocessed.png"
    heatmap_name = f"{result_id}_heatmap.png"
    bbox_name = f"{result_id}_bbox.png"
    blended_name = f"{result_id}_blend_{int(blend_alpha * 100)}.png"
    anomaly_map_name = f"{result_id}_anomaly.npy"

    # Save images
    save_bgr_image(output_dir / original_name, original_bgr)
    save_bgr_image(output_dir / preprocessed_name, preprocessed_bgr)
    save_bgr_image(output_dir / heatmap_name, inference["heatmap"])

    # Generate anomaly mask (two-stage hysteresis)
    anomaly_mask = build_hysteresis_mask(
        inference["anomaly_map"],
        threshold=mask_threshold,
        as_uint8=True,
    )

    # Blend heatmap on original
    blended = blend_heatmap_on_original(
        original_bgr,
        inference["heatmap"],
        alpha=blend_alpha,
        anomaly_map=inference["anomaly_map"],
        defect_threshold=mask_threshold,
    )
    save_bgr_image(output_dir / blended_name, blended)

    # Save anomaly map (numpy array)
    np.save(output_dir / anomaly_map_name, inference["anomaly_map"])

    # Compute four-point score and defects
    four_point_score, decision, defects = compute_four_point_score(
        inference["anomaly_map"],
        fabric_width_cm=fabric_width_cm,
        fabric_height_cm=fabric_height_cm,
        anomaly_mask=anomaly_mask,
        mask_threshold=mask_threshold,
        min_component_area=min_component_area,
    )

    if model_manager is not None and hasattr(model_manager, "classify_defect_boxes") and defects:
        defects = model_manager.classify_defect_boxes(
            original_bgr,
            defects,
            fabric_type=str(inference.get("fabric_type", "woven")),
        )

    detected_classes: list[str] = []
    classified_defects: list[dict[str, Any]] = []
    for defect in defects:
        d_cls = defect.get("defect_class")
        if d_cls:
            classified_defects.append(defect)
            if str(d_cls) not in detected_classes:
                detected_classes.append(str(d_cls))

    if classified_defects:
        best_defect = max(
            classified_defects,
            key=lambda d: (float(d.get("confidence", 0.0)), int(d.get("area", 0))),
        )
        inference["anomaly_class"] = str(best_defect["defect_class"])
        inference["anomaly_confidence"] = float(
            best_defect.get("confidence", inference.get("anomaly_confidence", 0.0))
        )

    # Draw bounding boxes on defects (after per-box classification)
    bbox_visual = draw_defect_bounding_boxes(original_bgr, defects)
    save_bgr_image(output_dir / bbox_name, bbox_visual)

    # Calculate total area
    total_area_cm2 = (
        float(fabric_width_cm * fabric_height_cm)
        if fabric_width_cm is not None and fabric_height_cm is not None
        else None
    )

    # Image-level defect decision
    resolved_image_threshold = float(image_threshold)
    anomaly_score = float(inference.get("anomaly_score", 0.0))
    is_defect = bool(anomaly_score >= resolved_image_threshold)
    frame_status = "DEFECT DETECTED" if (is_defect or four_point_score > 0) else "CLEAN"

    return {
        "original_path": output_dir / original_name,
        "preprocessed_path": output_dir / preprocessed_name,
        "heatmap_path": output_dir / heatmap_name,
        "bbox_path": output_dir / bbox_name,
        "blended_path": output_dir / blended_name,
        "anomaly_map_path": output_dir / anomaly_map_name,
        "image_threshold": resolved_image_threshold,
        "is_defect": is_defect,
        "frame_status": frame_status,
        "four_point_score": four_point_score,
        "decision": decision,
        "defects": defects,
        "detected_classes": detected_classes,
        "total_area_cm2": total_area_cm2,
        "original_name": original_name,
        "preprocessed_name": preprocessed_name,
        "heatmap_name": heatmap_name,
        "bbox_name": bbox_name,
        "blended_name": blended_name,
    }


def _parse_support_shots(value: str | None) -> int:
    """Parse support shots parameter (verbatim from main.py)."""
    if value is None or not str(value).strip():
        raise ValueError("Support shots must be 3, 5, or 10.")
    shots = int(str(value).strip())
    if shots not in {3, 5, 10}:
        raise ValueError("Support shots must be 3, 5, or 10.")
    return shots


def _parse_positive_float(value: str | None) -> float | None:
    """Parse positive float parameter (verbatim from main.py)."""
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "":
        return None
    num = float(stripped)
    if num <= 0:
        raise ValueError("Value must be greater than zero.")
    return num


def execute_inspection_array(
    original_bgr: np.ndarray,
    manager: Any,
    *,
    source_filename: str = "frame.jpg",
    processed_dir: Path | None = None,
    upload_path: Path | None = None,
    roll_id: str | None = None,
    order_id: str | None = None,
    profile_id: int | None = None,
    profile_preset: str | None = None,
    pattern_mode: str = "auto",
    fabric_override: str | None = None,
    measurement_mode: str = "auto_ratio",
    fabric_width_cm: float | None = None,
    fabric_height_cm: float | None = None,
    support_shots: int = 5,
    winclip_support: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run full inspection pipeline on an in-memory BGR frame, persist DB record, and purge 0-pt pass frames."""
    image_threshold, mask_threshold, min_component_area, active_profile_id = resolve_profile_thresholds(
        profile_id,
        profile_preset=profile_preset,
    )

    preprocessed = apply_clahe_only(original_bgr)
    inference = manager.inspect(
        original_bgr,
        preprocessed,
        pattern_mode=pattern_mode,
        fabric_override=fabric_override,
        winclip_support=winclip_support,
        winclip_shots=support_shots,
        roll_id=roll_id,
    )

    result_id = uuid.uuid4().hex
    target_dir = Path(processed_dir or current_app.config["PROCESSED_FOLDER"])
    processing_result = process_inspection_result(
        inference=inference,
        original_bgr=original_bgr,
        preprocessed_bgr=preprocessed,
        result_id=result_id,
        output_dir=target_dir,
        fabric_width_cm=fabric_width_cm,
        fabric_height_cm=fabric_height_cm,
        mask_threshold=mask_threshold,
        min_component_area=min_component_area,
        image_threshold=image_threshold,
        model_manager=manager,
    )

    cache_proto_crop(result_id, inference.get("proto_crop_bgr"))

    four_point_score = int(processing_result["four_point_score"])
    decision = normalize_decision_label(processing_result["decision"])
    images_purged = four_point_score == 0

    if images_purged:
        for asset_key in (
            "original_path",
            "preprocessed_path",
            "heatmap_path",
            "bbox_path",
            "blended_path",
            "anomaly_map_path",
        ):
            asset_path = processing_result.get(asset_key)
            if asset_path is not None:
                Path(asset_path).unlink(missing_ok=True)
        if upload_path is not None:
            Path(upload_path).unlink(missing_ok=True)

    record = InspectionRecord(
        source_filename=source_filename,
        result_id=result_id,
        fabric_type=inference["fabric_type"],
        fabric_confidence=float(inference["fabric_confidence"]),
        anomaly_score=float(inference["anomaly_score"]),
        anomaly_class=inference["anomaly_class"],
        anomaly_confidence=float(inference["anomaly_confidence"]),
        four_point_score=four_point_score,
        four_point_penalty=four_point_score,
        decision=decision,
        roll_id=roll_id,
        order_id=order_id,
        profile_id=active_profile_id,
    )
    InspectionRepository().save(record)

    urls: dict[str, str] = {}
    if not images_purged:
        urls = {
            "original": url_for("main.result_file", filename=processing_result["original_name"]),
            "preprocessed": url_for("main.result_file", filename=processing_result["preprocessed_name"]),
            "heatmap": url_for("main.result_file", filename=processing_result["heatmap_name"]),
            "bbox": url_for("main.result_file", filename=processing_result["bbox_name"]),
            "blended": url_for("main.result_file", filename=processing_result["blended_name"]),
        }

    top_predictions = [
        [str(lbl), float(prob)]
        for lbl, prob in inference.get("top_predictions", [])
    ]

    return {
        "result_id": result_id,
        "source_filename": source_filename,
        "roll_id": roll_id,
        "order_id": order_id,
        "profile_id": active_profile_id,
        "measurement_mode": measurement_mode,
        "fabric_type": inference["fabric_type"],
        "fabric_confidence": float(inference["fabric_confidence"]),
        "pattern_type": inference.get("pattern_type", "plain"),
        "pattern_confidence": float(inference.get("pattern_confidence", 0.5)),
        "pattern_mode": pattern_mode,
        "fabric_override": fabric_override,
        "support_shots": support_shots if pattern_mode == "unknown" else None,
        "anomaly_route": (
            inference.get("anomaly_route")
            or inference.get("route_key")
            or f"{inference['fabric_type']}_fallback"
        ),
        "anomaly_score": float(inference["anomaly_score"]),
        "image_threshold": float(processing_result["image_threshold"]),
        "is_defect": bool(processing_result["is_defect"]),
        "frame_status": str(processing_result["frame_status"]),
        "anomaly_class": inference["anomaly_class"],
        "anomaly_confidence": float(inference["anomaly_confidence"]),
        "top_predictions": top_predictions,
        "four_point_score": four_point_score,
        "four_point_penalty": four_point_score,
        "decision": decision,
        "defects": processing_result["defects"],
        "detected_classes": processing_result.get("detected_classes", []),
        "fabric_width_cm": fabric_width_cm,
        "fabric_height_cm": fabric_height_cm,
        "fabric_total_area_cm2": processing_result["total_area_cm2"],
        "default_alpha": 0.45,
        "heatmap_shape": list(inference["anomaly_map"].shape),
        "images_purged": images_purged,
        "urls": urls,
    }
