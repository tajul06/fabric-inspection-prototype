"""Helper functions for inspection route extracted from main.py.

Extracted to improve testability and separation of concerns following
Single Responsibility Principle from SOLID refactoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from flask import Request

from app.utils import (
    build_anomaly_mask,
    blend_heatmap_on_original,
    compute_four_point_score,
    draw_defect_bounding_boxes,
    save_bgr_image,
)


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

    return InspectionRequest(
        measurement_mode=measurement_mode,
        pattern_mode=pattern_mode,
        fabric_override=fabric_override,
        support_shots=support_shots,
        fabric_width_cm=fabric_width_cm,
        fabric_height_cm=fabric_height_cm,
        warnings=warnings,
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
    blend_alpha: float = 0.45,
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

    # Generate anomaly mask
    anomaly_mask = build_anomaly_mask(
        inference["anomaly_map"],
        threshold=mask_threshold,
        apply_morphology=True,
        as_uint8=True,
    )

    # Blend heatmap on original
    blended = blend_heatmap_on_original(
        original_bgr,
        inference["heatmap"],
        alpha=blend_alpha,
        anomaly_map=inference["anomaly_map"],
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
    )

    # Draw bounding boxes on defects
    bbox_visual = draw_defect_bounding_boxes(original_bgr, defects)
    save_bgr_image(output_dir / bbox_name, bbox_visual)

    # Calculate total area
    total_area_cm2 = (
        float(fabric_width_cm * fabric_height_cm)
        if fabric_width_cm is not None and fabric_height_cm is not None
        else None
    )

    return {
        "original_path": output_dir / original_name,
        "preprocessed_path": output_dir / preprocessed_name,
        "heatmap_path": output_dir / heatmap_name,
        "bbox_path": output_dir / bbox_name,
        "blended_path": output_dir / blended_name,
        "anomaly_map_path": output_dir / anomaly_map_name,
        "four_point_score": four_point_score,
        "decision": decision,
        "defects": defects,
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
