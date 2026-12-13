import csv
import hmac
import io
import math
from typing import Any

from sqlalchemy import func
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from ..models import FabricProfile, InspectionRecord, db
from ..utils import normalize_decision_label


profiles_bp = Blueprint("profiles", __name__, url_prefix="/profiles")


@profiles_bp.route("/", methods=["GET", "POST"])
def profiles_home():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        if not name:
            flash("Profile name is required.", "warning")
            return redirect(url_for("profiles.profiles_home"))

        description = request.form.get("description", "").strip()
        try:
            image_threshold = float(request.form.get("image_threshold", "0.50"))
            pixel_threshold = float(request.form.get("pixel_threshold", "0.55"))
            min_component_area = float(request.form.get("min_component_area", "0.001"))
        except ValueError:
            flash("Thresholds and minimum component area must be valid numbers.", "warning")
            return redirect(url_for("profiles.profiles_home"))

        existing = FabricProfile.query.filter(
            func.lower(FabricProfile.name) == name.lower()
        ).first()
        if existing:
            flash("Profile name already exists.", "warning")
            return redirect(url_for("profiles.profiles_home"))

        profile = FabricProfile(
            name=name,
            description=description,
            image_threshold=image_threshold,
            pixel_threshold=pixel_threshold,
            min_component_area=min_component_area,
            active=True,
        )
        db.session.add(profile)
        db.session.commit()

        flash("Profile created.", "success")
        return redirect(url_for("profiles.profiles_home"))

    profiles = FabricProfile.query.order_by(FabricProfile.id.desc()).all()
    return render_template("profiles.html", profiles=profiles)


@profiles_bp.route("/dashboard")
def dashboard():
    total_inspections = db.session.query(func.count(InspectionRecord.id)).scalar() or 0
    avg_anomaly_score = db.session.query(func.avg(InspectionRecord.anomaly_score)).scalar() or 0
    profiles_count = db.session.query(func.count(FabricProfile.id)).scalar() or 0

    decision_counts = (
        db.session.query(
            InspectionRecord.decision,
            func.count(InspectionRecord.id),
        )
        .group_by(InspectionRecord.decision)
        .all()
    )

    fabric_counts = (
        db.session.query(
            InspectionRecord.fabric_type,
            func.count(InspectionRecord.id),
        )
        .group_by(InspectionRecord.fabric_type)
        .all()
    )

    recent = InspectionRecord.query.order_by(InspectionRecord.id.desc()).limit(10).all()

    return render_template(
        "dashboard.html",
        total_inspections=total_inspections,
        avg_anomaly_score=float(avg_anomaly_score),
        profiles_count=profiles_count,
        decision_counts=decision_counts,
        fabric_counts=fabric_counts,
        recent=recent,
    )


def _filtered_history_records(
    roll_id: str | None = None,
    decision: str | None = None,
) -> list[InspectionRecord]:
    query = InspectionRecord.query
    clean_roll = (roll_id or "").strip()
    if clean_roll:
        query = query.filter(InspectionRecord.roll_id == clean_roll)

    clean_decision = (decision or "").strip()
    if clean_decision:
        norm_decision = normalize_decision_label(clean_decision)
        if norm_decision == "PASS":
            query = query.filter(func.upper(InspectionRecord.decision).in_(["PASS", "ACCEPT"]))
        else:
            query = query.filter(func.upper(InspectionRecord.decision) == norm_decision)

    return query.order_by(
        InspectionRecord.created_at.desc(),
        InspectionRecord.id.desc(),
    ).all()


def query_history_payload(
    roll_id: str | None = None,
    decision: str | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable inspection history, KPIs, and counts with normalized decisions."""
    rows = _filtered_history_records(roll_id=roll_id, decision=decision)
    decision_counts: dict[str, int] = {"PASS": 0, "HOLD": 0, "REJECT": 0}
    defect_counts: dict[str, int] = {}
    records_payload: list[dict[str, Any]] = []
    score_sum = 0.0
    penalty_sum = 0

    for rec in rows:
        norm_decision = normalize_decision_label(rec.decision)
        decision_counts[norm_decision] = decision_counts.get(norm_decision, 0) + 1
        defect_label = (rec.anomaly_class or "unknown").strip() or "unknown"
        defect_counts[defect_label] = defect_counts.get(defect_label, 0) + 1
        score_sum += float(rec.anomaly_score or 0.0)
        penalty_sum += int(rec.four_point_penalty or 0)

        records_payload.append(
            {
                "id": rec.id,
                "created_at": rec.created_at.isoformat() if rec.created_at else None,
                "source_filename": rec.source_filename,
                "result_id": rec.result_id,
                "fabric_type": rec.fabric_type,
                "fabric_confidence": float(rec.fabric_confidence or 0.0),
                "anomaly_score": float(rec.anomaly_score or 0.0),
                "anomaly_class": rec.anomaly_class,
                "anomaly_confidence": float(rec.anomaly_confidence or 0.0),
                "four_point_score": int(rec.four_point_score or 0),
                "four_point_penalty": int(rec.four_point_penalty or 0),
                "decision": norm_decision,
                "roll_id": rec.roll_id,
                "order_id": rec.order_id,
                "profile_id": rec.profile_id,
            }
        )

    total = len(rows)
    return {
        "total_inspections": total,
        "avg_anomaly_score": (score_sum / total) if total > 0 else 0.0,
        "total_four_point_penalty": penalty_sum,
        "decision_counts": decision_counts,
        "defect_counts": defect_counts,
        "records": records_payload,
    }


def export_history_csv_text(
    roll_id: str | None = None,
    decision: str | None = None,
) -> str:
    """Serialize filtered inspection history to CSV text with normalized decision labels."""
    rows = _filtered_history_records(roll_id=roll_id, decision=decision)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "created_at",
            "result_id",
            "source_filename",
            "roll_id",
            "order_id",
            "profile_id",
            "fabric_type",
            "fabric_confidence",
            "anomaly_score",
            "anomaly_class",
            "anomaly_confidence",
            "four_point_score",
            "four_point_penalty",
            "decision",
        ]
    )
    for rec in rows:
        writer.writerow(
            [
                rec.id,
                rec.created_at.isoformat() if rec.created_at else "",
                rec.result_id,
                rec.source_filename,
                rec.roll_id or "",
                rec.order_id or "",
                rec.profile_id if rec.profile_id is not None else "",
                rec.fabric_type,
                rec.fabric_confidence,
                rec.anomaly_score,
                rec.anomaly_class or "",
                rec.anomaly_confidence,
                rec.four_point_score,
                rec.four_point_penalty,
                normalize_decision_label(rec.decision),
            ]
        )
    return buf.getvalue()


def _serialize_profile(profile: FabricProfile) -> dict[str, Any]:
    return {
        "id": profile.id,
        "name": profile.name,
        "description": profile.description or "",
        "image_threshold": float(profile.image_threshold),
        "pixel_threshold": float(profile.pixel_threshold),
        "min_component_area": float(profile.min_component_area),
        "active": bool(profile.active),
        "created_at": profile.created_at.isoformat() if profile.created_at else None,
    }


def list_profiles_payload() -> dict[str, Any]:
    """Return all FabricProfile records serialized for JSON API."""
    profiles = FabricProfile.query.order_by(FabricProfile.id.desc()).all()
    return {"profiles": [_serialize_profile(p) for p in profiles]}


def create_profile_from_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Validate and create a FabricProfile from a JSON/form payload."""
    name = str(payload.get("name") or "").strip()
    if not name:
        return {"error": "Profile name is required."}, 400

    description = str(payload.get("description") or "").strip()
    try:
        image_threshold = float(payload.get("image_threshold", 0.50))
        pixel_threshold = float(payload.get("pixel_threshold", 0.55))
        min_component_area = float(payload.get("min_component_area", 0.001))
    except (TypeError, ValueError):
        return {"error": "Thresholds and minimum component area must be valid numbers."}, 400

    if not (
        math.isfinite(image_threshold)
        and math.isfinite(pixel_threshold)
        and math.isfinite(min_component_area)
    ):
        return {"error": "Thresholds and minimum component area must be finite numbers."}, 400

    existing = FabricProfile.query.filter(
        func.lower(FabricProfile.name) == name.lower()
    ).first()
    if existing is not None:
        return {"error": "Profile name already exists."}, 409

    active_raw = payload.get("active", True)
    active = active_raw if isinstance(active_raw, bool) else str(active_raw).strip().lower() not in {"false", "0", "no"}

    profile = FabricProfile(
        name=name,
        description=description,
        image_threshold=image_threshold,
        pixel_threshold=pixel_threshold,
        min_component_area=min_component_area,
        active=active,
    )
    db.session.add(profile)
    db.session.commit()
    return {"profile": _serialize_profile(profile)}, 201


def delete_profile_by_id(profile_id: int) -> tuple[dict[str, Any], int]:
    """Delete a FabricProfile and clear any InspectionRecord references to it."""
    profile = db.session.get(FabricProfile, profile_id)
    if profile is None:
        return {"error": "Profile not found."}, 404

    InspectionRecord.query.filter_by(profile_id=profile_id).update({"profile_id": None})
    db.session.delete(profile)
    db.session.commit()
    return {"deleted": profile_id}, 200


def verify_admin_pin(pin: str | None) -> bool:
    """Verify an admin PIN against current_app.config['ADMIN_PIN'] in constant time."""
    expected = str(current_app.config.get("ADMIN_PIN", "1234"))
    candidate = str(pin or "")
    return hmac.compare_digest(candidate, expected)
