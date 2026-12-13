import json
import math
from pathlib import Path
import threading
from typing import Any, Mapping
import uuid

import cv2
import numpy as np
from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from ..adapters import MLModelManagerAdapter
from ..camera import get_camera_worker
from ..ml_models import MLModelManager
from ..models import InspectionRecord, db
from ..utils import (
    allowed_file,
    apply_clahe_only,
    build_anomaly_mask,
    blend_heatmap_on_original,
    compute_four_point_score,
    draw_defect_bounding_boxes,
    read_bgr_image,
    safe_result_id,
    save_bgr_image,
    suggest_defect_type,
)


main_bp = Blueprint("main", __name__)
_model_manager_lock = threading.Lock()


def parse_positive_float(raw_value: str | None) -> float | None:
    if raw_value is None:
        return None

    value = raw_value.strip()
    if value == "":
        return None

    parsed = float(value)
    if parsed <= 0:
        raise ValueError("Value must be greater than zero.")
    return parsed


def parse_support_shots(raw_value: str | None) -> int:
    if raw_value is None:
        raise ValueError("Support shots must be 3, 5, or 10.")

    value = raw_value.strip()
    if value == "":
        raise ValueError("Support shots must be 3, 5, or 10.")

    shots = int(value)
    if shots not in {3, 5, 10}:
        raise ValueError("Support shots must be 3, 5, or 10.")
    return shots


def get_model_manager() -> MLModelManagerAdapter:
    with _model_manager_lock:
        manager = current_app.extensions.get("ml_model_manager")
        if manager is None:
            manager = MLModelManagerAdapter(MLModelManager(Path(current_app.config["MODEL_DIR"])))
            current_app.extensions["ml_model_manager"] = manager
        return manager


@main_bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@main_bp.route("/results/<path:filename>")
def result_file(filename: str):
    return send_from_directory(current_app.config["PROCESSED_FOLDER"], filename)


@main_bp.route("/", methods=["GET", "POST"])
def inspection():
    """Main inspection route - orchestrates form parsing, ML inference, and result processing."""
    from app.routes.inspection_helpers import (
        parse_inspection_request,
        process_inspection_result,
        resolve_profile_thresholds,
    )
    from app.repositories import InspectionRepository

    result = None

    if request.method == "POST":
        params = parse_inspection_request(request)
        for warning_msg in params.warnings:
            flash(warning_msg, "warning")

        upload = request.files.get("image")
        if upload is None or upload.filename == "":
            flash("Please upload an image first.", "warning")
        elif not allowed_file(upload.filename, current_app.config["ALLOWED_EXTENSIONS"]):
            flash("Unsupported file type.", "danger")
        else:
            source_filename = secure_filename(upload.filename)
            stored_filename = f"{uuid.uuid4().hex}_{source_filename}"
            upload_path = Path(current_app.config["UPLOAD_FOLDER"]) / stored_filename
            upload.save(upload_path)

            try:
                original = read_bgr_image(upload_path)
                preprocessed = apply_clahe_only(original)

                winclip_support: list[np.ndarray] = []
                if params.pattern_mode == "unknown":
                    support_files = request.files.getlist("support_images")
                    if not support_files or not any(file and file.filename for file in support_files):
                        raise ValueError("WinCLIP requires support images.")

                    for support_file in support_files:
                        if support_file is None or support_file.filename == "":
                            continue
                        if not allowed_file(support_file.filename, current_app.config["ALLOWED_EXTENSIONS"]):
                            continue

                        support_name = f"{uuid.uuid4().hex}_{secure_filename(support_file.filename)}"
                        support_path = Path(current_app.config["UPLOAD_FOLDER"]) / support_name
                        support_file.save(support_path)
                        winclip_support.append(apply_clahe_only(read_bgr_image(support_path)))

                    if len(winclip_support) < params.support_shots:
                        raise ValueError(f"WinCLIP requires {params.support_shots} support images.")

                manager = get_model_manager()
                inference = manager.inspect(
                    original,
                    preprocessed,
                    pattern_mode=params.pattern_mode,
                    fabric_override=params.fabric_override,
                    winclip_support=winclip_support,
                    winclip_shots=params.support_shots,
                )

                image_threshold, mask_threshold, min_component_area, active_profile_id = (
                    resolve_profile_thresholds(
                        params.profile_id,
                        profile_preset=params.profile_preset,
                    )
                )

                result_id = uuid.uuid4().hex
                processed_dir = Path(current_app.config["PROCESSED_FOLDER"])
                processing_result = process_inspection_result(
                    inference=inference,
                    original_bgr=original,
                    preprocessed_bgr=preprocessed,
                    result_id=result_id,
                    output_dir=processed_dir,
                    fabric_width_cm=params.fabric_width_cm,
                    fabric_height_cm=params.fabric_height_cm,
                    mask_threshold=mask_threshold,
                    min_component_area=min_component_area,
                    image_threshold=image_threshold,
                    model_manager=manager,
                )

                repo = InspectionRepository()
                record = InspectionRecord(
                    source_filename=source_filename,
                    result_id=result_id,
                    fabric_type=inference["fabric_type"],
                    fabric_confidence=inference["fabric_confidence"],
                    anomaly_score=inference["anomaly_score"],
                    anomaly_class=inference["anomaly_class"],
                    anomaly_confidence=inference["anomaly_confidence"],
                    four_point_score=processing_result["four_point_score"],
                    decision=processing_result["decision"],
                    profile_id=active_profile_id,
                )
                repo.save(record)

                result = {
                    "result_id": result_id,
                    "source_filename": source_filename,
                    "measurement_mode": params.measurement_mode,
                    "fabric_type": inference["fabric_type"],
                    "fabric_confidence": inference["fabric_confidence"],
                    "pattern_type": inference.get("pattern_type", "plain"),
                    "pattern_confidence": inference.get("pattern_confidence", 0.5),
                    "pattern_mode": params.pattern_mode,
                    "fabric_override": params.fabric_override,
                    "support_shots": params.support_shots if params.pattern_mode == "unknown" else None,
                    "anomaly_route": inference.get("anomaly_route", f"{inference['fabric_type']}_fallback"),
                    "anomaly_score": inference["anomaly_score"],
                    "image_threshold": processing_result["image_threshold"],
                    "is_defect": processing_result["is_defect"],
                    "anomaly_class": inference["anomaly_class"],
                    "anomaly_confidence": inference["anomaly_confidence"],
                    "four_point_score": processing_result["four_point_score"],
                    "decision": processing_result["decision"],
                    "defects": processing_result["defects"],
                    "detected_classes": processing_result.get("detected_classes", []),
                    "fabric_width_cm": params.fabric_width_cm,
                    "fabric_height_cm": params.fabric_height_cm,
                    "fabric_total_area_cm2": processing_result["total_area_cm2"],
                    "default_alpha": 0.45,
                    "heatmap_shape": list(inference["anomaly_map"].shape),
                    "urls": {
                        "original": url_for("main.result_file", filename=processing_result["original_name"]),
                        "preprocessed": url_for(
                            "main.result_file", filename=processing_result["preprocessed_name"]
                        ),
                        "heatmap": url_for("main.result_file", filename=processing_result["heatmap_name"]),
                        "bbox": url_for("main.result_file", filename=processing_result["bbox_name"]),
                        "blended": url_for("main.result_file", filename=processing_result["blended_name"]),
                    },
                }
                flash("Inspection complete.", "success")
            except Exception as exc:
                current_app.logger.exception("Inspection failed: %s", exc)
                flash(f"Inspection failed: {exc}", "danger")

    if request.method == "GET":
        from app.routes.adapt import get_support_counts_summary
        from app.routes.profiles import list_profiles_payload

        profiles = list_profiles_payload().get("profiles", [])
        try:
            support_counts = get_support_counts_summary(get_model_manager())
        except Exception:
            support_counts = {}
        bootstrap_json = json.dumps(
            {
                "profiles": profiles,
                "support_counts": support_counts,
            }
        )
        return render_template(
            "index.html",
            profiles=profiles,
            support_counts=support_counts,
            bootstrap_json=bootstrap_json,
        )

    recent_runs = InspectionRepository().find_recent(limit=8)

    return render_template(
        "inspection.html",
        result=result,
        recent_runs=recent_runs,
    )


@main_bp.route("/api/blend", methods=["POST"])
def blend_api():
    payload = request.get_json(silent=True) or {}

    try:
        result_id = safe_result_id(str(payload.get("result_id", "")))
        alpha = float(payload.get("alpha", 0.45))
        if not math.isfinite(alpha):
            raise ValueError("alpha must be a finite number.")
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    alpha = max(0.0, min(alpha, 1.0))
    processed_dir = Path(current_app.config["PROCESSED_FOLDER"])

    original_path = processed_dir / f"{result_id}_original.png"
    heatmap_path = processed_dir / f"{result_id}_heatmap.png"
    anomaly_map_path = processed_dir / f"{result_id}_anomaly.npy"
    blend_name = f"{result_id}_blend_{int(alpha * 100):02d}.png"
    blend_path = processed_dir / blend_name

    if not original_path.exists() or not heatmap_path.exists() or not anomaly_map_path.exists():
        return jsonify({"error": "Missing result assets."}), 404

    original = read_bgr_image(original_path)
    heatmap = read_bgr_image(heatmap_path)
    anomaly_map = np.load(anomaly_map_path)
    blended = blend_heatmap_on_original(
        original,
        heatmap,
        alpha,
        anomaly_map=anomaly_map,
    )
    save_bgr_image(blend_path, blended)

    return jsonify(
        {
            "alpha": alpha,
            "url": url_for("main.result_file", filename=blend_name),
        }
    )


@main_bp.route("/api/local-score", methods=["POST"])
def local_score_api():
    payload = request.get_json(silent=True) or {}

    try:
        result_id = safe_result_id(str(payload.get("result_id", "")))
        x = float(payload.get("x", 0.0))
        y = float(payload.get("y", 0.0))
        view_width = max(1.0, float(payload.get("viewWidth", 1.0)))
        view_height = max(1.0, float(payload.get("viewHeight", 1.0)))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    anomaly_map_path = Path(current_app.config["PROCESSED_FOLDER"]) / f"{result_id}_anomaly.npy"
    if not anomaly_map_path.exists():
        return jsonify({"error": "Anomaly map not found."}), 404

    anomaly_map = np.load(anomaly_map_path)
    h, w = anomaly_map.shape[:2]

    map_x = int(np.clip((x / view_width) * (w - 1), 0, w - 1))
    map_y = int(np.clip((y / view_height) * (h - 1), 0, h - 1))

    local_score = float(np.clip(anomaly_map[map_y, map_x], 0.0, 1.0))

    record = InspectionRecord.query.filter_by(result_id=result_id).first()
    fabric_type = record.fabric_type if record else "woven"
    suggested = (
        record.anomaly_class
        if record and record.anomaly_class
        else suggest_defect_type(local_score, fabric_type)
    )

    return jsonify(
        {
            "x": map_x,
            "y": map_y,
            "local_score": local_score,
            "suggested_defect": suggested,
        }
    )


@main_bp.route("/api/pipeline-preview", methods=["POST"])
def pipeline_preview_api():
    upload = request.files.get("image")
    if upload is None or upload.filename == "":
        return jsonify({"error": "Please upload an image first."}), 400

    if not allowed_file(upload.filename, current_app.config["ALLOWED_EXTENSIONS"]):
        return jsonify({"error": "Unsupported file type."}), 400

    source_filename = secure_filename(upload.filename)
    stored_filename = f"{uuid.uuid4().hex}_{source_filename}"
    upload_path = Path(current_app.config["UPLOAD_FOLDER"]) / stored_filename
    upload.save(upload_path)

    try:
        original = read_bgr_image(upload_path)
        preprocessed = apply_clahe_only(original)

        manager = get_model_manager()
        inference = manager.inspect(original, preprocessed)

        return jsonify(
            {
                "fabric_type": inference["fabric_type"],
                "fabric_confidence": float(inference["fabric_confidence"]),
                "pattern_type": inference.get("pattern_type", "plain"),
                "pattern_confidence": float(inference.get("pattern_confidence", 0.0)),
                "anomaly_route": inference.get("anomaly_route", "fallback"),
                "anomaly_score": float(inference["anomaly_score"]),
                "anomaly_class": inference["anomaly_class"],
                "anomaly_confidence": float(inference["anomaly_confidence"]),
            }
        )
    except Exception as exc:
        current_app.logger.exception("Pipeline preview failed: %s", exc)
        return jsonify({"error": str(exc)}), 500
    finally:
        try:
            upload_path.unlink(missing_ok=True)
        except Exception:
            current_app.logger.debug("Could not clean temporary preview upload: %s", upload_path)


@main_bp.route("/api/camera/start", methods=["POST"])
def camera_start_api():
    payload = request.get_json(silent=True) or {}
    source = payload.get("source", 0)
    if source is None:
        source = 0
    elif isinstance(source, str) and source.strip().isdigit():
        source = int(source.strip())
    elif isinstance(source, bool) or not isinstance(source, (int, str)):
        return jsonify({"available": False, "error": "Invalid camera source."}), 503

    worker = get_camera_worker()
    if not worker.start(source):
        return (
            jsonify(
                {
                    "available": False,
                    "error": worker.last_error or "Camera is unavailable.",
                }
            ),
            503,
        )

    return jsonify({"available": True}), 200


@main_bp.route("/api/camera/stop", methods=["POST"])
def camera_stop_api():
    worker = get_camera_worker()
    worker.stop()
    return jsonify({"running": False}), 200


@main_bp.route("/api/camera/stream", methods=["GET"])
def camera_stream_api():
    worker = get_camera_worker()
    if not worker.is_running():
        return (
            jsonify(
                {
                    "available": False,
                    "error": worker.last_error or "Camera stream unavailable.",
                }
            ),
            503,
        )

    return Response(
        worker.mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@main_bp.route("/api/camera/frame", methods=["GET"])
def camera_frame_api():
    worker = get_camera_worker()
    if hasattr(worker, "is_running") and not worker.is_running():
        return (
            jsonify(
                {
                    "available": False,
                    "error": getattr(worker, "last_error", None) or "Camera is not running.",
                }
            ),
            503,
        )

    jpeg = worker.get_latest_jpeg()
    if jpeg is None:
        return (
            jsonify(
                {
                    "available": False,
                    "error": getattr(worker, "last_error", None) or "No camera frame available.",
                }
            ),
            503,
        )

    return Response(jpeg, status=200, mimetype="image/jpeg")


def _extract_async_metadata(source: Mapping[str, Any]) -> dict[str, Any]:
    roll_id_raw = str(source.get("roll_id") or "").strip()
    order_id_raw = str(source.get("order_id") or "").strip()
    profile_raw = source.get("profile_id")
    profile_id: int | None = None
    profile_preset_raw = source.get("profile_preset")
    profile_preset: str | None = (
        str(profile_preset_raw).strip().lower()
        if profile_preset_raw is not None and str(profile_preset_raw).strip() != ""
        else None
    )
    if profile_raw is not None and str(profile_raw).strip() != "":
        raw_str = str(profile_raw).strip()
        if raw_str.lower().startswith("preset:"):
            profile_preset = raw_str.split(":", 1)[1].strip().lower()
        else:
            try:
                profile_id = int(raw_str)
            except (TypeError, ValueError) as exc:
                raise ValueError("profile_id must be an integer.") from exc

    pattern_mode = str(source.get("pattern_mode") or "auto").strip().lower()
    if pattern_mode not in {"auto", "unknown"}:
        pattern_mode = "auto"

    measurement_mode = str(source.get("measurement_mode") or "auto_ratio").strip().lower()
    if measurement_mode not in {"auto_ratio", "manual_area"}:
        measurement_mode = "auto_ratio"

    fabric_override = str(source.get("fabric_override") or "auto").strip().lower()
    if fabric_override not in {"auto", "knitted", "woven"}:
        fabric_override = "auto"

    support_shots = 5
    if pattern_mode == "unknown":
        support_shots = parse_support_shots(
            str(source.get("support_shots")) if source.get("support_shots") is not None else "5"
        )

    fabric_width_cm: float | None = None
    fabric_height_cm: float | None = None
    if measurement_mode == "manual_area":
        w_raw = source.get("fabric_width_cm")
        h_raw = source.get("fabric_height_cm")
        fabric_width_cm = parse_positive_float(str(w_raw) if w_raw is not None else None)
        fabric_height_cm = parse_positive_float(str(h_raw) if h_raw is not None else None)
        if (fabric_width_cm is None) != (fabric_height_cm is None):
            measurement_mode = "auto_ratio"
            fabric_width_cm = None
            fabric_height_cm = None

    return {
        "roll_id": roll_id_raw or None,
        "order_id": order_id_raw or None,
        "profile_id": profile_id,
        "profile_preset": profile_preset,
        "pattern_mode": pattern_mode,
        "measurement_mode": measurement_mode,
        "fabric_override": fabric_override,
        "support_shots": support_shots,
        "fabric_width_cm": fabric_width_cm,
        "fabric_height_cm": fabric_height_cm,
    }


def _decode_uploaded_bgr(file_storage: Any) -> np.ndarray | None:
    raw_bytes = file_storage.read()
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@main_bp.route("/api/inspect", methods=["POST"])
def api_inspect():
    from app.routes.inspection_helpers import execute_inspection_array

    upload = request.files.get("image")
    if upload is None:
        return jsonify({"error": "Please upload an image first."}), 400

    raw_filename = (upload.filename or "").strip()
    if raw_filename and "." in raw_filename:
        if not allowed_file(raw_filename, current_app.config["ALLOWED_EXTENSIONS"]):
            return jsonify({"error": "Unsupported file type."}), 400

    original_bgr = _decode_uploaded_bgr(upload)
    if original_bgr is None:
        return jsonify({"error": "Unable to decode uploaded image."}), 400

    source_filename = secure_filename(raw_filename) if raw_filename else "frame.jpg"
    if not source_filename:
        source_filename = "frame.jpg"

    raw_meta: dict[str, Any] = dict(request.form)
    if not raw_meta and request.is_json:
        raw_meta = request.get_json(silent=True) or {}

    try:
        meta = _extract_async_metadata(raw_meta)
        winclip_support: list[np.ndarray] = []
        if meta["pattern_mode"] == "unknown":
            for sup_file in request.files.getlist("support_images"):
                if sup_file is None:
                    continue
                sup_bgr = _decode_uploaded_bgr(sup_file)
                if sup_bgr is not None:
                    winclip_support.append(apply_clahe_only(sup_bgr))

        payload = execute_inspection_array(
            original_bgr,
            get_model_manager(),
            source_filename=source_filename,
            winclip_support=winclip_support or None,
            **meta,
        )
        return jsonify(payload), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("Async /api/inspect failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


@main_bp.route("/api/inspect_latest", methods=["POST"])
def api_inspect_latest():
    from app.routes.inspection_helpers import execute_inspection_array

    worker = get_camera_worker()
    if hasattr(worker, "is_running") and not worker.is_running():
        return jsonify({"error": "Camera is not running."}), 503

    frame = worker.get_latest_frame()
    if frame is None:
        return jsonify({"error": "No camera frame available."}), 503

    raw_meta: dict[str, Any] = dict(request.form)
    if not raw_meta and request.is_json:
        raw_meta = request.get_json(silent=True) or {}

    try:
        meta = _extract_async_metadata(raw_meta)
        winclip_support: list[np.ndarray] = []
        if meta["pattern_mode"] == "unknown":
            for sup_file in request.files.getlist("support_images"):
                if sup_file is None:
                    continue
                sup_bgr = _decode_uploaded_bgr(sup_file)
                if sup_bgr is not None:
                    winclip_support.append(apply_clahe_only(sup_bgr))

        payload = execute_inspection_array(
            frame,
            get_model_manager(),
            source_filename="camera_latest.jpg",
            winclip_support=winclip_support or None,
            **meta,
        )
        return jsonify(payload), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("Async /api/inspect_latest failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


@main_bp.route("/api/support/add", methods=["POST"])
def api_support_add():
    from app.routes.adapt import add_support_sample
    from app.routes.inspection_helpers import get_cached_proto_crop

    if request.is_json:
        payload = request.get_json(silent=True) or {}
    else:
        payload = dict(request.form)

    fabric_type = str(payload.get("fabric_type") or "").strip().lower()
    defect_class = str(payload.get("defect_class") or "").strip().lower()
    if fabric_type not in {"knitted", "woven", "knit", "weave", "knitten"}:
        return jsonify({"error": "Valid fabric_type ('knitted' or 'woven') is required."}), 400
    if not defect_class:
        return jsonify({"error": "defect_class is required."}), 400

    crop_bgr: np.ndarray | None = None
    upload = request.files.get("crop") or request.files.get("image")
    if upload is not None:
        crop_bgr = _decode_uploaded_bgr(upload)
        if crop_bgr is None:
            return jsonify({"error": "Unable to decode support crop image."}), 400
    else:
        raw_result_id = str(payload.get("result_id") or "").strip()
        if not raw_result_id:
            return jsonify({"error": "Either crop image or result_id is required."}), 400
        try:
            rid = safe_result_id(raw_result_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        crop_bgr = get_cached_proto_crop(rid)
        if crop_bgr is None:
            orig_path = Path(current_app.config["PROCESSED_FOLDER"]) / f"{rid}_original.png"
            if orig_path.exists():
                crop_bgr = read_bgr_image(orig_path)

        if crop_bgr is None:
            return jsonify({"error": "Support crop not found for result_id."}), 404

    try:
        result = add_support_sample(
            fabric_type,
            defect_class,
            crop_bgr,
            manager=get_model_manager(),
        )
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("Support add failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


@main_bp.route("/api/history", methods=["GET"])
def api_history():
    from app.routes.profiles import query_history_payload

    roll_id = request.args.get("roll_id")
    decision = request.args.get("decision")
    return jsonify(query_history_payload(roll_id=roll_id, decision=decision)), 200


@main_bp.route("/api/export_csv", methods=["GET"])
def api_export_csv():
    from app.routes.profiles import export_history_csv_text

    roll_id = request.args.get("roll_id")
    decision = request.args.get("decision")
    csv_text = export_history_csv_text(roll_id=roll_id, decision=decision)
    return Response(
        csv_text,
        status=200,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=inspection_history.csv"},
    )


@main_bp.route("/api/profiles", methods=["GET", "POST"])
def api_profiles():
    from app.routes.profiles import create_profile_from_payload, list_profiles_payload

    if request.method == "GET":
        return jsonify(list_profiles_payload()), 200

    payload = (
        request.get_json(silent=True) or {}
        if request.is_json
        else dict(request.form)
    )
    body, status_code = create_profile_from_payload(payload)
    return jsonify(body), status_code


@main_bp.route("/api/profiles/<int:profile_id>", methods=["DELETE"])
def api_delete_profile(profile_id: int):
    from app.routes.profiles import delete_profile_by_id

    body, status_code = delete_profile_by_id(profile_id)
    return jsonify(body), status_code


@main_bp.route("/api/admin/unlock", methods=["POST"])
def api_admin_unlock():
    from app.routes.profiles import verify_admin_pin

    payload = (
        request.get_json(silent=True) or {}
        if request.is_json
        else dict(request.form)
    )
    if verify_admin_pin(payload.get("pin")):
        return jsonify({"unlocked": True}), 200
    return jsonify({"unlocked": False}), 401
