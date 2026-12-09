import io
import cv2
import numpy as np

from app.models import FabricProfile, InspectionRecord, db


def test_api_inspect_pass_zero_points_purges_images(client, app, monkeypatch):
    buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()

    class StubManager:
        def inspect(self, *args, **kwargs):
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.98,
                "pattern_type": "plain",
                "pattern_confidence": 0.95,
                "anomaly_score": 0.05,
                "anomaly_map": np.zeros((64, 64), dtype=np.float32),
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "normal",
                "anomaly_confidence": 0.99,
                "top_predictions": [("normal", 0.99), ("stain", 0.01)],
                "route_key": "patchcore:woven",
                "proto_crop_bgr": None,
            }

    monkeypatch.setattr("app.routes.main.get_model_manager", lambda: StubManager())
    res = client.post(
        "/api/inspect",
        data={
            "image": (io.BytesIO(buf), "frame.jpg"),
            "roll_id": "ROLL-99",
            "order_id": "ORD-1",
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["decision"] == "PASS"
    assert payload["four_point_score"] == 0

    with app.app_context():
        rec = InspectionRecord.query.filter_by(roll_id="ROLL-99").first()
        assert rec is not None and rec.four_point_penalty == 0
        assert not any(app.config["PROCESSED_FOLDER"].glob(f"{rec.result_id}_*"))


def test_api_history_normalizes_legacy_accept_and_exports_csv(client, app):
    with app.app_context():
        db.session.add(
            InspectionRecord(
                source_filename="old.jpg",
                result_id="a" * 32,
                fabric_type="woven",
                fabric_confidence=0.9,
                anomaly_score=0.2,
                anomaly_class="normal",
                anomaly_confidence=0.9,
                four_point_score=2,
                four_point_penalty=2,
                decision="Accept",
                roll_id="ROLL-LEGACY",
            )
        )
        db.session.commit()

    hist = client.get("/api/history?roll_id=ROLL-LEGACY").get_json()
    assert hist["records"][0]["decision"] == "PASS"

    csv_res = client.get("/api/export_csv?roll_id=ROLL-LEGACY")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type
    assert "PASS" in csv_res.get_data(as_text=True)

    filtered_hist = client.get("/api/history?roll_id=ROLL-LEGACY&decision=PASS").get_json()
    assert filtered_hist["total_inspections"] == 1
    assert filtered_hist["decision_counts"]["PASS"] == 1
    assert filtered_hist["total_four_point_penalty"] == 2
    assert filtered_hist["defect_counts"]["normal"] == 1


def test_api_inspect_latest_503_and_200(client, monkeypatch):
    class EmptyWorker:
        def get_latest_frame(self):
            return None

    monkeypatch.setattr("app.routes.main.get_camera_worker", lambda: EmptyWorker())
    res_empty = client.post("/api/inspect_latest", json={"roll_id": "ROLL-CAM"})
    assert res_empty.status_code == 503

    captured_kwargs = {}

    class FrameWorker:
        def get_latest_frame(self):
            return np.zeros((64, 64, 3), dtype=np.uint8)

    class StubManager:
        def inspect(self, *args, **kwargs):
            captured_kwargs.update(kwargs)
            return {
                "fabric_type": "knitted",
                "fabric_confidence": 0.94,
                "pattern_type": "rib",
                "pattern_confidence": 0.91,
                "anomaly_score": 0.12,
                "anomaly_map": np.zeros((64, 64), dtype=np.float32),
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "normal",
                "anomaly_confidence": 0.95,
                "top_predictions": [("normal", 0.95)],
                "route_key": "patchcore:knitted",
                "proto_crop_bgr": None,
            }

    monkeypatch.setattr("app.routes.main.get_camera_worker", lambda: FrameWorker())
    monkeypatch.setattr("app.routes.main.get_model_manager", lambda: StubManager())

    res_ok = client.post("/api/inspect_latest", json={"roll_id": "ROLL-CAM", "order_id": "ORD-7"})
    assert res_ok.status_code == 200
    data = res_ok.get_json()
    assert data["roll_id"] == "ROLL-CAM"
    assert data["fabric_type"] == "knitted"
    assert captured_kwargs.get("roll_id") == "ROLL-CAM"


def test_api_inspect_preserves_defect_images_and_applies_profile_thresholds(client, app, monkeypatch):
    with app.app_context():
        strict_profile = FabricProfile(
            name="Strict Filter",
            pixel_threshold=0.50,
            min_component_area=0.50,
            image_threshold=0.50,
        )
        db.session.add(strict_profile)
        db.session.commit()
        strict_id = strict_profile.id

    anomaly_map = np.zeros((64, 64), dtype=np.float32)
    anomaly_map[10:20, 10:20] = 1.0  # ~2.4% area -> normally 3 points, filtered out by min_component_area=0.50
    buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()

    class StubManager:
        def inspect(self, *args, **kwargs):
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.97,
                "pattern_type": "plain",
                "pattern_confidence": 0.93,
                "anomaly_score": 0.85,
                "anomaly_map": anomaly_map.copy(),
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "hole",
                "anomaly_confidence": 0.92,
                "top_predictions": [("hole", 0.92)],
                "route_key": "patchcore:woven",
                "proto_crop_bgr": np.ones((32, 32, 3), dtype=np.uint8),
            }

    monkeypatch.setattr("app.routes.main.get_model_manager", lambda: StubManager())

    # Without profile: defect preserved on disk (four_point_score > 0)
    res_defect = client.post(
        "/api/inspect",
        data={"image": (io.BytesIO(buf), "defect.jpg"), "roll_id": "ROLL-DEF"},
        content_type="multipart/form-data",
    )
    assert res_defect.status_code == 200
    defect_payload = res_defect.get_json()
    assert defect_payload["four_point_score"] > 0
    assert defect_payload["images_purged"] is False
    assert "original" in defect_payload["urls"]
    with app.app_context():
        assert any(app.config["PROCESSED_FOLDER"].glob(f"{defect_payload['result_id']}_*"))

    # With strict profile: min_component_area=0.50 filters out the 2.4% component -> 0 pts & purged
    res_filtered = client.post(
        "/api/inspect",
        data={
            "image": (io.BytesIO(buf), "defect.jpg"),
            "roll_id": "ROLL-FILT",
            "profile_id": str(strict_id),
        },
        content_type="multipart/form-data",
    )
    assert res_filtered.status_code == 200
    filt_payload = res_filtered.get_json()
    assert filt_payload["four_point_score"] == 0
    assert filt_payload["images_purged"] is True
    assert filt_payload["profile_id"] == strict_id


def test_api_support_add_via_cached_result_id_and_multipart(client, monkeypatch):
    calls = []

    class StubManager:
        def inspect(self, *args, **kwargs):
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.99,
                "pattern_type": "plain",
                "pattern_confidence": 0.95,
                "anomaly_score": 0.80,
                "anomaly_map": np.zeros((64, 64), dtype=np.float32),
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "stain",
                "anomaly_confidence": 0.88,
                "top_predictions": [("stain", 0.88)],
                "route_key": "patchcore:woven:woven_proto_crop",
                "proto_crop_bgr": np.full((24, 24, 3), 120, dtype=np.uint8),
            }

        def save_support_crop(self, fabric_type, defect_class, crop_bgr):
            calls.append(("save", fabric_type, defect_class, crop_bgr.shape))
            return f"support/{fabric_type}/{defect_class}/hitl.png"

        def reload_proto_support(self, fabric_type):
            calls.append(("reload", fabric_type))
            return {"stain": 1}

        def get_support_counts(self):
            return {"knitted": {}, "woven": {"stain": 1}}

    monkeypatch.setattr("app.routes.main.get_model_manager", lambda: StubManager())

    buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()
    inspect_res = client.post(
        "/api/inspect",
        data={"image": (io.BytesIO(buf), "q.jpg")},
        content_type="multipart/form-data",
    )
    result_id = inspect_res.get_json()["result_id"]

    add_json = client.post(
        "/api/support/add",
        json={"result_id": result_id, "fabric_type": "woven", "defect_class": "stain"},
    )
    assert add_json.status_code == 200
    body = add_json.get_json()
    assert body["ok"] is True
    assert body["support_counts"]["woven"]["stain"] == 1
    assert ("save", "woven", "stain", (24, 24, 3)) in calls
    assert ("reload", "woven") in calls

    add_multi = client.post(
        "/api/support/add",
        data={
            "crop": (io.BytesIO(buf), "crop.jpg"),
            "fabric_type": "knitted",
            "defect_class": "snag",
        },
        content_type="multipart/form-data",
    )
    assert add_multi.status_code == 200
    assert ("save", "knitted", "snag", (64, 64, 3)) in calls


def test_api_profiles_crud_and_admin_unlock(client, app):
    create_res = client.post(
        "/api/profiles",
        json={
            "name": "Denim Heavy",
            "description": "Heavy twill",
            "image_threshold": 0.95,
            "pixel_threshold": 0.75,
            "min_component_area": 0.002,
        },
    )
    assert create_res.status_code == 201
    created = create_res.get_json()["profile"]
    assert created["name"] == "Denim Heavy"
    assert created["pixel_threshold"] == 0.75

    dup_res = client.post("/api/profiles", json={"name": "denim heavy"})
    assert dup_res.status_code == 409

    list_res = client.get("/api/profiles")
    assert list_res.status_code == 200
    names = [p["name"] for p in list_res.get_json()["profiles"]]
    assert "Denim Heavy" in names

    app.config["ADMIN_PIN"] = "4321"
    bad_pin = client.post("/api/admin/unlock", json={"pin": "0000"})
    assert bad_pin.status_code == 401
    assert bad_pin.get_json()["unlocked"] is False

    good_pin = client.post("/api/admin/unlock", json={"pin": "4321"})
    assert good_pin.status_code == 200
    assert good_pin.get_json()["unlocked"] is True


def test_api_camera_frame_and_inspect_latest_winclip_multipart(client, monkeypatch):
    jpeg_bytes = cv2.imencode(".jpg", np.full((32, 32, 3), 120, dtype=np.uint8))[1].tobytes()

    class StoppedWorker:
        last_error = "Camera stopped"

        def is_running(self):
            return False

        def get_latest_jpeg(self):
            return None

    monkeypatch.setattr("app.routes.main.get_camera_worker", lambda: StoppedWorker())
    res_stopped = client.get("/api/camera/frame")
    assert res_stopped.status_code == 503
    assert res_stopped.get_json()["available"] is False

    captured = {}

    class RunningWorker:
        def is_running(self):
            return True

        def get_latest_frame(self):
            return np.full((64, 64, 3), 90, dtype=np.uint8)

        def get_latest_jpeg(self):
            return jpeg_bytes

    class StubManager:
        def inspect(self, *args, **kwargs):
            captured.update(kwargs)
            return {
                "fabric_type": "woven",
                "fabric_confidence": 0.96,
                "pattern_type": "unknown",
                "pattern_confidence": 0.0,
                "anomaly_score": 0.15,
                "anomaly_map": np.zeros((64, 64), dtype=np.float32),
                "heatmap": np.zeros((64, 64, 3), dtype=np.uint8),
                "anomaly_class": "normal",
                "anomaly_confidence": 0.95,
                "top_predictions": [("normal", 0.95)],
                "anomaly_route": "winclip_woven_k3",
                "proto_crop_bgr": None,
            }

    monkeypatch.setattr("app.routes.main.get_camera_worker", lambda: RunningWorker())
    monkeypatch.setattr("app.routes.main.get_model_manager", lambda: StubManager())

    res_frame = client.get("/api/camera/frame")
    assert res_frame.status_code == 200
    assert res_frame.mimetype == "image/jpeg"
    assert res_frame.data == jpeg_bytes

    res_latest = client.post(
        "/api/inspect_latest",
        data={
            "roll_id": "ROLL-WC",
            "pattern_mode": "unknown",
            "support_shots": "3",
            "support_images": [
                (io.BytesIO(jpeg_bytes), "s1.jpg"),
                (io.BytesIO(jpeg_bytes), "s2.jpg"),
                (io.BytesIO(jpeg_bytes), "s3.jpg"),
            ],
        },
        content_type="multipart/form-data",
    )
    assert res_latest.status_code == 200
    payload = res_latest.get_json()
    assert payload["pattern_type"] == "unknown"
    assert payload["anomaly_route"] == "winclip_woven_k3"
    assert captured.get("pattern_mode") == "unknown"
    assert captured.get("winclip_shots") == 3
    assert len(captured.get("winclip_support") or []) == 3
