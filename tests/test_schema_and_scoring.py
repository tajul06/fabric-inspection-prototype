import sqlite3

import numpy as np
from sqlalchemy import inspect

from app import create_app, migrate_sqlite_schema
from app.models import InspectionRecord, db
from app.utils import compute_four_point_score, normalize_decision_label


def test_compute_four_point_score_uses_pass_hold_reject_and_profile_thresholds():
    amap = np.zeros((100, 100), dtype=np.float32)
    amap[10:15, 10:15] = 0.80  # area_ratio = 0.0025 -> 2 pts

    pts, decision, defects = compute_four_point_score(amap, mask_threshold=0.60, min_component_area=0.001)
    assert pts == 2
    assert decision == "HOLD"
    assert len(defects) == 1

    pts_filtered, dec_filtered, defects_filtered = compute_four_point_score(
        amap, mask_threshold=0.60, min_component_area=0.01
    )
    assert pts_filtered == 0
    assert dec_filtered == "PASS"
    assert defects_filtered == []


def test_compute_four_point_score_decision_boundaries():
    # 0 points -> PASS
    amap_pass = np.zeros((100, 100), dtype=np.float32)
    pts_p, dec_p, _ = compute_four_point_score(amap_pass)
    assert pts_p == 0
    assert dec_p == "PASS"

    # Single moderate defect -> 2 pts (1 <= total_points <= 3) -> HOLD
    amap_hold = np.zeros((100, 100), dtype=np.float32)
    amap_hold[10:15, 10:15] = 0.90
    pts_h, dec_h, _ = compute_four_point_score(amap_hold)
    assert 1 <= pts_h <= 3
    assert dec_h == "HOLD"

    # Single 4-point critical defect -> 4 pts (total_points >= 4) -> REJECT
    amap_single_critical = np.zeros((100, 100), dtype=np.float32)
    amap_single_critical[10:30, 10:30] = 0.90  # area_ratio = 0.04 >= 0.015 -> 4 pts
    pts_c, dec_c, defs_c = compute_four_point_score(amap_single_critical)
    assert pts_c == 4
    assert len(defs_c) == 1
    assert dec_c == "REJECT"

    # Multiple critical defects -> > 4 pts -> REJECT
    amap_reject = np.zeros((100, 100), dtype=np.float32)
    amap_reject[5:25, 5:25] = 0.90
    amap_reject[35:55, 35:55] = 0.90
    amap_reject[65:85, 65:85] = 0.90
    pts_r, dec_r, _ = compute_four_point_score(amap_reject)
    assert pts_r >= 4
    assert dec_r == "REJECT"


def test_hysteresis_preserves_thin_bridge_and_ignores_weak_noise():
    # 1) Strong peak (0.80) connected to a thin 1-px bridge (0.42 >= weak_thresh 0.39)
    amap = np.zeros((100, 100), dtype=np.float32)
    amap[20:25, 20:25] = 0.80  # strong seed
    amap[22, 25:55] = 0.42     # thin linear bridge below 0.60 but above 0.39

    # Isolated weak noise (0.45) with NO strong seed
    amap[70:80, 70:80] = 0.45

    pts, decision, defects = compute_four_point_score(amap, mask_threshold=0.60)
    assert len(defects) == 1
    assert defects[0]["bbox"][2] >= 35  # width spans both seed (5) and bridge (30)
    assert pts >= 1
    assert decision in {"HOLD", "REJECT"}


def test_hysteresis_keeps_nearby_distinct_defects_separate():
    amap = np.zeros((100, 100), dtype=np.float32)
    amap[20:26, 20:26] = 0.85
    amap[20:26, 28:34] = 0.85  # separated by 2px zero gap (no dilation/closing merge)

    _, _, defects = compute_four_point_score(amap, mask_threshold=0.60)
    assert len(defects) == 2


def test_hysteresis_flood_guard_prevents_full_frame_merge():
    # Background sits at 0.38 (>= weak_thresh 0.3575 for thr=0.55) across >40% of frame,
    # with two distinct strong defects (>= 0.55). Flood guard must fall back to strong peaks.
    amap = np.zeros((100, 100), dtype=np.float32)
    amap[10:90, 10:70] = 0.38  # 48% weak background blob
    amap[15:25, 15:25] = 0.85  # strong defect 1
    amap[65:75, 45:55] = 0.85  # strong defect 2

    _, _, defects = compute_four_point_score(amap, mask_threshold=0.55)
    assert len(defects) == 2
    for d in defects:
        assert d["bbox"][2] <= 12
        assert d["bbox"][3] <= 12




def test_normalize_decision_label_maps_legacy_accept():
    assert normalize_decision_label("Accept") == "PASS"
    assert normalize_decision_label("Hold") == "HOLD"
    assert normalize_decision_label("Reject") == "REJECT"
    assert normalize_decision_label("PASS") == "PASS"
    assert normalize_decision_label("pass") == "PASS"


def test_sqlite_migration_adds_roll_columns(tmp_path):
    class TempCfg:
        SECRET_KEY = "test"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'legacy.db'}"
        SQLALCHEMY_TRACK_MODIFICATIONS = False
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODEL_DIR = tmp_path / "models"

    app = create_app(TempCfg)
    with app.app_context():
        cols = {c["name"] for c in inspect(db.engine).get_columns("inspection_records")}
        assert {"roll_id", "order_id", "profile_id", "four_point_penalty"}.issubset(cols)


def test_sqlite_migration_preserves_legacy_rows_and_is_idempotent(tmp_path):
    db_path = tmp_path / "existing_legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE inspection_records (
            id INTEGER PRIMARY KEY,
            created_at DATETIME NOT NULL,
            source_filename VARCHAR(255) NOT NULL,
            result_id VARCHAR(64) NOT NULL UNIQUE,
            fabric_type VARCHAR(32) NOT NULL,
            fabric_confidence FLOAT NOT NULL,
            anomaly_score FLOAT NOT NULL,
            anomaly_class VARCHAR(64),
            anomaly_confidence FLOAT NOT NULL,
            four_point_score INTEGER NOT NULL,
            decision VARCHAR(16) NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO inspection_records (
            created_at, source_filename, result_id, fabric_type,
            fabric_confidence, anomaly_score, anomaly_class,
            anomaly_confidence, four_point_score, decision
        ) VALUES (
            '2026-01-01 00:00:00', 'legacy.png', '0123456789abcdef0123456789abcdef',
            'woven', 0.95, 0.10, 'normal', 0.90, 2, 'Accept'
        )
        """
    )
    conn.commit()
    conn.close()

    class LegacyCfg:
        SECRET_KEY = "test"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_path}"
        SQLALCHEMY_TRACK_MODIFICATIONS = False
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODEL_DIR = tmp_path / "models"

    app = create_app(LegacyCfg)
    with app.app_context():
        # Calling migrate_sqlite_schema again should be a no-op
        migrate_sqlite_schema(db.engine)

        cols = {c["name"] for c in inspect(db.engine).get_columns("inspection_records")}
        assert {"roll_id", "order_id", "profile_id", "four_point_penalty"}.issubset(cols)

        indexes = {idx["name"] for idx in inspect(db.engine).get_indexes("inspection_records")}
        assert "ix_inspection_records_roll_id" in indexes

        row = InspectionRecord.query.filter_by(result_id="0123456789abcdef0123456789abcdef").first()
        assert row is not None
        assert row.source_filename == "legacy.png"
        assert row.decision == "Accept"
        assert row.four_point_penalty == 0
        assert row.roll_id is None
        assert row.order_id is None
        assert row.profile_id is None
