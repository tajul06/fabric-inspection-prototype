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
    assert decision == "PASS"
    assert len(defects) == 1

    pts_filtered, dec_filtered, defects_filtered = compute_four_point_score(
        amap, mask_threshold=0.60, min_component_area=0.01
    )
    assert pts_filtered == 0
    assert dec_filtered == "PASS"
    assert defects_filtered == []


def test_compute_four_point_score_decision_boundaries():
    # Create 3 separate critical defects -> 3 * 4 = 12 pts -> REJECT
    amap_reject = np.zeros((100, 100), dtype=np.float32)
    amap_reject[5:25, 5:25] = 0.90
    amap_reject[35:55, 35:55] = 0.90
    amap_reject[65:85, 65:85] = 0.90
    pts_r, dec_r, _ = compute_four_point_score(amap_reject)
    assert pts_r > 8
    assert dec_r == "REJECT"

    # Create 3 separate moderate defects -> 3 * 2 = 6 pts -> HOLD
    amap_hold = np.zeros((100, 100), dtype=np.float32)
    amap_hold[5:10, 5:10] = 0.90
    amap_hold[35:40, 35:40] = 0.90
    amap_hold[65:70, 65:70] = 0.90
    pts_h, dec_h, _ = compute_four_point_score(amap_hold)
    assert 5 <= pts_h <= 8
    assert dec_h == "HOLD"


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
