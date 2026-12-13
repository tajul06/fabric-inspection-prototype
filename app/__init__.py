from pathlib import Path

from flask import Flask
from sqlalchemy import text
from sqlalchemy.engine import Engine

from .config import Config, configure_offline_cache_env, get_bundle_dir
from .models import db
from .routes import register_blueprints


def migrate_sqlite_schema(engine: Engine) -> None:
    """Apply idempotent SQLite column additions to preserve existing data."""
    if engine.dialect.name != "sqlite":
        return

    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(inspection_records)")).fetchall()
        if not rows:
            return

        existing_cols = {row[1] for row in rows}
        column_alters = {
            "roll_id": "ALTER TABLE inspection_records ADD COLUMN roll_id VARCHAR(64)",
            "order_id": "ALTER TABLE inspection_records ADD COLUMN order_id VARCHAR(64)",
            "profile_id": (
                "ALTER TABLE inspection_records "
                "ADD COLUMN profile_id INTEGER REFERENCES fabric_profiles(id)"
            ),
            "four_point_penalty": (
                "ALTER TABLE inspection_records "
                "ADD COLUMN four_point_penalty INTEGER NOT NULL DEFAULT 0"
            ),
        }
        for col_name, alter_sql in column_alters.items():
            if col_name not in existing_cols:
                conn.execute(text(alter_sql))

        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_inspection_records_roll_id "
                "ON inspection_records (roll_id)"
            )
        )


def create_app(config_class: type[Config] = Config) -> Flask:
    bundle_app_dir = get_bundle_dir() / "app"
    app = Flask(
        __name__,
        template_folder=str(bundle_app_dir / "templates"),
        static_folder=str(bundle_app_dir / "static"),
    )
    app.config.from_object(config_class)

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["PROCESSED_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["MODEL_DIR"]).mkdir(parents=True, exist_ok=True)
    if app.config.get("DATA_DIR"):
        Path(app.config["DATA_DIR"]).mkdir(parents=True, exist_ok=True)
    cache_dir = app.config.get("CACHE_DIR") or (Path(app.config["MODEL_DIR"]) / "cache")
    configure_offline_cache_env(cache_dir)

    db.init_app(app)
    register_blueprints(app)

    with app.app_context():
        db.create_all()
        migrate_sqlite_schema(db.engine)

    return app
