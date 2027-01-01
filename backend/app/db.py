from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.domain import infer_solution_method, logic_fingerprint
from app.models import Base

settings = get_settings()
LOGIC_FINGERPRINT_VERSION = "asked-target-v2"


def normalize_database_url(database_url: str) -> URL:
    url = make_url(database_url)
    if url.drivername in {"postgres", "postgresql"}:
        return url.set(drivername="postgresql+psycopg")
    return url


def _migrate_logic_fingerprints(connection) -> None:
    marker_key = "logic_fingerprint_version"
    version = connection.execute(
        text("SELECT value ->> 'version' FROM application_settings WHERE key = :key"),
        {"key": marker_key},
    ).scalar_one_or_none()
    if version != LOGIC_FINGERPRINT_VERSION:
        rows = connection.execute(
            text("SELECT id, topic, subtopic, stem FROM questions")
        ).mappings()
        updates = [
            {
                "id": row["id"],
                "fingerprint": logic_fingerprint(
                    {"topic": row["topic"], "subtopic": row["subtopic"]},
                    infer_solution_method(row["stem"]),
                    row["stem"],
                ),
            }
            for row in rows
        ]
        if updates:
            connection.execute(
                text("UPDATE questions SET logic_fingerprint = :fingerprint WHERE id = :id"),
                updates,
            )
        connection.execute(
            text(
                "INSERT INTO application_settings (key, value) "
                "VALUES (:key, CAST(:value AS jsonb)) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"
            ),
            {"key": marker_key, "value": '{"version":"asked-target-v2"}'},
        )


engine = create_engine(
    normalize_database_url(settings.database_url),
    pool_pre_ping=True,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=settings.db_pool_timeout,
    pool_recycle=settings.db_pool_recycle_seconds,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def initialize_database() -> None:
    with engine.begin() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(7272027)"))
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=connection)
        connection.execute(text(
            "ALTER TABLE generation_jobs "
            "ADD COLUMN IF NOT EXISTS completed_question_ids JSONB NOT NULL DEFAULT '[]'::jsonb"
        ))
        connection.execute(text(
            "ALTER TABLE generation_jobs "
            "ADD COLUMN IF NOT EXISTS generation_totals JSONB NOT NULL DEFAULT '{}'::jsonb"
        ))
        connection.execute(text("ALTER TABLE exam_profiles ALTER COLUMN version TYPE VARCHAR(64)"))
        _migrate_logic_fingerprints(connection)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
