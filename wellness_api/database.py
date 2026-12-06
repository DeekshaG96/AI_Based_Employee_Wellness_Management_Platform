"""Database engine and session lifecycle for the MoodMentor API."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Generator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

try:
    from dotenv import load_dotenv

    _project_root = Path(__file__).resolve().parents[1]
    # Neon CLI writes project credentials to .env.local; keep .env as a fallback.
    # Existing process environment variables still take precedence.
    for _env_name in (".env.local", ".env"):
        _env_file = _project_root / _env_name
        if _env_file.is_file():
            load_dotenv(_env_file)
except ImportError:
    pass

from sqlalchemy import create_engine, text
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as SATimeoutError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

_T = TypeVar("_T")
_TRANSIENT_ERRORS = (OperationalError, InterfaceError, SATimeoutError)
_CREDENTIAL_URL_RE = re.compile(r"([a-zA-Z0-9+.-]+://)([^:@/\s]+):([^@/\s]+)@")

_db_lock = threading.Lock()
_db_status: dict[str, Any] = {
    "backend": "unknown",
    "provider": "unknown",
    "status": "unknown",
    "healthy": False,
    "fallback_active": False,
    "warning": None,
    "last_successful_health_check": None,
    "last_health_check_ms": None,
    "last_error": None,
    "pool": {},
}


def _redact_url_error(exc: Exception | str) -> str:
    """Scrub embedded credentials from database exception strings before logging or exposing."""
    raw = str(exc or "Database connection error")
    scrubbed = _CREDENTIAL_URL_RE.sub(r"\1[redacted]@", raw)
    return scrubbed[:280]


def _infer_provider(url: str) -> str:
    """Return a non-sensitive provider label inferred from the configured SQLAlchemy URL."""
    lower = (url or "").lower()
    if lower.startswith("sqlite"):
        return "SQLite (Local)"
    if "neon.tech" in lower:
        return "PostgreSQL (Neon)"
    if "render.com" in lower or "dpg-" in lower:
        return "PostgreSQL (Render)"
    if "supabase" in lower:
        return "PostgreSQL (Supabase)"
    return "PostgreSQL"


def _pool_metadata(url: str) -> dict[str, Any]:
    if url.startswith("sqlite"):
        return {"pool_pre_ping": True, "mode": "sqlite"}
    return {
        "pool_pre_ping": True,
        "pool_size": int(os.getenv("DB_POOL_SIZE", "5")),
        "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "10")),
        "pool_recycle_seconds": int(os.getenv("DB_POOL_RECYCLE_SECONDS", "300")),
        "pool_timeout_seconds": int(os.getenv("DB_POOL_TIMEOUT_SECONDS", "5")),
        "connect_timeout_seconds": int(os.getenv("DB_CONNECT_TIMEOUT_SECONDS", "5")),
    }


def _is_test_runtime() -> bool:
    """Return True when running inside automated tests."""
    return bool(os.getenv("PYTEST_CURRENT_TEST") or "pytest" in sys.modules or os.getenv("TESTING") == "1")


def is_production_runtime() -> bool:
    """Return True when running in a deployed production environment."""
    if _is_test_runtime():
        return False
    if os.getenv("RENDER"):
        return True
    for key in ("EQUIMIND_ENV", "ENVIRONMENT", "APP_ENV"):
        if os.getenv(key, "").strip().lower() == "production":
            return True
    return False


def get_database_status() -> dict[str, Any]:
    """Return current storage backend, connection pool spec, and health status without credentials."""
    with _db_lock:
        snapshot = dict(_db_status)
        if isinstance(snapshot.get("pool"), dict):
            snapshot["pool"] = dict(snapshot["pool"])
        return snapshot


class Base(DeclarativeBase):
    """Base class for persisted entities."""


def _configured_secret_database_url() -> str | None:
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url.strip()
    if _is_test_runtime():
        return None
    try:
        import streamlit as st

        secret_url = st.secrets.get("DATABASE_URL")
        if secret_url:
            return str(secret_url).strip()
    except Exception:
        pass
    return None


def _normalize_database_url(url: str) -> str:
    # Supply psycopg 3 driver cleanly while preserving sslmode/query parameters.
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def _database_url() -> str:
    if _is_test_runtime():
        db_path = Path(__file__).resolve().parents[1] / "test_moodmentor.db"
        return f"sqlite:///{db_path}"
    url = _configured_secret_database_url()
    if not url:
        if is_production_runtime():
            raise RuntimeError(
                "DATABASE_URL is not configured in production. "
                "Set DATABASE_URL as an environment variable or Streamlit secret. "
                "Refusing to start with SQLite in a production environment."
            )
        db_path = Path(__file__).resolve().parents[1] / "moodmentor.db"
        return f"sqlite:///{db_path}"
    return _normalize_database_url(url)


def _make_engine(url: str):
    norm_url = _normalize_database_url(url)
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if norm_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        meta = _pool_metadata(norm_url)
        kwargs.update(
            {
                "pool_size": meta["pool_size"],
                "max_overflow": meta["max_overflow"],
                "pool_recycle": meta["pool_recycle_seconds"],
                "pool_timeout": meta["pool_timeout_seconds"],
                "connect_args": {"connect_timeout": meta["connect_timeout_seconds"]},
            }
        )
    return create_engine(norm_url, **kwargs)


def _run_with_db_retry(
    operation: Callable[[], _T],
    attempts: int | None = None,
    delay_seconds: float | None = None,
) -> _T:
    """Retry transient database connectivity errors using bounded linear backoff."""
    default_attempts = 2 if _is_test_runtime() else 3
    default_delay = 0.01 if _is_test_runtime() else 0.25
    max_attempts = max(1, attempts if attempts is not None else int(os.getenv("DB_RETRY_ATTEMPTS", str(default_attempts))))
    base_delay = max(0.0, delay_seconds if delay_seconds is not None else float(os.getenv("DB_RETRY_DELAY_SECONDS", str(default_delay))))

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except _TRANSIENT_ERRORS as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            time.sleep(base_delay * attempt)
    assert last_exc is not None
    raise last_exc


_initial_url = _database_url()
engine = _make_engine(_initial_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
with _db_lock:
    _db_status["backend"] = "sqlite" if _initial_url.startswith("sqlite") else "postgresql"
    _db_status["provider"] = _infer_provider(_initial_url)
    _db_status["pool"] = _pool_metadata(_initial_url)


def configure_database(url: str) -> None:
    """Replace the configured engine; used by tests and local SQLite demos."""
    global engine, SessionLocal
    norm_url = _normalize_database_url(url)
    old_engine = engine
    engine = _make_engine(norm_url)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    old_engine.dispose()
    with _db_lock:
        _db_status["backend"] = "sqlite" if norm_url.startswith("sqlite") else "postgresql"
        _db_status["provider"] = _infer_provider(norm_url)
        _db_status["status"] = "Configured"
        _db_status["healthy"] = False
        _db_status["fallback_active"] = False
        _db_status["warning"] = None
        _db_status["last_error"] = None
        _db_status["pool"] = _pool_metadata(norm_url)


def check_database_health() -> tuple[bool, dict[str, Any]]:
    """Run a live SELECT 1 check with transient retry and update sanitized telemetry."""
    t0 = time.perf_counter()
    try:
        def _ping() -> None:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

        _run_with_db_retry(_ping)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        now_iso = datetime.now(timezone.utc).isoformat()
        with _db_lock:
            _db_status["backend"] = engine.dialect.name
            _db_status["healthy"] = True
            _db_status["status"] = "Fallback (SQLite)" if _db_status.get("fallback_active") else "Connected"
            _db_status["last_successful_health_check"] = now_iso
            _db_status["last_health_check_ms"] = elapsed_ms
            _db_status["last_error"] = None
        return True, get_database_status()
    except Exception as exc:
        scrubbed = _redact_url_error(exc)
        with _db_lock:
            _db_status["healthy"] = False
            _db_status["status"] = "Unavailable"
            _db_status["last_error"] = scrubbed
            if is_production_runtime() and _configured_secret_database_url():
                _db_status["backend"] = "unavailable"
        return False, get_database_status()


def create_tables() -> None:
    from . import models  # noqa: F401 - register mapped entities

    logger = logging.getLogger(__name__)
    configured_url = _configured_secret_database_url()

    try:
        t0 = time.perf_counter()

        def _init_schema() -> None:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            Base.metadata.create_all(bind=engine)

        _run_with_db_retry(_init_schema)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with _db_lock:
            _db_status["backend"] = engine.dialect.name
            _db_status["healthy"] = True
            _db_status["status"] = "Connected"
            _db_status["fallback_active"] = False
            _db_status["warning"] = None
            _db_status["last_successful_health_check"] = datetime.now(timezone.utc).isoformat()
            _db_status["last_health_check_ms"] = elapsed_ms
            _db_status["last_error"] = None
    except Exception as exc:
        scrubbed = _redact_url_error(exc)
        if configured_url and is_production_runtime():
            with _db_lock:
                _db_status["backend"] = "unavailable"
                _db_status["healthy"] = False
                _db_status["status"] = "Unavailable"
                _db_status["fallback_active"] = False
                _db_status["last_error"] = scrubbed
                _db_status["warning"] = "Configured production database is unreachable; refusing SQLite fallback."
            logger.error("Production database is unreachable (%s); refusing silent SQLite fallback.", scrubbed)
            raise
        logger.warning("Configured database is unreachable (%s); falling back to local SQLite.", scrubbed)
        db_path = Path(__file__).resolve().parents[1] / "moodmentor.db"
        configure_database(f"sqlite:///{db_path}")
        Base.metadata.create_all(bind=engine)
        with _db_lock:
            _db_status["backend"] = "sqlite"
            _db_status["provider"] = "SQLite (Local)"
            _db_status["healthy"] = True
            _db_status["status"] = "Fallback (SQLite)" if configured_url else "Connected"
            _db_status["fallback_active"] = bool(configured_url)
            _db_status["last_successful_health_check"] = datetime.now(timezone.utc).isoformat()
            _db_status["last_error"] = scrubbed if configured_url else None
            _db_status["warning"] = (
                "Primary DATABASE_URL unreachable; using local SQLite fallback for development."
                if configured_url
                else None
            )

    # NOTE: Schema changes are now managed by Alembic migrations in /migrations/.
    # The ad-hoc ALTER TABLE DDL that was here has been migrated to
    # migrations/versions/20261126_0001_initial_schema.py.
    # To apply pending migrations: `alembic upgrade head`
    # To add a new migration:      `alembic revision --autogenerate -m "describe change"`
    logger.info(
        "create_tables(): Base.metadata.create_all() used for SQLite (dev/test). "
        "In production, run 'alembic upgrade head' before starting the API."
    )


def get_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
