"""Alembic migration environment for MoodMentor / EquiMind.

Reads DATABASE_URL from the environment (or Streamlit secrets) at runtime so
credentials never appear in source control.  Supports both online (connected)
and offline (SQL-script-only) migration modes.
"""

from __future__ import annotations

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# ---------------------------------------------------------------------------
# Make the project root importable so we can reference wellness_api models.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Import Base (which has the full metadata) and all models so they are
# registered against it before autogenerate runs.
import wellness_api.models  # noqa: F401  — registers mapped classes
from wellness_api.database import Base

# ---------------------------------------------------------------------------
# Alembic Config object (gives access to alembic.ini values).
# ---------------------------------------------------------------------------
config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


# ---------------------------------------------------------------------------
# Resolve the database URL at runtime from env / Streamlit secrets.
# ---------------------------------------------------------------------------

def _get_database_url() -> str:
    """Return the configured DATABASE_URL, normalising the scheme for psycopg3."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        # Attempt Streamlit secrets (CI/local dev may not have Streamlit installed)
        try:
            import streamlit as st
            url = str(st.secrets.get("DATABASE_URL", "")).strip()
        except Exception:
            pass
    if not url:
        # Fall back to local SQLite for local migration development only.
        db_path = Path(__file__).resolve().parents[1] / "moodmentor.db"
        return f"sqlite:///{db_path}"
    # Normalise postgres:// → postgresql+psycopg://
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://") and "+psycopg" not in url:
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def run_migrations_offline() -> None:
    """Emit raw SQL migration scripts without a live database connection.

    Useful for reviewing changes before applying them, or for environments
    where the database is not directly reachable from the migration host.
    """
    url = _get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Apply migrations against a live database connection."""
    url = _get_database_url()
    # Override the ini-file URL with the runtime value.
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = url

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,  # Use NullPool for migrations — no connection reuse.
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

