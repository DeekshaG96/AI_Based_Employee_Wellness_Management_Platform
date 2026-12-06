"""Initial schema — users, auth_sessions, mood_logs, recommendations,
journal_entries, audit_trails, report_records, user_feedback, api_logs.

Revision ID: 0001_initial_schema
Revises: (none)
Create Date: 2026-11-26 00:00:00.000000 UTC

This migration reflects the schema that was previously created by
Base.metadata.create_all() plus the ad-hoc ALTER TABLE statements in
wellness_api/database.py.  Future schema changes must be made through
Alembic revisions rather than raw DDL.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # --- users -----------------------------------------------------------
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("email", sa.String(320), unique=True, nullable=False),
        sa.Column("password_hash", sa.String(256), nullable=False),
        sa.Column("role", sa.String(32), nullable=False, server_default="employee"),
        sa.Column("profile_details", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    # --- auth_sessions ---------------------------------------------------
    op.create_table(
        "auth_sessions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(64), unique=True, nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"])
    op.create_index("ix_auth_sessions_token_hash", "auth_sessions", ["token_hash"], unique=True)

    # --- mood_logs -------------------------------------------------------
    op.create_table(
        "mood_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_type", sa.String(32), nullable=False, server_default="text"),
        sa.Column("source_name", sa.String(255), nullable=False, server_default=""),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("cleaned_text", sa.Text(), nullable=True),
        sa.Column("processed_text", sa.Text(), nullable=True),
        sa.Column("vader_input_text", sa.Text(), nullable=True),
        sa.Column("tokens", sa.JSON(), nullable=True),
        sa.Column("counts", sa.JSON(), nullable=True),
        sa.Column("sentiment_label", sa.String(32), nullable=True),
        sa.Column("neg_score", sa.Float(), nullable=True),
        sa.Column("neu_score", sa.Float(), nullable=True),
        sa.Column("pos_score", sa.Float(), nullable=True),
        sa.Column("compound_score", sa.Float(), nullable=True),
        sa.Column("dominant_emotion", sa.String(64), nullable=True),
        sa.Column("emotion_method", sa.String(64), nullable=True),
        sa.Column("emotion_scores", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_mood_logs_user_id", "mood_logs", ["user_id"])
    op.create_index("ix_mood_logs_created_at", "mood_logs", ["created_at"])

    # --- recommendations -------------------------------------------------
    op.create_table(
        "recommendations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
        sa.Column("mood_log_id", sa.Integer(), sa.ForeignKey("mood_logs.id", ondelete="CASCADE"), nullable=True),
        sa.Column("title", sa.String(180), nullable=False, server_default="Well-Being Recommendation"),
        sa.Column("category", sa.String(100), nullable=False, server_default="Well-Being"),
        sa.Column("urgency", sa.String(32), nullable=False, server_default="Low"),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("action_items", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("action_paths", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("is_crisis", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("report_data", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_recommendations_user_id", "recommendations", ["user_id"])

    # --- journal_entries -------------------------------------------------
    op.create_table(
        "journal_entries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("journal_text", sa.Text(), nullable=False),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_journal_entries_user_id", "journal_entries", ["user_id"])

    # --- audit_trails ----------------------------------------------------
    op.create_table(
        "audit_trails",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("username", sa.String(120), nullable=True),
        sa.Column("action", sa.String(64), nullable=False, server_default="JOURNAL_ANALYSIS"),
        sa.Column("journal_id", sa.Integer(), sa.ForeignKey("journal_entries.id", ondelete="SET NULL"), nullable=True),
        sa.Column("recommendation", sa.Text(), nullable=True),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_audit_trails_user_id", "audit_trails", ["user_id"])
    op.create_index("ix_audit_trails_timestamp", "audit_trails", ["timestamp"])

    # --- report_records --------------------------------------------------
    op.create_table(
        "report_records",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
        sa.Column("username", sa.String(120), nullable=True),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("report_data", sa.JSON(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_report_records_user_id", "report_records", ["user_id"])

    # --- user_feedback ---------------------------------------------------
    op.create_table(
        "user_feedback",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("recommendation_id", sa.Integer(), sa.ForeignKey("recommendations.id", ondelete="SET NULL"), nullable=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
        sa.Column("report_data", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("accepted_or_rejected", sa.String(32), nullable=False, server_default="accepted"),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_user_feedback_user_id", "user_feedback", ["user_id"])

    # --- api_logs --------------------------------------------------------
    op.create_table(
        "api_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("method", sa.String(8), nullable=False),
        sa.Column("endpoint", sa.String(180), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_api_logs_endpoint", "api_logs", ["endpoint"])
    op.create_index("ix_api_logs_created_at", "api_logs", ["created_at"])


def downgrade() -> None:
    op.drop_table("api_logs")
    op.drop_table("user_feedback")
    op.drop_table("report_records")
    op.drop_table("audit_trails")
    op.drop_table("journal_entries")
    op.drop_table("recommendations")
    op.drop_table("mood_logs")
    op.drop_table("auth_sessions")
    op.drop_table("users")

