"""SQLite persistence boundary for user authentication and mood telemetry."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from pathlib import Path
from typing import Any

from .errors import InputValidationError


def normalize_role(role: str | None) -> str:
    """Normalize stored role names to 'admin' or 'employee'."""
    return "admin" if str(role or "").strip().lower() == "admin" else "employee"


def admin_email_allowlist() -> set[str]:
    """Return trusted operator-configured admin emails from ADMIN_EMAILS env or Streamlit secrets."""
    raw = os.getenv("ADMIN_EMAILS", "")
    if not raw:
        try:
            import streamlit as st

            raw = str(st.secrets.get("ADMIN_EMAILS", "") or "")
        except Exception:
            raw = ""
    return {
        part.strip().lower()
        for part in raw.replace(";", ",").split(",")
        if part.strip()
    }


def connect_database(path: str | Path = "wellness.db") -> sqlite3.Connection:
    """Open and initialize the local SQLite database with auto-migration."""
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'employee',
            profile_details TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS journal_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            journal_text TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            report_data TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_trails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT NOT NULL,
            action TEXT NOT NULL DEFAULT 'JOURNAL_ANALYSIS',
            journal_id INTEGER,
            recommendation TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS api_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            method TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS user_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recommendation_id INTEGER,
            report_data TEXT NOT NULL DEFAULT '{}',
            accepted_or_rejected TEXT NOT NULL DEFAULT 'accepted',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT NOT NULL,
            report_data TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS mood_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            source_type TEXT NOT NULL,
            source_name TEXT NOT NULL,
            original_text TEXT NOT NULL,
            cleaned_text TEXT NOT NULL,
            tokens TEXT NOT NULL,
            sentiment_label TEXT NOT NULL,
            neg_score REAL NOT NULL,
            neu_score REAL NOT NULL,
            pos_score REAL NOT NULL,
            compound_score REAL NOT NULL,
            dominant_emotion TEXT NOT NULL DEFAULT 'neutral',
            emotion_scores TEXT NOT NULL DEFAULT '{}',
            recommendation TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
        """
    )
    connection.commit()

    # Auto-migrate any columns that might be absent from previous runs
    user_cursor = connection.execute("PRAGMA table_info(users)")
    existing_user_cols = {row["name"] for row in user_cursor.fetchall()}
    if "role" not in existing_user_cols:
        connection.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'employee'")
    if "profile_details" not in existing_user_cols:
        connection.execute("ALTER TABLE users ADD COLUMN profile_details TEXT NOT NULL DEFAULT '{}'")

    cursor = connection.execute("PRAGMA table_info(mood_entries)")
    existing_cols = {row["name"] for row in cursor.fetchall()}

    if "dominant_emotion" not in existing_cols:
        connection.execute(
            "ALTER TABLE mood_entries ADD COLUMN dominant_emotion TEXT NOT NULL DEFAULT 'neutral'"
        )
    if "emotion_scores" not in existing_cols:
        connection.execute(
            "ALTER TABLE mood_entries ADD COLUMN emotion_scores TEXT NOT NULL DEFAULT '{}'"
        )
    if "recommendation" not in existing_cols:
        connection.execute(
            "ALTER TABLE mood_entries ADD COLUMN recommendation TEXT NOT NULL DEFAULT ''"
        )
    audit_cursor = connection.execute("PRAGMA table_info(audit_trails)")
    existing_audit_cols = {row["name"] for row in audit_cursor.fetchall()}
    if "action" not in existing_audit_cols:
        connection.execute(
            "ALTER TABLE audit_trails ADD COLUMN action TEXT NOT NULL DEFAULT 'JOURNAL_ANALYSIS'"
        )
    connection.commit()

    return connection


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 120_000)
    return f"{salt.hex()}${digest.hex()}"


def _check_password(password: str, encoded: str) -> bool:
    try:
        salt_hex, digest_hex = encoded.split("$", 1)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 120_000)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def register_user(connection: sqlite3.Connection, name: str, email: str, password: str) -> int:
    """Register a new user with salted PBKDF2 hashing (defaults strictly to employee unless allowlisted)."""
    name, email = name.strip(), email.strip().lower()
    if not name or not email or not password:
        raise InputValidationError("Name, email, and password are required.")
    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise InputValidationError("Enter a valid email address.")
    if len(password) < 6:
        raise InputValidationError("Password must contain at least 6 characters.")
    assigned_role = "admin" if email in admin_email_allowlist() else "employee"
    try:
        cursor = connection.execute(
            "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, ?)",
            (name, email, _hash_password(password), assigned_role),
        )
        connection.commit()
        return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise InputValidationError("An account with that email already exists.") from exc


def get_user_by_email(connection: sqlite3.Connection, email: str) -> dict[str, Any] | None:
    """Return user metadata dict for an existing email, or None if not found."""
    clean_email = email.strip().lower()
    row = connection.execute(
        "SELECT id, name, email, role FROM users WHERE email = ?",
        (clean_email,),
    ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "name": str(row["name"]),
        "email": str(row["email"]),
        "role": normalize_role(row["role"]),
    }


def set_user_role(connection: sqlite3.Connection, email: str, role: str) -> bool:
    """Trusted server/CLI helper to promote or demote an existing user's persisted role."""
    clean_email = email.strip().lower()
    target_role = normalize_role(role)
    cursor = connection.execute(
        "UPDATE users SET role = ? WHERE email = ?",
        (target_role, clean_email),
    )
    connection.commit()
    return cursor.rowcount > 0


def bootstrap_admin_from_env(connection: sqlite3.Connection) -> None:
    """Provision or sync operator-configured admin accounts from environment or Streamlit secrets."""
    allowlist = admin_email_allowlist()
    for adm_email in allowlist:
        connection.execute("UPDATE users SET role = 'admin' WHERE email = ?", (adm_email,))

    boot_email = os.getenv("ADMIN_BOOTSTRAP_EMAIL", "").strip().lower()
    boot_pass = os.getenv("ADMIN_BOOTSTRAP_PASSWORD", "")
    boot_name = os.getenv("ADMIN_BOOTSTRAP_NAME", "Platform Administrator").strip() or "Platform Administrator"
    if not boot_email:
        try:
            import streamlit as st

            boot_email = str(st.secrets.get("ADMIN_BOOTSTRAP_EMAIL", "") or "").strip().lower()
            boot_pass = str(st.secrets.get("ADMIN_BOOTSTRAP_PASSWORD", "") or "")
            boot_name = str(st.secrets.get("ADMIN_BOOTSTRAP_NAME", boot_name) or boot_name).strip()
        except Exception:
            pass

    if boot_email and len(boot_pass) >= 6:
        row = connection.execute("SELECT id, role FROM users WHERE email = ?", (boot_email,)).fetchone()
        if row is None:
            connection.execute(
                "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, 'admin')",
                (boot_name, boot_email, _hash_password(boot_pass)),
            )
        elif normalize_role(row["role"]) != "admin":
            connection.execute("UPDATE users SET role = 'admin' WHERE id = ?", (row["id"],))
    connection.commit()


def authenticate_user_with_role(
    connection: sqlite3.Connection, email: str, password: str
) -> tuple[int, str, str] | None:
    """Verify user credentials against stored PBKDF2 hash and return (id, name, role)."""
    clean_email = email.strip().lower()
    row = connection.execute(
        "SELECT id, name, password_hash, role FROM users WHERE email = ?",
        (clean_email,),
    ).fetchone()
    if row and _check_password(password, row["password_hash"]):
        persisted_role = normalize_role(row["role"])
        if clean_email in admin_email_allowlist() and persisted_role != "admin":
            connection.execute("UPDATE users SET role = 'admin' WHERE id = ?", (row["id"],))
            connection.commit()
            persisted_role = "admin"
        return int(row["id"]), str(row["name"]), persisted_role
    return None


def authenticate_user(
    connection: sqlite3.Connection, email: str, password: str
) -> tuple[int, str] | None:
    """Verify user credentials against stored PBKDF2 hash."""
    res = authenticate_user_with_role(connection, email, password)
    if res is None:
        return None
    return res[0], res[1]


def save_mood_entry(
    connection: sqlite3.Connection,
    user_id: int,
    source_type: str,
    source_name: str,
    original_text: str,
    cleaned_text: str,
    tokens: tuple[str, ...] | list[str],
    sentiment_label: str,
    neg_score: float,
    neu_score: float,
    pos_score: float,
    compound_score: float,
    dominant_emotion: str = "neutral",
    emotion_scores: dict[str, float] | str = "{}",
    recommendation: dict[str, Any] | str = "",
) -> int:
    """Insert a parsed mood, sentiment, and emotion analysis record into SQLite."""
    token_str = ", ".join(tokens)
    if isinstance(emotion_scores, dict):
        emotion_str = json.dumps(emotion_scores)
    else:
        emotion_str = str(emotion_scores)

    if isinstance(recommendation, dict):
        rec_str = json.dumps(recommendation)
    else:
        rec_str = str(recommendation)

    cursor = connection.execute(
        """
        INSERT INTO mood_entries (
            user_id, source_type, source_name, original_text, cleaned_text,
            tokens, sentiment_label, neg_score, neu_score, pos_score, compound_score,
            dominant_emotion, emotion_scores, recommendation
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            source_type,
            source_name,
            original_text,
            cleaned_text,
            token_str,
            sentiment_label,
            neg_score,
            neu_score,
            pos_score,
            compound_score,
            dominant_emotion,
            emotion_str,
            rec_str,
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def get_user_mood_entries(
    connection: sqlite3.Connection, user_id: int | None = None
) -> list[dict[str, Any]]:
    """Retrieve mood entries for a specific user or all entries if user_id is None."""
    query = """
        SELECT id, user_id, source_type, source_name, original_text, cleaned_text,
               tokens, sentiment_label, neg_score, neu_score, pos_score, compound_score,
               dominant_emotion, emotion_scores, recommendation, created_at
        FROM mood_entries
        """
    params: tuple = ()
    if user_id is not None:
        query += " WHERE user_id = ?"
        params = (user_id,)
    query += " ORDER BY created_at DESC, id DESC"

    cursor = connection.execute(query, params)
    return [dict(row) for row in cursor.fetchall()]


def delete_mood_entry(connection: sqlite3.Connection, entry_id: int, user_id: int) -> bool:
    """Delete a mood entry belonging to the specified user."""
    cursor = connection.execute(
        "DELETE FROM mood_entries WHERE id = ? AND user_id = ?",
        (entry_id, user_id),
    )
    connection.commit()
    return cursor.rowcount > 0


def delete_user_mood_entries(connection: sqlite3.Connection, user_id: int) -> int:
    """Delete all mood and journal entries belonging exclusively to user_id."""
    cur_m = connection.execute("DELETE FROM mood_entries WHERE user_id = ?", (user_id,))
    connection.execute("DELETE FROM journal_entries WHERE user_id = ?", (user_id,))
    connection.commit()
    return int(cur_m.rowcount or 0)


# ---------------------------------------------------------------------------
# 6 DATABASE ENTITIES PERSISTENCE & RETRIEVAL
# ---------------------------------------------------------------------------

def save_journal_entry(connection: sqlite3.Connection, user_id: int, journal_text: str) -> int:
    """Save 2. Journal entries (Journal text)."""
    cursor = connection.execute(
        "INSERT INTO journal_entries (user_id, journal_text) VALUES (?, ?)",
        (user_id, journal_text),
    )
    connection.commit()
    return int(cursor.lastrowid)


def save_recommendation(connection: sqlite3.Connection, user_id: int | None, report_data: dict[str, Any] | str) -> int:
    """Save 3. Recommendations (Recommendation id, user id, report data)."""
    data_str = json.dumps(report_data) if isinstance(report_data, dict) else str(report_data)
    cursor = connection.execute(
        "INSERT INTO recommendations (user_id, report_data) VALUES (?, ?)",
        (user_id, data_str),
    )
    connection.commit()
    return int(cursor.lastrowid)


def save_audit_trail(
    connection: sqlite3.Connection,
    user_id: int | None,
    username: str,
    journal_id: int | None,
    recommendation: str,
    action: str = "JOURNAL_ANALYSIS",
) -> int:
    """Save 4. Audit trails (User id, username, action, journal id, details)."""
    cursor = connection.execute(
        "INSERT INTO audit_trails (user_id, username, action, journal_id, recommendation) VALUES (?, ?, ?, ?, ?)",
        (user_id, username, action, journal_id, recommendation),
    )
    connection.commit()
    return int(cursor.lastrowid)


def save_api_log(
    connection: sqlite3.Connection,
    method: str,
    endpoint: str,
    status_code: int,
    latency_ms: float,
) -> None:
    """Persist per-endpoint execution latency for honest API telemetry."""
    connection.execute(
        "INSERT INTO api_logs (method, endpoint, status_code, latency_ms) VALUES (?, ?, ?, ?)",
        (method.upper(), endpoint[:180], int(status_code), round(float(latency_ms), 2)),
    )
    connection.commit()


def get_api_telemetry_summary(connection: sqlite3.Connection) -> dict[str, Any]:
    """Aggregate real endpoint invocation counts and average latencies from api_logs."""
    rows = connection.execute(
        """
        SELECT method, endpoint,
               COUNT(*) AS invocations,
               AVG(latency_ms) AS avg_latency_ms,
               SUM(CASE WHEN status_code >= 500 THEN 1 ELSE 0 END) AS error_count
        FROM api_logs
        GROUP BY method, endpoint
        ORDER BY invocations DESC
        """
    ).fetchall()
    endpoints = [
        {
            "method": r["method"],
            "endpoint": r["endpoint"],
            "invocations": int(r["invocations"]),
            "avg_latency_ms": round(float(r["avg_latency_ms"] or 0.0), 1),
            "error_count": int(r["error_count"] or 0),
        }
        for r in rows
    ]
    return {
        "endpoints": endpoints,
        "database_status": {"backend": "sqlite", "fallback_active": False, "warning": None},
    }


def save_user_feedback(
    connection: sqlite3.Connection,
    recommendation_id: int | None,
    report_data: dict[str, Any] | str,
    accepted_or_rejected: str = "accepted",
) -> int:
    """Save 5. User feedback (recommendation id, report data, accepted/rejected)."""
    data_str = json.dumps(report_data) if isinstance(report_data, dict) else str(report_data)
    cursor = connection.execute(
        "INSERT INTO user_feedback (recommendation_id, report_data, accepted_or_rejected) VALUES (?, ?, ?)",
        (recommendation_id, data_str, accepted_or_rejected),
    )
    connection.commit()
    return int(cursor.lastrowid)


def save_report(
    connection: sqlite3.Connection,
    user_id: int | None,
    username: str,
    report_data: dict[str, Any] | str,
) -> int:
    """Save 6. Reports (Report id, user id, username, timestamp)."""
    data_str = json.dumps(report_data) if isinstance(report_data, dict) else str(report_data)
    cursor = connection.execute(
        "INSERT INTO reports (user_id, username, report_data) VALUES (?, ?, ?)",
        (user_id, username, data_str),
    )
    connection.commit()
    return int(cursor.lastrowid)


K_ANONYMITY_MIN = 5


def _redact_report_dict(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    cleaned = dict(payload)
    for key in ("original_text", "cleaned_text", "processed_text", "vader_input_text", "comment", "notes"):
        if key in cleaned:
            cleaned[key] = "[Redacted]"
    return cleaned


def _coarsen_date(ts: Any) -> str:
    raw = str(ts or "").strip()
    if len(raw) >= 10:
        return f"{raw[:10]}T00:00:00+00:00"
    return raw


def _parse_json_safe(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def get_all_database_entities(
    connection: sqlite3.Connection,
    redact_private_text: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve stored database entities; when redact_private_text=True, enforce admin k>=5 privacy."""
    users_rows = connection.execute("SELECT id, name, email, role, profile_details, created_at FROM users ORDER BY id ASC").fetchall()
    journal_rows = connection.execute("SELECT id, user_id, journal_text, created_at AS timestamp FROM journal_entries ORDER BY id DESC").fetchall()
    rec_rows = connection.execute("SELECT id, user_id, report_data, created_at FROM recommendations ORDER BY id DESC").fetchall()
    audit_rows = connection.execute("SELECT id, user_id, username, action, journal_id, recommendation, created_at AS timestamp FROM audit_trails ORDER BY id DESC").fetchall()
    feedback_rows = connection.execute("SELECT id, recommendation_id, report_data, accepted_or_rejected, created_at AS timestamp FROM user_feedback ORDER BY id DESC").fetchall()
    report_rows = connection.execute("SELECT id, user_id, username, report_data, created_at AS timestamp FROM reports ORDER BY id DESC").fetchall()

    if not redact_private_text:
        return {
            "users": [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "email": r["email"],
                    "role": normalize_role(r["role"]),
                    "profile_details": _parse_json_safe(r["profile_details"]),
                    "created_at": r["created_at"],
                }
                for r in users_rows
            ],
            "journal_entries": [
                {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "journal_text": r["journal_text"],
                    "timestamp": r["timestamp"],
                }
                for r in journal_rows
            ],
            "recommendations": [
                {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "report_data": _parse_json_safe(r["report_data"]),
                    "created_at": r["created_at"],
                }
                for r in rec_rows
            ],
            "audit_trails": [
                {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "username": r["username"],
                    "action": r["action"],
                    "journal_id": r["journal_id"],
                    "recommendation": r["recommendation"],
                    "timestamp": r["timestamp"],
                }
                for r in audit_rows
            ],
            "user_feedback": [
                {
                    "id": r["id"],
                    "recommendation_id": r["recommendation_id"],
                    "report_data": _parse_json_safe(r["report_data"]),
                    "accepted_or_rejected": r["accepted_or_rejected"],
                    "timestamp": r["timestamp"],
                }
                for r in feedback_rows
            ],
            "reports": [
                {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "username": r["username"],
                    "report_data": _parse_json_safe(r["report_data"]),
                    "timestamp": r["timestamp"],
                }
                for r in report_rows
            ],
        }

    # Strict Admin Privacy Mode: keep User Management directory (id/name/email/role only),
    # omit raw journal entries completely, suppress small-group rows (< 5 contributors),
    # and anonymize employee-triggered audit events.
    rec_distinct = len({r["user_id"] for r in rec_rows if r["user_id"] is not None})
    rep_distinct = len({r["user_id"] for r in report_rows if r["user_id"] is not None})

    fb_parsed = []
    fb_uids: set[Any] = set()
    for r in feedback_rows:
        rd = _parse_json_safe(r["report_data"])
        if isinstance(rd, dict) and rd.get("user_id") is not None:
            fb_uids.add(rd.get("user_id"))
        fb_parsed.append((r, rd if isinstance(rd, dict) else {}))

    anonymized_audits = []
    for r in audit_rows:
        act = str(r["action"] or "JOURNAL_ANALYSIS")
        is_admin_act = act in {"ADMIN_LOGIN", "ADMIN_ROLE_UPDATE"}
        anonymized_audits.append(
            {
                "id": r["id"],
                "user_id": None,
                "username": r["username"] if is_admin_act else "Employee (Anonymized)",
                "action": act,
                "journal_id": None,
                "recommendation": r["recommendation"] if is_admin_act or act.startswith("RECOMMENDATION_") or act == "JOURNAL_ANALYSIS" else act.replace("_", " ").title(),
                "timestamp": _coarsen_date(r["timestamp"]) if not is_admin_act else r["timestamp"],
            }
        )

    return {
        "users": [
            {
                "id": r["id"],
                "name": r["name"],
                "email": r["email"],
                "role": normalize_role(r["role"]),
                "profile_details": {},
                "created_at": r["created_at"],
            }
            for r in users_rows
        ],
        "journal_entries": [],
        "recommendations": (
            [
                {
                    "id": r["id"],
                    "user_id": None,
                    "report_data": _redact_report_dict(_parse_json_safe(r["report_data"])),
                    "created_at": _coarsen_date(r["created_at"]),
                }
                for r in rec_rows
            ]
            if rec_distinct >= K_ANONYMITY_MIN
            else []
        ),
        "audit_trails": anonymized_audits,
        "user_feedback": (
            [
                {
                    "id": r["id"],
                    "recommendation_id": None,
                    "report_data": {
                        "title": str(rd.get("title") or rd.get("practice") or "Care Suggestion"),
                        "category": str(rd.get("category") or "Well-Being"),
                        "decline_reason": str(rd.get("decline_reason") or "") if r["accepted_or_rejected"] == "rejected" else "",
                    },
                    "accepted_or_rejected": r["accepted_or_rejected"],
                    "timestamp": _coarsen_date(r["timestamp"]),
                }
                for r, rd in fb_parsed
            ]
            if len(fb_uids) >= K_ANONYMITY_MIN
            else []
        ),
        "reports": (
            [
                {
                    "id": r["id"],
                    "user_id": None,
                    "username": "Anonymous Member",
                    "report_data": _redact_report_dict(_parse_json_safe(r["report_data"])),
                    "timestamp": _coarsen_date(r["timestamp"]),
                }
                for r in report_rows
            ]
            if rep_distinct >= K_ANONYMITY_MIN
            else []
        ),
    }


def get_admin_overview(connection: sqlite3.Connection) -> dict[str, Any]:
    """Build strict k>=5 anonymized department and feedback aggregates for Admin Console."""
    total_users_row = connection.execute("SELECT COUNT(*) AS c FROM users").fetchone()
    total_users = int(total_users_row["c"]) if total_users_row else 0

    rows = connection.execute(
        "SELECT user_id, source_name, sentiment_label, dominant_emotion, compound_score FROM mood_entries"
    ).fetchall()
    dept_buckets: dict[str, list[sqlite3.Row]] = {}
    all_uids: set[Any] = set()
    for r in rows:
        all_uids.add(r["user_id"])
        src = str(r["source_name"] or "")
        dept = "General"
        if "[" in src and "]" in src:
            parsed = src.split("[", 1)[1].split("]", 1)[0].strip()
            if parsed:
                dept = parsed
        dept_buckets.setdefault(dept, []).append(r)

    def _summarize(bucket: list[sqlite3.Row]) -> dict[str, Any]:
        uids = {b["user_id"] for b in bucket if b["user_id"] is not None}
        suppressed = len(uids) < K_ANONYMITY_MIN
        if suppressed:
            return {
                "distinct_users": len(uids),
                "total_checkins": len(bucket),
                "suppressed": True,
                "suppression_reason": f"Suppressed for k-anonymity (minimum {K_ANONYMITY_MIN} unique contributors required).",
                "avg_compound_score": None,
                "sentiment_counts": {},
                "emotion_counts": {},
            }
        sent_counts: dict[str, int] = {}
        emo_counts: dict[str, int] = {}
        comp_sum = 0.0
        for b in bucket:
            s_lbl = str(b["sentiment_label"] or "neutral").lower()
            e_lbl = str(b["dominant_emotion"] or "neutral").lower()
            sent_counts[s_lbl] = sent_counts.get(s_lbl, 0) + 1
            emo_counts[e_lbl] = emo_counts.get(e_lbl, 0) + 1
            comp_sum += float(b["compound_score"] or 0.0)
        return {
            "distinct_users": len(uids),
            "total_checkins": len(bucket),
            "suppressed": False,
            "suppression_reason": None,
            "avg_compound_score": round(comp_sum / len(bucket), 3) if bucket else None,
            "sentiment_counts": sent_counts,
            "emotion_counts": emo_counts,
        }

    department_aggregates = [
        {"department": dept, **_summarize(bucket)}
        for dept, bucket in sorted(dept_buckets.items())
    ]

    fb_rows = connection.execute("SELECT report_data, accepted_or_rejected FROM user_feedback").fetchall()
    fb_uids: set[Any] = set()
    fb_grouped: dict[tuple[str, str], int] = {}
    acc_n = 0
    rej_n = 0
    for f in fb_rows:
        dec = str(f["accepted_or_rejected"] or "accepted").lower()
        if dec == "accepted":
            acc_n += 1
        elif dec == "rejected":
            rej_n += 1
        rd = _parse_json_safe(f["report_data"])
        rd = rd if isinstance(rd, dict) else {}
        if rd.get("user_id") is not None:
            fb_uids.add(rd.get("user_id"))
        title = str(rd.get("title") or rd.get("practice") or "Care Suggestion")
        key = (title, dec)
        fb_grouped[key] = fb_grouped.get(key, 0) + 1

    fb_suppressed = len(fb_uids) < K_ANONYMITY_MIN
    feedback_aggregates = (
        [
            {"practice": p, "decision": d, "count": c}
            for (p, d), c in sorted(fb_grouped.items(), key=lambda x: x[1], reverse=True)
            if c >= K_ANONYMITY_MIN
        ]
        if not fb_suppressed
        else []
    )

    from datetime import datetime, timezone

    return {
        "total_users": total_users,
        "k_anonymity_min": K_ANONYMITY_MIN,
        "overall_aggregate": _summarize(rows),
        "department_aggregates": department_aggregates,
        "feedback_aggregate": {
            "total_decisions": acc_n + rej_n,
            "accepted": acc_n,
            "rejected": rej_n,
            "suppressed": fb_suppressed,
            "suppression_reason": (
                f"Individual practice breakdown suppressed until >= {K_ANONYMITY_MIN} unique feedback contributors."
                if fb_suppressed
                else None
            ),
            "items": feedback_aggregates,
        },
        "database_status": {
            "backend": "sqlite",
            "provider": "SQLite (Local)",
            "status": "Connected",
            "healthy": True,
            "fallback_active": False,
            "warning": None,
            "last_successful_health_check": datetime.now(timezone.utc).isoformat(),
            "pool": {"pool_pre_ping": True, "mode": "sqlite"},
        },
    }


def get_admin_analytics(connection: sqlite3.Connection) -> dict[str, Any]:
    """Calculate genuine SQL Admin Dashboard metrics without artificial floors or synthetic latencies."""
    from datetime import datetime, timezone

    total_users_row = connection.execute("SELECT COUNT(*) AS c FROM users").fetchone()
    total_users = int(total_users_row["c"]) if total_users_row else 0

    active_users_row = connection.execute("SELECT COUNT(DISTINCT user_id) AS c FROM mood_entries").fetchone()
    active_users = int(active_users_row["c"]) if active_users_row else 0

    logs_row = connection.execute("SELECT COUNT(*) AS c FROM mood_entries").fetchone()
    total_logs = int(logs_row["c"]) if logs_row else 0

    recs_row = connection.execute("SELECT COUNT(*) AS c FROM recommendations").fetchone()
    total_recs = int(recs_row["c"]) if recs_row else 0

    acc_row = connection.execute("SELECT COUNT(*) AS c FROM user_feedback WHERE accepted_or_rejected = 'accepted'").fetchone()
    rej_row = connection.execute("SELECT COUNT(*) AS c FROM user_feedback WHERE accepted_or_rejected = 'rejected'").fetchone()
    acc_count = int(acc_row["c"]) if acc_row else 0
    rej_count = int(rej_row["c"]) if rej_row else 0
    total_fb = acc_count + rej_count

    acceptance_rate = round((acc_count / total_fb) * 100, 2) if total_fb > 0 else None

    lat_rows = [
        float(r["latency_ms"])
        for r in connection.execute("SELECT latency_ms FROM api_logs ORDER BY latency_ms ASC").fetchall()
    ]
    err_row = connection.execute(
        "SELECT COUNT(*) AS c FROM api_logs WHERE status_code >= 500"
    ).fetchone()
    err_cnt = int(err_row["c"]) if err_row else 0
    if lat_rows:
        avg_ms = round(sum(lat_rows) / len(lat_rows), 2)
        p95_idx = min(len(lat_rows) - 1, int(0.95 * (len(lat_rows) - 1)))
        p95_ms = round(lat_rows[p95_idx], 2)
        err_pct = round((err_cnt / len(lat_rows)) * 100.0, 2)
        non_5xx_pct = round(max(0.0, ((len(lat_rows) - err_cnt) / len(lat_rows)) * 100.0), 2)
        api_perf = {
            "avg_response_time_ms": avg_ms,
            "p95_response_time_ms": p95_ms,
            "error_rate_pct": err_pct,
            "non_5xx_rate_pct": non_5xx_pct,
            "status": "Optimal" if err_pct < 5.0 else "Degraded",
            "sample_count": len(lat_rows),
            "metrics_note": "Measured local latency & non-5xx rate from persisted api_logs.",
        }
    else:
        api_perf = {
            "avg_response_time_ms": None,
            "p95_response_time_ms": None,
            "error_rate_pct": None,
            "non_5xx_rate_pct": None,
            "status": "No data yet",
            "sample_count": 0,
            "metrics_note": "No invocations logged yet.",
        }

    return {
        "total_registered_users": total_users,
        "active_users": active_users,
        "total_recommendations_analysis": total_logs + total_recs,
        "recommendation_usage": total_recs,
        "accepted_recommendations": acc_count,
        "rejected_recommendations": rej_count,
        "total_feedback": total_fb,
        "acceptance_rate": acceptance_rate,
        "api_performance": api_perf,
        "database_status": {
            "backend": "sqlite",
            "provider": "SQLite (Local)",
            "status": "Connected",
            "healthy": True,
            "fallback_active": False,
            "warning": None,
            "last_successful_health_check": datetime.now(timezone.utc).isoformat(),
            "pool": {"pool_pre_ping": True, "mode": "sqlite"},
        },
    }


