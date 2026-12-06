"""Password hashing and opaque bearer-session management."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import secrets
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from .database import get_session
from .models import AuthSession, User

bearer = HTTPBearer(auto_error=False)
SESSION_DAYS = 30
PBKDF2_ROUNDS = 310_000


def normalize_role(role: str | None) -> str:
    """Normalize persisted role names to 'admin' or 'employee'."""
    return "admin" if str(role or "").strip().lower() == "admin" else "employee"


def admin_email_allowlist() -> set[str]:
    """Return trusted operator-configured administrator emails from ADMIN_EMAILS."""
    raw = os.getenv("ADMIN_EMAILS", "")
    return {
        part.strip().lower()
        for part in raw.replace(";", ",").split(",")
        if part.strip()
    }


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    """Verify new hashes and legacy SQLite hashes created by earlier MoodMentor versions."""
    try:
        if encoded.startswith("pbkdf2_sha256$"):
            _algorithm, rounds, salt_hex, digest_hex = encoded.split("$", 3)
            iterations = int(rounds)
        else:
            # Legacy representation: <salt hex>$<digest hex>, 120,000 SHA-256 rounds.
            salt_hex, digest_hex = encoded.split("$", 1)
            iterations = 120_000
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), iterations
        )
        return hmac.compare_digest(actual, bytes.fromhex(digest_hex))
    except (ValueError, TypeError):
        return False


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_session(db: Session, user: User) -> str:
    token = secrets.token_urlsafe(36)
    db.add(
        AuthSession(
            user_id=user.id,
            token_hash=token_digest(token),
            expires_at=datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS),
        )
    )
    db.commit()
    return token


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_session),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in is required.")
    session = db.scalar(
        select(AuthSession).where(AuthSession.token_hash == token_digest(credentials.credentials))
    )
    now = datetime.now(timezone.utc)
    if session is None:
        raise HTTPException(status_code=401, detail="Session is invalid or expired.")
    expires = session.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires <= now:
        db.delete(session)
        db.commit()
        raise HTTPException(status_code=401, detail="Session is invalid or expired.")
    return session.user


def require_admin(user: User = Depends(current_user)) -> User:
    """Enforce server-verified administrator role on protected operations."""
    if normalize_role(getattr(user, "role", None)) != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges are required.",
        )
    return user


class LoginRateLimiter:
    """Thread-safe in-memory sliding-window limiter for failed authentication attempts."""

    def __init__(self, max_attempts: int = 5, window_seconds: int = 900) -> None:
        self._default_max_attempts = max_attempts
        self._default_window_seconds = window_seconds
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def _limits(self) -> tuple[int, int]:
        max_attempts = int(os.getenv("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", str(self._default_max_attempts)))
        window_seconds = int(os.getenv("LOGIN_RATE_LIMIT_WINDOW_SECONDS", str(self._default_window_seconds)))
        return max(1, max_attempts), max(1, window_seconds)

    def _prune(self, bucket: deque[float], now: float, window_seconds: int) -> None:
        cutoff = now - window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()

    def check_allowed(self, key: str) -> int | None:
        """Return None if login attempt is permitted, or retry-after seconds when blocked."""
        max_attempts, window_seconds = self._limits()
        now = time.monotonic()
        with self._lock:
            bucket = self._failures.get(key)
            if not bucket:
                return None
            self._prune(bucket, now, window_seconds)
            if len(bucket) >= max_attempts:
                retry_after = max(1, int(math.ceil(bucket[0] + window_seconds - now)))
                return retry_after
            return None

    def record_failure(self, key: str) -> None:
        max_attempts, window_seconds = self._limits()
        del max_attempts
        now = time.monotonic()
        with self._lock:
            bucket = self._failures.setdefault(key, deque())
            self._prune(bucket, now, window_seconds)
            bucket.append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)

    def clear_all(self) -> None:
        with self._lock:
            self._failures.clear()


login_rate_limiter = LoginRateLimiter()
