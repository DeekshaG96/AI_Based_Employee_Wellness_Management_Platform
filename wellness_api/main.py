"""MoodMentor FastAPI application."""

from __future__ import annotations

import csv
import logging
import os
import secrets
import tempfile
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from wellness.comparator import compare_models
from wellness.errors import InputValidationError, WellnessError
from wellness.food_planner import get_mood_food_plan, get_supported_mood_categories
from wellness.meditation import get_meditation_packs, get_soundscape_catalog
from wellness.pipeline import analyze_csv_records, analyze_text, generate_recommendations
from wellness.report import AnalysisReport, SentimentLabel
from wellness.team_analytics import calculate_team_burnout_risk, generate_synthetic_team_data
from wellness.wellness_tools import get_cognitive_reframes, get_guided_exercises
from wellness.yoga import get_all_yoga_remedies, get_yoga_remedy_for_emotion

from . import database as api_database
from .database import check_database_health, create_tables, get_database_status, get_session
from .models import (
    ApiLog,
    AuditTrail,
    AuthSession,
    JournalEntry,
    MoodLog,
    Recommendation,
    ReportRecord,
    User,
    UserFeedback,
    recommendation_dict,
    utc_now,
)
from .schemas import (
    AnalysisResponse,
    AnalyzeRequest,
    AuditTrailResponse,
    AuthResponse,
    CompareRequest,
    DatabaseEntitiesResponse,
    FeedbackRequest,
    FeedbackResponse,
    GoogleAuthRequest,
    HistoryResponse,
    LoginRequest,
    MessageResponse,
    MoodFoodPlanRequest,
    RecommendationRecordResponse,
    RecommendRequest,
    RegisterRequest,
    ReportRecordResponse,
    RoleUpdateRequest,
    TeamBurnoutRequest,
    UserInfoResponse,
    UserResponse,
)
from .security import (
    admin_email_allowlist,
    current_user,
    hash_password,
    issue_session,
    login_rate_limiter,
    normalize_role,
    require_admin,
    token_digest,
    verify_password,
)

logger = logging.getLogger(__name__)

K_ANONYMITY_MIN = 5
_service_started_at = time.monotonic()
_telemetry_lock = threading.Lock()
_latency_samples_ms: deque[float] = deque(maxlen=500)
_total_requests = 0
_error_5xx_count = 0


def _bootstrap_admin_accounts() -> None:
    """Apply operator-configured ADMIN_EMAILS and optional ADMIN_BOOTSTRAP_* credentials."""
    allowlist = admin_email_allowlist()
    boot_email = os.getenv("ADMIN_BOOTSTRAP_EMAIL", "").strip().lower()
    boot_pass = os.getenv("ADMIN_BOOTSTRAP_PASSWORD", "")
    boot_name = os.getenv("ADMIN_BOOTSTRAP_NAME", "Platform Administrator").strip() or "Platform Administrator"

    if not allowlist and not (boot_email and len(boot_pass) >= 8):
        return

    with api_database.SessionLocal() as db:
        for email in allowlist:
            existing = db.scalar(select(User).where(User.email == email))
            if existing and normalize_role(existing.role) != "admin":
                existing.role = "admin"
        if boot_email and len(boot_pass) >= 8:
            existing_boot = db.scalar(select(User).where(User.email == boot_email))
            if existing_boot is None:
                db.add(
                    User(
                        name=boot_name,
                        email=boot_email,
                        password_hash=hash_password(boot_pass),
                        role="admin",
                    )
                )
            elif normalize_role(existing_boot.role) != "admin":
                existing_boot.role = "admin"
        db.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("MOODMENTOR_SKIP_CREATE_TABLES") != "1":
        try:
            create_tables()
            _bootstrap_admin_accounts()
        except Exception as exc:
            logger.error("Database initialization failed during startup: %s", exc)
            # In production, a database failure at startup is fatal — do not serve traffic
            # against a broken or missing database.
            from .database import is_production_runtime
            if is_production_runtime():
                raise RuntimeError(
                    f"Fatal: database initialization failed in production. "
                    f"Refusing to start. Original error: {exc}"
                ) from exc
    # Eagerly warm up NLP transformer and VADER in a background daemon thread (skip during pytest)
    import sys
    if not ("pytest" in sys.modules or os.getenv("TESTING") == "1"):
        from wellness.pipeline import _vader_analyzer, warm_up_emotion_pipeline

        _vader_analyzer()
        threading.Thread(target=warm_up_emotion_pipeline, daemon=True, name="nlp_prewarm").start()
    yield


app = FastAPI(
    title="MoodMentor API",
    description="Authenticated API for emotional tone analysis, recommendations, and history.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def track_api_telemetry(request: Request, call_next):
    """Measure real API response times and 5xx error counts."""
    global _total_requests, _error_5xx_count
    t0 = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        if request.url.path != "/health":
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with _telemetry_lock:
                _total_requests += 1
                _latency_samples_ms.append(elapsed_ms)
                if status_code >= 500:
                    _error_5xx_count += 1
            try:
                with api_database.SessionLocal() as log_db:
                    log_db.add(
                        ApiLog(
                            method=request.method,
                            endpoint=request.url.path[:180],
                            status_code=int(status_code),
                            latency_ms=round(elapsed_ms, 2),
                        )
                    )
                    log_db.commit()
            except Exception:
                pass


def _allowed_cors_origins() -> list[str]:
    """Return configured explicit CORS origins; wildcard origins are never enabled with credentials."""
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "")
    parsed = [
        origin.strip().rstrip("/")
        for origin in raw.replace(";", ",").split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    if parsed:
        return parsed
    defaults = [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "https://equimind.streamlit.app",
    ]
    frontend_url = os.getenv("FRONTEND_URL", "").strip().rstrip("/")
    if frontend_url and frontend_url != "*" and frontend_url not in defaults:
        defaults.append(frontend_url)
    return defaults


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        first_hop = forwarded.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    return request.client.host if request.client else "unknown"


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
MAX_UPLOAD_BYTES = 2_000_000

portal_dir = Path(__file__).resolve().parent.parent / "moodmentor-portal"
if portal_dir.is_dir():
    app.mount("/portal", StaticFiles(directory=str(portal_dir), html=True), name="portal")


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {
        "name": "MoodMentor API",
        "docs": "/docs",
        "health": "/health",
        "portal": "/portal",
        "streamlit": "http://localhost:8501",
    }


@app.get("/health", tags=["service"])
def health() -> dict[str, Any]:
    ok, db_stat = check_database_health()
    if not ok:
        raise HTTPException(status_code=503, detail="Database is unavailable.")
    payload: dict[str, Any] = {
        "status": "ok",
        "database": "connected",
        "backend": db_stat.get("backend"),
        "provider": db_stat.get("provider"),
        "last_successful_health_check": db_stat.get("last_successful_health_check"),
        "last_health_check_ms": db_stat.get("last_health_check_ms"),
    }
    if db_stat.get("fallback_active") and db_stat.get("warning"):
        payload["fallback_active"] = True
        payload["warning"] = db_stat["warning"]
    return payload


@app.get("/health/database", tags=["service"])
def database_health() -> dict[str, Any]:
    """Inspect active database backend, pool specification, and health timestamp without credentials."""
    ok, db_stat = check_database_health()
    if not ok:
        raise HTTPException(status_code=503, detail="Database is unavailable.")
    return db_stat


def _log_audit(
    db: Session,
    user: User,
    action: str,
    detail: str,
    journal_id: int | None = None,
) -> None:
    db.add(
        AuditTrail(
            user_id=user.id,
            username=user.name,
            action=action[:64],
            journal_id=journal_id,
            recommendation=detail,
            timestamp=utc_now(),
        )
    )
    db.commit()


def _auth_response(db: Session, user: User) -> AuthResponse:
    return AuthResponse(
        access_token=issue_session(db, user),
        user=UserResponse(
            id=user.id,
            name=user.name,
            email=user.email,
            role=normalize_role(getattr(user, "role", None)),
        ),
    )


@app.post(
    "/auth/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["auth"],
)
def register(payload: RegisterRequest, db: Session = Depends(get_session)) -> AuthResponse:
    email = str(payload.email).strip().lower()
    existing = db.scalar(select(User).where(User.email == email))
    if existing:
        raise HTTPException(status_code=409, detail="An account with that email already exists.")
    assigned_role = "admin" if email in admin_email_allowlist() else "employee"
    user = User(
        name=payload.name,
        email=email,
        password_hash=hash_password(payload.password),
        role=assigned_role,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409, detail="An account with that email already exists."
        ) from exc
    db.refresh(user)
    _log_audit(db, user, "USER_REGISTER", f"Registered {assigned_role} account")
    return _auth_response(db, user)


@app.post("/auth/login", response_model=AuthResponse, tags=["auth"])
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_session)) -> AuthResponse:
    email = str(payload.email).strip().lower()
    rate_key = f"{_client_ip(request)}:{email}"
    retry_after = login_rate_limiter.check_allowed(rate_key)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed sign-in attempts. Please wait and try again.",
            headers={"Retry-After": str(retry_after)},
        )

    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(payload.password, user.password_hash):
        login_rate_limiter.record_failure(rate_key)
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    login_rate_limiter.reset(rate_key)
    if email in admin_email_allowlist() and normalize_role(user.role) != "admin":
        user.role = "admin"
        db.commit()
        db.refresh(user)
    login_action = "ADMIN_LOGIN" if normalize_role(user.role) == "admin" else "USER_LOGIN"
    _log_audit(db, user, login_action, f"Signed in via authenticated session ({normalize_role(user.role)})")
    return _auth_response(db, user)


def _verify_google_id_token(id_token: str) -> dict[str, Any]:
    """Verify a Google OAuth ID token against Google's tokeninfo endpoint."""
    try:
        resp = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": id_token},
            timeout=6,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to reach Google authentication service.",
        ) from exc

    if resp.status_code != 200:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Google sign-in token.")

    claims = resp.json()
    email_verified = str(claims.get("email_verified", "")).lower() == "true"
    email = str(claims.get("email", "")).strip().lower()
    if not email_verified or not email:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Google account email is not verified.")

    expected_client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    if expected_client_id and claims.get("aud") != expected_client_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Google token audience mismatch.")

    name = str(claims.get("name") or email.split("@", 1)[0]).strip()[:120] or "Google User"
    return {"email": email, "name": name}


@app.post("/auth/google", response_model=AuthResponse, tags=["auth"])
def google_auth(payload: GoogleAuthRequest, db: Session = Depends(get_session)) -> AuthResponse:
    """Authenticate or provision an employee account using a verified Google OAuth ID token."""
    claims = _verify_google_id_token(payload.id_token)
    email = claims["email"]
    name = claims["name"]
    is_allowlisted_admin = email in admin_email_allowlist()

    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        assigned_role = "admin" if is_allowlisted_admin else "employee"
        user = User(
            name=name,
            email=email,
            password_hash=hash_password(secrets.token_urlsafe(32)),
            role=assigned_role,
        )
        db.add(user)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(status_code=409, detail="An account with that email already exists.") from exc
        db.refresh(user)
        _log_audit(db, user, "USER_REGISTER", f"Registered {assigned_role} account via Google OAuth")
    elif is_allowlisted_admin and normalize_role(user.role) != "admin":
        user.role = "admin"
        db.commit()
        db.refresh(user)

    login_action = "ADMIN_LOGIN" if normalize_role(user.role) == "admin" else "USER_LOGIN"
    _log_audit(db, user, login_action, f"Signed in via Google OAuth ({normalize_role(user.role)})")
    return _auth_response(db, user)


@app.get("/auth/me", response_model=UserResponse, tags=["auth"])
def me(user: User = Depends(current_user)) -> UserResponse:
    return UserResponse(
        id=user.id,
        name=user.name,
        email=user.email,
        role=normalize_role(getattr(user, "role", None)),
    )


@app.post("/auth/logout", response_model=MessageResponse, tags=["auth"])
def logout(
    request: Request,
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> MessageResponse:
    del user  # the dependency validates that the supplied bearer token belongs to an active user
    header = request.headers.get("authorization", "")
    token = header.partition(" ")[2].strip()
    session = db.scalar(select(AuthSession).where(AuthSession.token_hash == token_digest(token)))
    if session is not None:
        db.delete(session)
        db.commit()
    return MessageResponse(message="Signed out.")


def _persist_report(
    db: Session,
    user: User,
    report: AnalysisReport,
    source_type: str,
    source_name: str,
    commit: bool = True,
) -> MoodLog:
    scores = report.sentiment_scores
    log = MoodLog(
        user_id=user.id,
        source_type=source_type,
        source_name=source_name[:255],
        original_text=report.original_text,
        cleaned_text=report.cleaned_text,
        processed_text=report.processed_text,
        vader_input_text=report.vader_input_text,
        tokens=list(report.tokens),
        counts=report.counts,
        sentiment_label=report.sentiment_label.value,
        neg_score=scores.negative,
        neu_score=scores.neutral,
        pos_score=scores.positive,
        compound_score=scores.compound,
        dominant_emotion=report.dominant_emotion,
        emotion_method=report.emotion_method,
        emotion_scores=report.emotion_scores,
    )
    rec = report.recommendations
    log.recommendation = Recommendation(
        user_id=user.id,
        title=str(rec.get("title", "Well-Being Recommendation"))[:180],
        category=str(rec.get("category", "Well-Being"))[:100],
        urgency=str(rec.get("urgency", "Low"))[:32],
        summary=str(rec.get("summary", "")),
        action_items=[str(item) for item in rec.get("action_items", [])],
        action_paths=[dict(path) for path in rec.get("action_paths", [])],
        is_crisis=bool(rec.get("is_crisis", False)),
        report_data=report.to_dict(),
    )
    db.add(log)
    db.flush()

    # 1. Journal entries (Journal text)
    journal_entry = JournalEntry(
        user_id=user.id,
        journal_text=report.original_text,
        timestamp=utc_now(),
    )
    db.add(journal_entry)
    db.flush()

    # 4. Audit trails (User id, username, journal id, recommendation, timestamp)
    audit_trail = AuditTrail(
        user_id=user.id,
        username=user.name,
        journal_id=journal_entry.id,
        recommendation=str(rec.get("title", "Well-Being Recommendation")),
        timestamp=utc_now(),
    )
    db.add(audit_trail)

    # 6. Reports (Report id, user id, username, timestamp)
    report_record = ReportRecord(
        user_id=user.id,
        username=user.name,
        timestamp=utc_now(),
        report_data=report.to_dict(),
    )
    db.add(report_record)

    if commit:
        db.commit()
        db.refresh(log)
    else:
        db.flush()
    return log


def _analysis_response(log: MoodLog) -> dict[str, Any]:
    return {
        "id": log.id,
        "created_at": log.created_at,
        "input_summary": {
            "source_type": log.source_type,
            "source_name": log.source_name,
            "character_count": len(log.original_text),
            "line_count": len(log.original_text.splitlines()),
            "token_count": len(log.tokens or []),
        },
        "original_text": log.original_text,
        "cleaned_text": log.cleaned_text,
        "processed_text": log.processed_text,
        "tokens": log.tokens or [],
        "sentiment_scores": {
            "negative": log.neg_score,
            "neutral": log.neu_score,
            "positive": log.pos_score,
            "compound": log.compound_score,
        },
        "sentiment_label": log.sentiment_label,
        "counts": log.counts or {},
        "vader_input_text": log.vader_input_text,
        "dominant_emotion": log.dominant_emotion,
        "emotion_method": log.emotion_method,
        "emotion_scores": log.emotion_scores or {},
        "recommendations": recommendation_dict(log.recommendation),
    }


def _analyze_and_persist(
    text: str, source_name: str, source_type: str, db: Session, user: User
) -> dict[str, Any]:
    try:
        report = analyze_text(text, source_name)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WellnessError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    saved = _persist_report(db, user, report, source_type, source_name)
    return _analysis_response(saved)


@app.post("/analyze", response_model=AnalysisResponse, tags=["analysis"])
def analyze(
    payload: AnalyzeRequest,
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> dict[str, Any]:
    return _analyze_and_persist(payload.text, payload.source_name, "text", db, user)


@app.post("/analyze/file", tags=["analysis"])
def analyze_file(
    file: UploadFile = File(...),
    text_column: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> dict[str, Any]:
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".txt"}:
        raise HTTPException(status_code=415, detail="Upload a .csv or .txt file.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload must be 2 MB or smaller.")
    if not content.strip():
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")

    reports: list[AnalysisReport]
    try:
        if suffix == ".txt":
            reports = [analyze_text(content.decode("utf-8-sig", errors="replace"), filename)]
        else:
            with tempfile.TemporaryDirectory() as temporary_directory:
                temporary_path = Path(temporary_directory) / "upload.csv"
                temporary_path.write_bytes(content)
                reports = analyze_csv_records(temporary_path, text_column)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (UnicodeError, csv.Error) as exc:
        raise HTTPException(
            status_code=422, detail="The uploaded file could not be parsed."
        ) from exc
    except WellnessError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not reports:
        raise HTTPException(status_code=422, detail="No non-empty feedback rows were found.")
    try:
        entries = [
            _persist_report(db, user, report, suffix[1:], filename, commit=False)
            for report in reports
        ]
        db.commit()
    except Exception:
        db.rollback()
        raise
    return {"items": [_analysis_response(entry) for entry in entries], "total": len(entries)}


def _history_entry(log: MoodLog) -> dict[str, Any]:
    return {
        "id": log.id,
        "user_id": log.user_id,
        "source_type": log.source_type,
        "source_name": log.source_name,
        "original_text": log.original_text,
        "cleaned_text": log.cleaned_text,
        "processed_text": log.processed_text,
        "vader_input_text": log.vader_input_text,
        "tokens": log.tokens or [],
        "counts": log.counts or {},
        "sentiment_label": log.sentiment_label,
        "neg_score": log.neg_score,
        "neu_score": log.neu_score,
        "pos_score": log.pos_score,
        "compound_score": log.compound_score,
        "dominant_emotion": log.dominant_emotion,
        "emotion_method": log.emotion_method,
        "emotion_scores": log.emotion_scores or {},
        "created_at": log.created_at,
        "recommendation": recommendation_dict(log.recommendation) or None,
    }


@app.get("/history/{user_id}", response_model=HistoryResponse, tags=["history"])
def history(
    user_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> dict[str, Any]:
    if user_id != user.id:
        raise HTTPException(status_code=403, detail="You can only access your own history.")
    total = (
        db.scalar(select(func.count()).select_from(MoodLog).where(MoodLog.user_id == user.id)) or 0
    )
    rows = db.scalars(
        select(MoodLog)
        .options(selectinload(MoodLog.recommendation))
        .where(MoodLog.user_id == user.id)
        .order_by(MoodLog.created_at.desc(), MoodLog.id.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return {
        "items": [_history_entry(row) for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.delete("/history/{entry_id}", response_model=MessageResponse, tags=["history"])
def delete_history(
    entry_id: int,
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> MessageResponse:
    entry = db.scalar(select(MoodLog).where(MoodLog.id == entry_id, MoodLog.user_id == user.id))
    if entry is None:
        raise HTTPException(status_code=404, detail="Record not found.")
    db.delete(entry)
    db.commit()
    return MessageResponse(message="Record deleted.")


@app.post("/analyze/quick", tags=["analysis"])
def analyze_quick(
    payload: AnalyzeRequest,
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> dict[str, Any]:
    """Analyze single reflection text for the authenticated account and sync to database."""
    try:
        report = analyze_text(payload.text, payload.source_name or "web_portal")
        saved = _persist_report(
            db,
            user,
            report,
            "web_portal",
            payload.source_name or "web_portal",
        )
        res = report.to_dict()
        res["id"] = saved.id
        return res
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WellnessError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/analyze/compare", tags=["evaluation"])
def compare_models_endpoint(
    payload: CompareRequest,
    user: User = Depends(current_user),
) -> dict[str, Any]:
    """Compare lexical baseline against fine-tuned DistilBERT transformer for an authenticated user."""
    del user
    return compare_models(payload.text)


@app.get("/wellness/exercises", tags=["wellness"])
def get_exercises_endpoint() -> list[dict[str, Any]]:
    """Return catalog of evidence-based somatic and cognitive micro-interventions."""
    return get_guided_exercises()


@app.get("/wellness/reframes/{emotion}", tags=["wellness"])
def get_reframe_endpoint(emotion: str) -> dict[str, Any]:
    """Return tailored CBT cognitive reframing prompt for a detected emotion."""
    return get_cognitive_reframes(emotion)


@app.post("/team/burnout-risk", tags=["wellness"])
def team_burnout_risk_endpoint(
    payload: TeamBurnoutRequest,
    user: User = Depends(require_admin),
) -> dict[str, Any]:
    """Calculate aggregated Team Burnout Risk Score and Resilience Index (Admin only)."""
    del user
    entries = payload.entries
    is_synthetic = False
    if not entries:
        entries = generate_synthetic_team_data(days=payload.days, team_size=payload.team_size, scenario=payload.scenario)
        is_synthetic = True
    result = calculate_team_burnout_risk(entries)
    result["data_source"] = (
        "SIMULATED — demo data generated for display purposes only. "
        "These scores do NOT reflect real employee wellness data."
        if is_synthetic
        else "live"
    )
    result["is_simulated"] = is_synthetic
    return result


@app.get("/wellness/food-plan/{emotion}", tags=["nutrition"])
def get_food_plan_endpoint(emotion: str, dietary_pref: str = Query(default="any")) -> dict[str, Any]:
    """Return tailored nutritional psychiatry recommendations for the detected emotion."""
    return get_mood_food_plan(emotion, dietary_pref)


@app.post("/wellness/food-plan", tags=["nutrition"])
def post_food_plan_endpoint(payload: MoodFoodPlanRequest) -> dict[str, Any]:
    """Return tailored nutritional psychiatry recommendations for the requested emotion and diet."""
    return get_mood_food_plan(payload.emotion, payload.dietary_preference)


@app.get("/wellness/food-plan-categories", tags=["nutrition"])
def get_food_plan_categories_endpoint() -> list[dict[str, str]]:
    """Return supported emotional states for nutritional planning."""
    return get_supported_mood_categories()


@app.get("/wellness/meditations", tags=["meditation"])
def get_meditations_endpoint() -> list[dict[str, Any]]:
    """Return catalog of structured, evidence-based Medito-inspired mindfulness packs."""
    return get_meditation_packs()


@app.get("/wellness/soundscapes", tags=["meditation"])
def get_soundscapes_endpoint() -> list[dict[str, str]]:
    """Return catalog of client-side ambient soundscapes and meditation timer presets."""
    return get_soundscape_catalog()


@app.get("/wellness/yoga-remedies", tags=["yoga"])
def get_yoga_remedies_endpoint() -> list[dict[str, Any]]:
    """Return catalog of evidence-based therapeutic yoga remedies and desk modifications."""
    return get_all_yoga_remedies()


@app.get("/wellness/yoga-remedies/{emotion}", tags=["yoga"])
def get_yoga_remedy_endpoint(emotion: str) -> dict[str, Any]:
    """Retrieve the targeted yoga remedy for a specific emotional or strain state."""
    return get_yoga_remedy_for_emotion(emotion)


@app.post("/recommend", tags=["recommendations"])
def recommend_endpoint(
    payload: RecommendRequest,
    user: User = Depends(current_user),
) -> dict[str, Any]:
    """Generate tailored well-being recommendations and micro-interventions for any emotion."""
    del user
    lbl_str = payload.sentiment_label.lower()
    lbl = SentimentLabel(lbl_str) if lbl_str in ("positive", "neutral", "negative") else SentimentLabel.NEUTRAL
    return generate_recommendations(payload.emotion.lower(), lbl, payload.compound, payload.text)


@app.get("/recommend/{emotion}", tags=["recommendations"])
def get_recommend_by_emotion_endpoint(
    emotion: str,
    user: User = Depends(current_user),
) -> dict[str, Any]:
    """Return curated recommendation strategies for a specified emotion."""
    del user
    return generate_recommendations(emotion.lower(), SentimentLabel.NEUTRAL, 0.0, "")


def _measured_api_performance(db: Session | None = None) -> dict[str, Any]:
    with _telemetry_lock:
        samples = list(_latency_samples_ms)
        total = _total_requests
        errors = _error_5xx_count
    if (not samples or total <= 0) and db is not None:
        persisted = db.execute(select(ApiLog.latency_ms, ApiLog.status_code)).all()
        if persisted:
            samples = [float(r.latency_ms) for r in persisted]
            total = len(persisted)
            errors = sum(1 for r in persisted if int(r.status_code) >= 500)

    proc_uptime_s = round(max(0.0, time.monotonic() - _service_started_at), 1)
    if not samples or total <= 0:
        return {
            "avg_response_time_ms": None,
            "p95_response_time_ms": None,
            "error_rate_pct": None,
            "non_5xx_rate_pct": None,
            "process_uptime_seconds": proc_uptime_s,
            "status": "No data yet",
            "sample_count": 0,
            "metrics_note": "No tracked API requests recorded yet; infrastructure uptime requires external monitoring.",
        }
    samples.sort()
    avg_ms = round(sum(samples) / len(samples), 2)
    p95_idx = min(len(samples) - 1, int(0.95 * (len(samples) - 1)))
    p95_ms = round(samples[p95_idx], 2)
    err_pct = round((errors / total) * 100.0, 2)
    non_5xx_pct = round(max(0.0, ((total - errors) / total) * 100.0), 2)
    return {
        "avg_response_time_ms": avg_ms,
        "p95_response_time_ms": p95_ms,
        "error_rate_pct": err_pct,
        "non_5xx_rate_pct": non_5xx_pct,
        "process_uptime_seconds": proc_uptime_s,
        "status": "Optimal" if err_pct < 5.0 else "Degraded",
        "sample_count": total,
        "metrics_note": "Measured API latency and non-5xx HTTP response rate; external host uptime requires external monitoring.",
    }


def _redact_report_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Strip raw private reflection text and identifying keys from organizational payloads."""
    if not isinstance(payload, dict):
        return {}
    cleaned = dict(payload)
    for secret_key in ("original_text", "cleaned_text", "processed_text", "vader_input_text", "comment", "notes"):
        if secret_key in cleaned:
            cleaned[secret_key] = "[Redacted]"
    return cleaned


def _coarsen_date_iso(ts: datetime | None) -> str:
    if ts is None:
        return ""
    return f"{ts.date().isoformat()}T00:00:00+00:00"


@app.get("/admin/analytics", tags=["admin"])
def admin_analytics_endpoint(
    db: Session = Depends(get_session),
    user: User = Depends(require_admin),
) -> dict[str, Any]:
    """Retrieve server-enforced Admin Dashboard Analytics from live SQL counts and request telemetry."""
    del user
    total_users = db.scalar(select(func.count()).select_from(User)) or 0
    total_logs = db.scalar(select(func.count()).select_from(MoodLog)) or 0
    total_recs = db.scalar(select(func.count()).select_from(Recommendation)) or 0
    active_users = db.scalar(select(func.count(func.distinct(MoodLog.user_id)))) or 0

    accepted = db.scalar(
        select(func.count()).select_from(UserFeedback).where(UserFeedback.accepted_or_rejected == "accepted")
    ) or 0
    rejected = db.scalar(
        select(func.count()).select_from(UserFeedback).where(UserFeedback.accepted_or_rejected == "rejected")
    ) or 0
    total_fb = accepted + rejected
    acceptance_rate = round((accepted / total_fb) * 100, 2) if total_fb > 0 else None

    return {
        "total_registered_users": int(total_users),
        "active_users": int(active_users),
        "total_recommendations_analysis": int(total_logs + total_recs),
        "recommendation_usage": int(total_recs),
        "accepted_recommendations": int(accepted),
        "rejected_recommendations": int(rejected),
        "total_feedback": int(total_fb),
        "acceptance_rate": acceptance_rate,
        "api_performance": _measured_api_performance(db),
        "database_status": get_database_status(),
    }


def _aggregate_mood_bucket(logs_bucket: list[MoodLog]) -> dict[str, Any]:
    distinct_users = len({log.user_id for log in logs_bucket if log.user_id is not None})
    suppressed = distinct_users < K_ANONYMITY_MIN
    if suppressed:
        return {
            "distinct_users": distinct_users,
            "total_checkins": len(logs_bucket),
            "suppressed": True,
            "suppression_reason": f"Suppressed for k-anonymity (minimum {K_ANONYMITY_MIN} unique contributors required).",
            "avg_compound_score": None,
            "sentiment_counts": {},
            "emotion_counts": {},
        }
    sentiment_counts: dict[str, int] = {}
    emotion_counts: dict[str, int] = {}
    comp_total = 0.0
    for log in logs_bucket:
        s_lbl = str(log.sentiment_label or "neutral").lower()
        e_lbl = str(log.dominant_emotion or "neutral").lower()
        sentiment_counts[s_lbl] = sentiment_counts.get(s_lbl, 0) + 1
        emotion_counts[e_lbl] = emotion_counts.get(e_lbl, 0) + 1
        comp_total += float(log.compound_score or 0.0)
    return {
        "distinct_users": distinct_users,
        "total_checkins": len(logs_bucket),
        "suppressed": False,
        "suppression_reason": None,
        "avg_compound_score": round(comp_total / len(logs_bucket), 3) if logs_bucket else None,
        "sentiment_counts": sentiment_counts,
        "emotion_counts": emotion_counts,
    }


@app.get("/admin/overview", tags=["admin"])
def admin_privacy_filtered_overview(
    db: Session = Depends(get_session),
    user: User = Depends(require_admin),
) -> dict[str, Any]:
    """Return strict k>=5 anonymized department & feedback aggregates without user-level records or text."""
    del user
    users = db.scalars(select(User)).all()
    logs = db.scalars(select(MoodLog).order_by(MoodLog.created_at.desc())).all()
    feedback_rows = db.scalars(select(UserFeedback).order_by(UserFeedback.id.desc())).all()

    user_dept: dict[int, str] = {}
    for u in users:
        prof = u.profile_details or {}
        if isinstance(prof, dict) and prof.get("department"):
            user_dept[u.id] = str(prof["department"])

    dept_buckets: dict[str, list[MoodLog]] = {}
    for log in logs:
        src = log.source_name or ""
        dept = user_dept.get(log.user_id, "General")
        if "[" in src and "]" in src:
            parsed = src.split("[", 1)[1].split("]", 1)[0].strip()
            if parsed:
                dept = parsed
        dept_buckets.setdefault(dept, []).append(log)

    department_aggregates = [
        {"department": dept, **_aggregate_mood_bucket(bucket)}
        for dept, bucket in sorted(dept_buckets.items())
    ]

    fb_distinct_users = {fb.user_id for fb in feedback_rows if fb.user_id is not None}
    fb_suppressed = len(fb_distinct_users) < K_ANONYMITY_MIN
    acc_n = 0
    rej_n = 0
    grouped_fb: dict[tuple[str, str], int] = {}
    for fb in feedback_rows:
        dec = str(fb.accepted_or_rejected or "").lower()
        if dec == "accepted":
            acc_n += 1
        elif dec == "rejected":
            rej_n += 1
        rd = fb.report_data if isinstance(fb.report_data, dict) else {}
        practice = str(rd.get("title") or rd.get("practice") or "Care Suggestion")
        grouped_fb[(practice, dec)] = grouped_fb.get((practice, dec), 0) + 1

    fb_items = (
        [
            {"practice": practice, "decision": decision, "count": count}
            for (practice, decision), count in sorted(grouped_fb.items(), key=lambda x: x[1], reverse=True)
            if count >= K_ANONYMITY_MIN
        ]
        if not fb_suppressed
        else []
    )

    return {
        "total_users": len(users),
        "k_anonymity_min": K_ANONYMITY_MIN,
        "overall_aggregate": _aggregate_mood_bucket(logs),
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
            "items": fb_items,
        },
        "database_status": get_database_status(),
    }


@app.get("/admin/telemetry", tags=["admin"])
def admin_endpoint_telemetry(
    db: Session = Depends(get_session),
    user: User = Depends(require_admin),
) -> dict[str, Any]:
    """Return real per-endpoint invocation counts and latency stats from persisted api_logs."""
    del user
    rows = db.execute(
        select(
            ApiLog.method,
            ApiLog.endpoint,
            func.count(ApiLog.id).label("invocations"),
            func.avg(ApiLog.latency_ms).label("avg_latency_ms"),
        )
        .group_by(ApiLog.method, ApiLog.endpoint)
        .order_by(func.count(ApiLog.id).desc())
    ).all()
    items = [
        {
            "method": row.method,
            "endpoint": row.endpoint,
            "invocations": int(row.invocations),
            "avg_latency_ms": round(float(row.avg_latency_ms or 0.0), 1),
        }
        for row in rows
    ]
    return {"endpoints": items, "database_status": get_database_status()}


@app.post("/admin/users/{target_user_id}/role", tags=["admin"])
def update_user_role_endpoint(
    target_user_id: int,
    payload: RoleUpdateRequest,
    db: Session = Depends(get_session),
    admin_user: User = Depends(require_admin),
) -> dict[str, Any]:
    """Allow an administrator to update another user's role safely."""
    target = db.scalar(select(User).where(User.id == target_user_id))
    if target is None:
        raise HTTPException(status_code=404, detail="User not found.")
    if target.id == admin_user.id and payload.role != "admin":
        raise HTTPException(status_code=400, detail="You cannot revoke your own active administrator role.")
    target.role = normalize_role(payload.role)
    db.commit()
    db.refresh(target)
    _log_audit(
        db,
        admin_user,
        "ADMIN_ROLE_UPDATE",
        f"Updated user #{target.id} ({target.email}) role to {target.role}",
    )
    return {"id": target.id, "email": target.email, "role": target.role}


@app.post("/feedback", response_model=FeedbackResponse, tags=["database"])
def submit_feedback(
    payload: FeedbackRequest,
    db: Session = Depends(get_session),
    user: User = Depends(current_user),
) -> FeedbackResponse:
    """Store validated user feedback for recommendations after verifying recommendation ownership."""
    decision = payload.accepted_or_rejected.strip().lower()
    if payload.recommendation_id is not None:
        rec = db.scalar(select(Recommendation).where(Recommendation.id == payload.recommendation_id))
        if rec is None:
            raise HTTPException(status_code=404, detail="Recommendation not found.")
        if rec.user_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You cannot submit feedback for another user's recommendation.",
            )

    raw_rd = payload.report_data if isinstance(payload.report_data, dict) else {}
    safe_rd: dict[str, Any] = {}
    for allowed_key in ("title", "practice", "category", "dominant_emotion", "decline_reason", "department", "comment"):
        if allowed_key in raw_rd and raw_rd[allowed_key] is not None:
            safe_rd[allowed_key] = str(raw_rd[allowed_key])[:300]

    feedback_record = UserFeedback(
        recommendation_id=payload.recommendation_id,
        user_id=user.id,
        report_data=safe_rd,
        accepted_or_rejected=decision,
        timestamp=utc_now(),
    )
    db.add(feedback_record)
    db.commit()
    db.refresh(feedback_record)
    action_code = "RECOMMENDATION_ACCEPT" if decision == "accepted" else "RECOMMENDATION_REJECT"
    rec_title = str(safe_rd.get("title") or "Care suggestion")
    _log_audit(db, user, action_code, f"{decision}: {rec_title}")
    return FeedbackResponse(
        id=feedback_record.id,
        recommendation_id=feedback_record.recommendation_id,
        user_id=feedback_record.user_id,
        report_data=feedback_record.report_data,
        accepted_or_rejected=feedback_record.accepted_or_rejected,
        timestamp=feedback_record.timestamp,
    )


@app.get("/database/entities", response_model=DatabaseEntitiesResponse, tags=["admin"])
def get_all_database_entities(
    db: Session = Depends(get_session),
    user: User = Depends(require_admin),
) -> DatabaseEntitiesResponse:
    """Return user role directory plus strictly anonymized & k>=5 suppressed organizational entities."""
    del user
    users_rows = db.scalars(select(User).order_by(User.id.asc())).all()
    rec_rows = db.scalars(select(Recommendation).order_by(Recommendation.id.desc())).all()
    audit_rows = db.scalars(select(AuditTrail).order_by(AuditTrail.id.desc())).all()
    feedback_rows = db.scalars(select(UserFeedback).order_by(UserFeedback.id.desc())).all()
    reports_rows = db.scalars(select(ReportRecord).order_by(ReportRecord.id.desc())).all()

    rec_distinct = len({r.user_id for r in rec_rows if r.user_id is not None})
    fb_distinct = len({f.user_id for f in feedback_rows if f.user_id is not None})
    rep_distinct = len({rep.user_id for rep in reports_rows if rep.user_id is not None})

    anonymized_audits = []
    for a in audit_rows:
        act = str(getattr(a, "action", "JOURNAL_ANALYSIS") or "JOURNAL_ANALYSIS")
        is_admin_act = act in {"ADMIN_LOGIN", "ADMIN_ROLE_UPDATE"}
        anonymized_audits.append(
            AuditTrailResponse(
                id=a.id,
                user_id=None,
                username=a.username if is_admin_act else "Employee (Anonymized)",
                action=act,
                journal_id=None,
                recommendation=(
                    a.recommendation
                    if is_admin_act or act.startswith("RECOMMENDATION_") or act == "JOURNAL_ANALYSIS"
                    else act.replace("_", " ").title()
                ),
                timestamp=a.timestamp if is_admin_act else a.timestamp.replace(hour=0, minute=0, second=0, microsecond=0),
            )
        )

    return DatabaseEntitiesResponse(
        # Role-only directory: names and emails are removed to protect employee PII.
        # Administrators can see role distribution without accessing individual identities.
        users=[
            UserInfoResponse(
                id=u.id,
                name="[Redacted]",
                email="[Redacted]",
                role=normalize_role(getattr(u, "role", None)),
                profile_details={},
                created_at=u.created_at.replace(hour=0, minute=0, second=0, microsecond=0),
            )
            for u in users_rows
        ],
        journal_entries=[],
        recommendations=(
            [
                RecommendationRecordResponse(
                    id=r.id,
                    user_id=None,
                    title=r.title,
                    category=r.category,
                    urgency=r.urgency,
                    summary=r.summary,
                    report_data=_redact_report_payload(r.report_data),
                    created_at=r.created_at.replace(hour=0, minute=0, second=0, microsecond=0),
                )
                for r in rec_rows
            ]
            if rec_distinct >= K_ANONYMITY_MIN
            else []
        ),
        audit_trails=anonymized_audits,
        user_feedback=(
            [
                FeedbackResponse(
                    id=f.id,
                    recommendation_id=None,
                    user_id=None,
                    report_data=_redact_report_payload(f.report_data),
                    accepted_or_rejected=f.accepted_or_rejected,
                    timestamp=f.timestamp.replace(hour=0, minute=0, second=0, microsecond=0),
                )
                for f in feedback_rows
            ]
            if fb_distinct >= K_ANONYMITY_MIN
            else []
        ),
        reports=(
            [
                ReportRecordResponse(
                    id=rep.id,
                    user_id=None,
                    username="Anonymous Member",
                    timestamp=rep.timestamp.replace(hour=0, minute=0, second=0, microsecond=0),
                    report_data=_redact_report_payload(rep.report_data),
                )
                for rep in reports_rows
            ]
            if rep_distinct >= K_ANONYMITY_MIN
            else []
        ),
    )





