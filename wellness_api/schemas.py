"""Request and response validation models for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("name")
    @classmethod
    def trim_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name is required.")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class GoogleAuthRequest(BaseModel):
    id_token: str = Field(min_length=20, max_length=4096)


class UserResponse(BaseModel):
    id: int
    name: str
    email: EmailStr
    role: str = "employee"


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    source_name: str = Field(default="Direct Entry", max_length=255)

    @field_validator("text")
    @classmethod
    def trim_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text cannot be empty.")
        return value


class ActionPathResponse(BaseModel):
    title: str
    duration: str
    description: str
    steps: list[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    title: str
    category: str = "Well-Being"
    urgency: str = "Low"
    summary: str = ""
    action_items: list[str] = Field(default_factory=list)
    action_paths: list[ActionPathResponse] = Field(default_factory=list)
    is_crisis: bool = False


class AnalysisResponse(BaseModel):
    id: int
    created_at: datetime
    input_summary: dict[str, Any]
    original_text: str
    cleaned_text: str
    processed_text: str
    tokens: list[str]
    sentiment_scores: dict[str, float]
    sentiment_label: str
    counts: dict[str, int]
    vader_input_text: str
    dominant_emotion: str
    emotion_method: str
    emotion_scores: dict[str, float]
    recommendations: RecommendationResponse
    recommendation_id: int | None = None


class HistoryEntry(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    source_type: str
    source_name: str
    original_text: str
    cleaned_text: str
    processed_text: str
    vader_input_text: str
    tokens: list[str]
    counts: dict[str, int]
    sentiment_label: str
    neg_score: float
    neu_score: float
    pos_score: float
    compound_score: float
    dominant_emotion: str
    emotion_method: str
    emotion_scores: dict[str, float]
    created_at: datetime
    recommendation: RecommendationResponse | None = None


class HistoryResponse(BaseModel):
    items: list[HistoryEntry]
    total: int
    limit: int
    offset: int


class MessageResponse(BaseModel):
    message: str


class CompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class TeamBurnoutRequest(BaseModel):
    entries: list[dict[str, Any]] = Field(default_factory=list)
    scenario: str = Field(default="balanced")
    days: int = Field(default=14, ge=3, le=90)
    team_size: int = Field(default=8, ge=2, le=50)


class MoodFoodPlanRequest(BaseModel):
    emotion: str = Field(default="neutral", max_length=50)
    dietary_preference: str = Field(default="any", max_length=20)


class RecommendRequest(BaseModel):
    emotion: str = Field(default="neutral", max_length=50)
    sentiment_label: str = Field(default="neutral", max_length=20)
    compound: float = Field(default=0.0, ge=-1.0, le=1.0)
    text: str = Field(default="", max_length=10000)


class FeedbackRequest(BaseModel):
    recommendation_id: int | None = Field(default=None, ge=1)
    report_data: dict[str, Any] = Field(default_factory=dict)
    accepted_or_rejected: str = Field(default="accepted", max_length=32)

    @field_validator("accepted_or_rejected")
    @classmethod
    def validate_decision(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized not in {"accepted", "rejected"}:
            raise ValueError("accepted_or_rejected must be 'accepted' or 'rejected'.")
        return normalized


class FeedbackResponse(BaseModel):
    id: int
    recommendation_id: int | None
    user_id: int | None
    report_data: dict[str, Any]
    accepted_or_rejected: str
    timestamp: datetime


class JournalEntryResponse(BaseModel):
    id: int
    user_id: int
    journal_text: str
    timestamp: datetime


class RecommendationRecordResponse(BaseModel):
    id: int
    user_id: int | None
    title: str
    category: str
    urgency: str
    summary: str
    report_data: dict[str, Any]
    created_at: datetime


class AuditTrailResponse(BaseModel):
    id: int
    user_id: int | None
    username: str
    action: str = "JOURNAL_ANALYSIS"
    journal_id: int | None
    recommendation: str
    timestamp: datetime


class RoleUpdateRequest(BaseModel):
    role: str = Field(pattern="^(employee|admin)$")


class ReportRecordResponse(BaseModel):
    id: int
    user_id: int | None
    username: str
    timestamp: datetime
    report_data: dict[str, Any]


class UserInfoResponse(BaseModel):
    id: int
    name: str
    email: str
    role: str = "employee"
    profile_details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class DatabaseEntitiesResponse(BaseModel):
    users: list[UserInfoResponse]
    journal_entries: list[JournalEntryResponse]
    recommendations: list[RecommendationRecordResponse]
    audit_trails: list[AuditTrailResponse]
    user_feedback: list[FeedbackResponse]
    reports: list[ReportRecordResponse]




