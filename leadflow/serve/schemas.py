"""Request and response bodies of the scoring service. A lead is sent as its feature row (the
columns `features.features_asof(..., level="lead")` returns); every feature is optional, and what is
missing or cannot be right (a negative age, a flag above 1) is scored as missing and
reported in `warnings`, so one odd lead does not cost its batch."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class LeadFeatures(BaseModel):
    model_config = ConfigDict(extra="ignore")

    lead_id: str
    account_id: str | None = None
    lead_source: str | None = None
    role_family: str | None = Field(None, description="role read from the job title; missing or 'unknown' when there is none")
    naics2: str | None = None
    log_employees: float | None = None
    lead_age_days: float | None = None
    legacy_points: float | None = None
    sessions_4w: float | None = None
    sessions_13w: float | None = None
    pricing_4w: float | None = None
    pricing_13w: float | None = None
    docs_13w: float | None = None
    demo_trial_13w: float | None = None
    map_visits_13w: float | None = None
    email_clicks_13w: float | None = None
    email_opens_13w: float | None = None
    forms_13w: float | None = None
    webinars_13w: float | None = None
    downloads_13w: float | None = None
    active_13w: float | None = None
    days_since_touch: float | None = Field(None, description="missing when the lead has not engaged in 13 weeks")
    account_calls_13w: float | None = None
    customer: float | None = None
    open_opp: float | None = None


class ScoreResponse(BaseModel):
    lead_id: str
    score: float = Field(description="chance of an opportunity on the lead's account within 90 days")
    account_score: float = Field(description="highest lead score known for the account")
    reasons: list[str]
    model_version: str
    warnings: list[str]


class BatchRequest(BaseModel):
    leads: list[LeadFeatures] = Field(max_length=5000)


class BatchResponse(BaseModel):
    results: list[ScoreResponse]
