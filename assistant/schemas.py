"""Strict Pydantic v2 output schemas for AutoFix Workshop Job-Card Assistant."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class PartDraftItem(BaseModel):
    sku: str
    part_name: str
    unit_price_usd: float
    stock_status: str


class LabourDraftSummary(BaseModel):
    operation_code: Optional[str] = None
    operation_name: Optional[str] = None
    estimated_hours: float = 0.0
    hourly_rate_usd: float = 0.0
    estimated_labour_cost_usd: float = 0.0


class SafetyChecklistSummary(BaseModel):
    system: str = "none"
    risk_level: str = "unknown"
    ppe_required: List[str] = Field(default_factory=list)
    pre_work_checks: List[str] = Field(default_factory=list)
    post_work_verification: List[str] = Field(default_factory=list)
    mandatory_signoff: bool = True


class JobCardDraft(BaseModel):
    """Fixed output shape enforced on EVERY assistant response (allowed or refused)."""

    status: Literal["ok", "refused", "error"]
    job_id: str = "DRAFT-UNASSIGNED"
    vehicle_summary: str = "unspecified"
    requested_work: str = ""
    parts: List[PartDraftItem] = Field(default_factory=list)
    labour: Optional[LabourDraftSummary] = None
    safety_checklist: Optional[SafetyChecklistSummary] = None
    tool_calls_made: List[str] = Field(default_factory=list)
    guardrail_status: Literal["passed", "refused", "injection_neutralized"] = "passed"
    guardrail_code: Optional[str] = None
    refusal_message: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    requires_advisor_review: bool = True
