"""Pydantic v2 request and response schemas for the FedMML ESI Ordinal Web API."""

from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1, description="Model identifier from /api/v1/registry")
    payload: dict[str, Any] = Field(..., description="Raw patient encounter input matching FedMML schema")


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_model_id: str = Field(..., min_length=1, description="Primary model identifier")
    payload: dict[str, Any] = Field(..., description="Raw patient encounter input matching FedMML schema")


class TopScoreItem(BaseModel):
    esi_level: int
    score: float


class ReviewAssessment(BaseModel):
    status: str
    label: str
    reasons: list[str]
    top_two: list[TopScoreItem]
    decision_rule_shifted: bool
    score_margin: float
    minimum_margin: Optional[float] = None
    threshold_selected_on: Optional[str] = None
    probability_calibrated: bool
    clinical_cutoff: bool


class EmergencyReport(BaseModel):
    esi_level: int
    priority: str
    recommendation: str


class CascadeStep(BaseModel):
    stage: int
    name: str
    clinical_question: str
    probability: float
    threshold: float
    status: str
    verdict: str
    feature_count: int
    signals: list[str] = Field(default_factory=list)


class CascadeTrace(BaseModel):
    predicted_esi: int
    probabilities: dict[str, float]
    expected_clinical_costs: dict[str, float]
    steps: list[CascadeStep]


class PredictResponse(BaseModel):
    model_id: str
    model_label: str
    is_ordinal: bool = False
    uses_labs: bool
    uses_complaint_stage4: bool = False
    predicted_esi: int
    scores: dict[str, float]
    expected_clinical_costs: dict[str, float] = Field(default_factory=dict)
    cascade_trace: Optional[CascadeTrace] = None
    missing_fields: list[str]
    ignored_fields: list[str]
    out_of_training_range_fields: list[str]
    probability_calibrated: bool
    review: ReviewAssessment
    emergency_report: Optional[EmergencyReport] = None
    payload: dict[str, Any]
    created_at_utc: str
    demo_version: str


class ConsensusSummary(BaseModel):
    consensus_esi: int
    agreement_count: int
    total_models: int
    unanimous: bool


class CompareResponse(BaseModel):
    primary: PredictResponse
    comparisons: list[PredictResponse]
    consensus: ConsensusSummary
    created_at_utc: str
    demo_version: str


class BatchRowResult(BaseModel):
    row_index: int
    ok: bool
    error: Optional[str] = None
    predicted_esi: Optional[int] = None
    scores: Optional[dict[str, float]] = None
    review_status: Optional[str] = None
    review_reasons: list[str] = Field(default_factory=list)
    decision_rule_shifted: Optional[bool] = None
    emergency_priority: Optional[str] = None
    missing_fields: list[str] = Field(default_factory=list)


class BatchResponse(BaseModel):
    model_id: str
    model_label: str
    uses_labs: bool
    total_rows: int
    succeeded_rows: int
    failed_rows: int
    review_required_rows: int
    esi_distribution: dict[str, int]
    stripped_forbidden_columns: list[str]
    ignored_extra_columns: list[str]
    rows: list[BatchRowResult]
    created_at_utc: str
    demo_version: str
