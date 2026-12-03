"""GlaucoScan AI API — request/response schemas."""

from typing import List, Optional

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description="'glaucoma' or 'normal'")
    confidence: float = Field(..., ge=0, le=100, description="Softmax confidence, %")
    predictive_entropy: float = Field(..., description="Total predictive uncertainty (nats)")
    epistemic_uncertainty: float = Field(..., description="MC-Dropout epistemic uncertainty component")
    triage_flag: str = Field(..., description="CONFIDENT | AMBIGUOUS | HIGH_EPISTEMIC_UNCERTAINTY")
    cdr: Optional[float] = Field(None, description="Cup-to-disc ratio, if segmentation model available")
    cdr_interpretation: Optional[str] = None
    model_version: str
    request_id: str


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]
    n_processed: int
    n_failed: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
