"""
Pydantic models for request/response schemas.
"""
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


# ── Shared ─────────────────────────────────────────────────────

class AzureCredentials(BaseModel):
    """Optional override for Azure OpenAI credentials."""
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    deployment: Optional[str] = None
    api_version: Optional[str] = None


# ── Extraction ─────────────────────────────────────────────────

class ExtractionRequest(BaseModel):
    """Extract findings from one or more reports."""
    reports: List[str] = Field(..., description="List of radiology report texts")
    method: str = Field(
        default="rule",
        description="Extraction method: 'rule', 'gpt', or 'both'",
    )
    azure: Optional[AzureCredentials] = None


class ExtractionResult(BaseModel):
    report: str
    findings_rule: Optional[List[str]] = None
    findings_gpt: Optional[List[str]] = None


class ExtractionResponse(BaseModel):
    results: List[ExtractionResult]
    method: str
    count: int


# ── Bias Analysis ──────────────────────────────────────────────

class AnalysisRecord(BaseModel):
    """A single record with ground truth and generated findings."""
    gt_findings: List[str] = Field(..., description="Ground truth CheXpert labels")
    generated_findings: List[str] = Field(..., description="Model-predicted CheXpert labels")
    generated_report: Optional[str] = Field(None, description="Raw report text (needed for re-extraction)")
    image_path: Optional[str] = None


class AnalysisRequest(BaseModel):
    """Run bias analysis on a dataset."""
    data: List[AnalysisRecord] = Field(..., description="Records with GT and generated findings")
    extraction_method: str = Field(
        default="none",
        description="'none' (use provided findings), 'rule', 'gpt', or 'both'",
    )
    run_extended: bool = Field(default=True, description="Run extended 7-phase analysis")
    azure: Optional[AzureCredentials] = None


class BiasRow(BaseModel):
    cluster: str
    when_gt_has: str
    model_falsely_adds: str
    cond_n: int
    cond_fp: int
    bias_rate: float
    ci_95_lo: float
    ci_95_hi: float
    baseline_n: int
    baseline_fp: int
    baseline_rate: float
    amplification: Optional[float] = None
    p_value: Optional[float] = None
    significance: str


class AnalysisResponse(BaseModel):
    basic: List[BiasRow]
    extended: Optional[Dict] = None
    record_count: int
    extraction_method: str
    warnings: Optional[List[str]] = None


# ── Full Pipeline ──────────────────────────────────────────────

class PipelineRecord(BaseModel):
    """Input for the full pipeline: GT + raw report text."""
    gt_findings: List[str] = Field(..., description="Ground truth CheXpert labels")
    generated_report: str = Field(..., description="Model-generated report text")
    image_path: Optional[str] = None


class PipelineRequest(BaseModel):
    """Full pipeline: extract findings from reports, then run bias analysis."""
    data: List[PipelineRecord]
    extraction_method: str = Field(
        default="rule",
        description="'rule', 'gpt', or 'both'",
    )
    run_extended: bool = Field(default=True)
    azure: Optional[AzureCredentials] = None


class PipelineResponse(BaseModel):
    """Results keyed by extraction method."""
    results: Dict[str, AnalysisResponse]
    extraction_details: Optional[List[ExtractionResult]] = None
