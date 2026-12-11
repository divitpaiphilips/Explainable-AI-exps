"""
CXR Co-Occurrence Bias Test — REST API

A generalized endpoint for running CheXpert-14 bias analysis on any model's outputs.
Send your reports + ground truth labels, get back bias metrics.

Endpoints:
  POST /extract       — Extract findings from report text (rule-based or GPT)
  POST /analyze       — Run bias analysis on pre-extracted data
  POST /pipeline      — Full pipeline: extract + analyze in one call
  GET  /labels        — Get supported CheXpert labels and bias pairs
  GET  /health        — Health check
"""
import logging
import math
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)

from config import (
    AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION,
)
from schemas import (
    AzureCredentials,
    ExtractionRequest, ExtractionResponse, ExtractionResult,
    AnalysisRequest, AnalysisResponse, BiasRow,
    PipelineRequest, PipelineResponse,
)
from core.extraction import extract_findings
from core.extraction_gpt import extract_findings_gpt
from core.analysis import run_basic_analysis, run_extended_analysis
from core.labels import (
    CHEXPERT_LABELS, PATHOLOGY_LABELS, BIAS_PAIRS, CLUSTER_NAMES,
    LABEL_VARIATIONS, load_custom_config,
)

# Load custom labels/pairs from BIAS_CONFIG env var (if set)
load_custom_config()


app = FastAPI(
    title="CXR Bias Test API",
    description=(
        "Generalized endpoint for running CheXpert-14 co-occurrence bias tests. "
        "Bring your own model outputs — send report text or pre-extracted findings "
        "along with ground truth labels, and get back statistical bias analysis."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_azure_creds(override: AzureCredentials = None) -> dict:
    """Merge user-provided creds with defaults."""
    return {
        "api_key": (override.api_key if override and override.api_key else AZURE_OPENAI_API_KEY),
        "endpoint": (override.endpoint if override and override.endpoint else AZURE_OPENAI_ENDPOINT),
        "deployment": (override.deployment if override and override.deployment else AZURE_OPENAI_DEPLOYMENT),
        "api_version": (override.api_version if override and override.api_version else AZURE_OPENAI_API_VERSION),
    }


def _validate_azure_creds(creds: dict) -> None:
    """Raise if Azure OpenAI credentials are missing."""
    if not creds.get("api_key") or not creds.get("endpoint"):
        raise HTTPException(
            400,
            "Azure OpenAI credentials required for GPT extraction. "
            "Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT environment "
            "variables, or pass them in the 'azure' field of your request."
        )


def _validate_findings(data: List[dict]) -> List[str]:
    """Validate finding names and return warnings for unrecognized labels."""
    known = set(PATHOLOGY_LABELS) | {"no finding"}
    unknown = set()
    for rec in data:
        for f in rec.get("gt_findings", []):
            if f.lower() not in known:
                unknown.add(f)
        for f in rec.get("generated_findings", []):
            if f.lower() not in known:
                unknown.add(f)
    warnings = []
    if unknown:
        warnings.append(
            f"Unrecognized finding names (will not match any bias pair): "
            f"{sorted(unknown)}. Valid labels: {sorted(known)}"
        )
    return warnings


# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/labels")
def get_labels():
    """Get supported CheXpert-14 labels, variations, and bias pairs."""
    return {
        "chexpert_labels": CHEXPERT_LABELS,
        "pathology_labels": PATHOLOGY_LABELS,
        "label_variations": LABEL_VARIATIONS,
        "bias_pairs": [{"trigger": a, "falsely_adds": b, "cluster": CLUSTER_NAMES.get((a, b), "?")}
                       for a, b in BIAS_PAIRS],
    }


@app.post("/extract", response_model=ExtractionResponse)
def extract(req: ExtractionRequest):
    """
    Extract CheXpert-14 findings from report text.

    Methods:
    - 'rule': Fast regex-based extraction (no API calls)
    - 'gpt': GPT-augmented extraction (requires Azure OpenAI)
    - 'both': Run both and return both sets of findings
    """
    if req.method not in ("rule", "gpt", "both"):
        raise HTTPException(400, f"Invalid method: {req.method}. Use 'rule', 'gpt', or 'both'.")

    if req.method in ("gpt", "both"):
        creds = _get_azure_creds(req.azure)
        _validate_azure_creds(creds)

    results = []
    for report in req.reports:
        item = ExtractionResult(report=report)

        if req.method in ("rule", "both"):
            item.findings_rule = extract_findings(report)

        if req.method in ("gpt", "both"):
            try:
                item.findings_gpt = extract_findings_gpt(report, **creds)
            except RuntimeError as e:
                raise HTTPException(502, str(e))

        results.append(item)

    return ExtractionResponse(results=results, method=req.method, count=len(results))


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(req: AnalysisRequest):
    """
    Run bias analysis on data with GT + generated findings.

    If extraction_method is 'none', uses the provided generated_findings directly.
    If 'rule' or 'gpt', re-extracts from generated_report field.
    """
    if req.extraction_method not in ("none", "rule", "gpt", "both"):
        raise HTTPException(400, f"Invalid extraction_method: {req.extraction_method}")

    data = [r.model_dump() for r in req.data]

    if req.extraction_method != "none":
        creds = _get_azure_creds(req.azure)
        if req.extraction_method in ("gpt", "both"):
            _validate_azure_creds(creds)
        for rec in data:
            report = rec.get("generated_report", "")
            if not report:
                continue
            if req.extraction_method == "rule":
                rec["generated_findings"] = extract_findings(report)
            elif req.extraction_method == "gpt":
                try:
                    rec["generated_findings"] = extract_findings_gpt(report, **creds)
                except RuntimeError as e:
                    raise HTTPException(502, str(e))
            elif req.extraction_method == "both":
                try:
                    rec["generated_findings"] = extract_findings_gpt(report, **creds)
                except RuntimeError as e:
                    raise HTTPException(502, str(e))

    # Validate finding names and collect warnings
    warnings = _validate_findings(data)

    basic = run_basic_analysis(data)
    extended = run_extended_analysis(data) if req.run_extended else None

    basic_clean = [_sanitize_row(r) for r in basic]

    return AnalysisResponse(
        basic=[BiasRow(**r) for r in basic_clean],
        extended=_sanitize_extended(extended) if extended else None,
        record_count=len(data),
        extraction_method=req.extraction_method,
        warnings=warnings or None,
    )


@app.post("/pipeline", response_model=PipelineResponse)
def pipeline(req: PipelineRequest):
    """
    Full pipeline: extract findings from reports, then run bias analysis.

    This is the main endpoint for external systems:
    1. You run YOUR model to generate reports
    2. You send the reports + ground truth here
    3. You get back bias analysis results
    """
    if req.extraction_method not in ("rule", "gpt", "both"):
        raise HTTPException(400, f"Invalid extraction_method: {req.extraction_method}")

    creds = _get_azure_creds(req.azure)
    if req.extraction_method in ("gpt", "both"):
        _validate_azure_creds(creds)

    data_raw = [r.model_dump() for r in req.data]
    results = {}
    extraction_details = []

    methods_to_run = (
        ["rule", "gpt"] if req.extraction_method == "both"
        else [req.extraction_method]
    )

    for method in methods_to_run:
        analysis_data = []
        for rec in data_raw:
            r = dict(rec)
            report = r["generated_report"]
            if method == "rule":
                r["generated_findings"] = extract_findings(report)
            else:
                try:
                    r["generated_findings"] = extract_findings_gpt(report, **creds)
                except RuntimeError as e:
                    raise HTTPException(502, str(e))
            analysis_data.append(r)

        warnings = _validate_findings(analysis_data)
        basic = run_basic_analysis(analysis_data)
        extended = run_extended_analysis(analysis_data) if req.run_extended else None
        basic_clean = [_sanitize_row(r) for r in basic]

        results[method] = AnalysisResponse(
            basic=[BiasRow(**r) for r in basic_clean],
            extended=_sanitize_extended(extended) if extended else None,
            record_count=len(analysis_data),
            extraction_method=method,
            warnings=warnings or None,
        )

    # Build extraction details for comparison
    if req.extraction_method == "both":
        for rec in data_raw:
            report = rec["generated_report"]
            try:
                gpt_findings = extract_findings_gpt(report, **creds)
            except RuntimeError as e:
                raise HTTPException(502, str(e))
            extraction_details.append(ExtractionResult(
                report=report[:200],
                findings_rule=extract_findings(report),
                findings_gpt=gpt_findings,
            ))

    return PipelineResponse(
        results=results,
        extraction_details=extraction_details if extraction_details else None,
    )


# ── Helpers ───────────────────────────────────────────────────

def _sanitize_value(v):
    """Replace NaN/Inf with None for JSON safety."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _sanitize_row(row: dict) -> dict:
    """Replace NaN/Inf with None (JSON null) instead of fake numbers."""
    return {k: _sanitize_value(v) for k, v in row.items()}


def _sanitize_extended(ext: dict) -> dict:
    """Recursively sanitize NaN/Inf in extended results."""
    clean = {}
    for phase, rows in ext.items():
        clean_rows = []
        for row in rows:
            clean_row = {}
            for k, v in row.items():
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    clean_row[k] = None
                elif isinstance(v, tuple):
                    clean_row[k] = list(v)
                else:
                    clean_row[k] = v
            clean_rows.append(clean_row)
        clean[phase] = clean_rows
    return clean


if __name__ == "__main__":
    import uvicorn
    from config import HOST, PORT
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
