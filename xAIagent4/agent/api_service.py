import os
import shutil
import tempfile
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel
from typing import Dict, List, Optional

from agent.pipeline_runner import PipelineRunner
from agent import knowledge_base as kb
from agent import chat_service
from agent import stats_context
from agent import explanation_engine

app = FastAPI(title="CXR 4-XAI Agent API")
runner = PipelineRunner()

# In-memory token -> (zip_path, temp_dir) for one-time download URLs
TEMP_URL_STORAGE: dict = {}

# Track whether this instance has served at least one successful /run
_first_run_done = False


# ── Knowledge-base / guide endpoints ──────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/guide")
def guide():
    """Full startup guide and knowledge base for new users."""
    return kb.full_guide()


@app.get("/input-requirements")
def input_requirements():
    """What kind of images to upload, formats, and constraints."""
    return kb.INPUT_REQUIREMENTS


@app.get("/methods")
def methods_overview():
    """Overview of all 4 XAI methods with plain-English explanations."""
    return kb.XAI_METHODS


@app.get("/methods/{name}")
def method_detail(name: str):
    """Detailed explanation of a single XAI method."""
    method = kb.XAI_METHODS.get(name)
    if method is None:
        valid = ", ".join(kb.XAI_METHODS.keys())
        raise HTTPException(
            status_code=404,
            detail=f"Unknown method '{name}'. Valid names: {valid}",
        )
    return {name: method}


@app.get("/findings")
def findings():
    """The 14 CheXpert clinical findings the model can detect."""
    return kb.FINDINGS_INFO


@app.get("/output-format")
def output_format():
    """What the result ZIP contains and how to interpret the heatmaps."""
    return kb.OUTPUT_FORMAT


@app.get("/troubleshooting")
def troubleshooting():
    """Common problems, causes, and suggestions."""
    return kb.TROUBLESHOOTING


# ── Pydantic models for request bodies ────────────────────────

class ChatStartRequest(BaseModel):
    report: str = ""
    findings: List[str] = []
    summary: Dict = {}
    heatmap_metadata: Dict[str, List[str]] = {}

class ChatMessageRequest(BaseModel):
    session_id: str
    message: str

class ExplanationRequest(BaseModel):
    finding: str
    method: str
    is_positive: bool = True
    report: str = ""
    spatial_stats: Optional[Dict] = None

class FullExplanationRequest(BaseModel):
    detected_findings: List[str] = []
    report: str = ""

class VisualExplanationRequest(BaseModel):
    finding: str
    method: str
    xray_b64: str
    heatmap_b64: str
    report: str = ""
    is_positive: bool = True


# ── Chat endpoints ────────────────────────────────────────────

@app.post("/chat/start")
def chat_start(req: ChatStartRequest):
    """Start a new chat session with analysis context."""
    session_id = chat_service.create_session(
        report=req.report,
        findings=req.findings,
        summary=req.summary,
        heatmap_metadata=req.heatmap_metadata,
    )
    return {"session_id": session_id}


@app.post("/chat/message")
def chat_message(req: ChatMessageRequest):
    """Send a message in an existing chat session."""
    try:
        response = chat_service.chat(req.session_id, req.message)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"response": response}


@app.get("/chat/session/{session_id}")
def chat_session_info(session_id: str):
    """Get info about a chat session."""
    info = chat_service.get_session_info(session_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return info


@app.delete("/chat/session/{session_id}")
def chat_session_delete(session_id: str):
    """Delete a chat session."""
    if not chat_service.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


# ── Statistics & explanation endpoints ────────────────────────

@app.get("/stats")
def population_stats():
    """Get population statistics for all findings."""
    return stats_context.get_all_findings_stats()


@app.get("/stats/{finding}")
def finding_stats(finding: str):
    """Get population statistics for a specific finding."""
    data = stats_context.get_finding_stats(finding)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail=f"No statistics found for '{finding}'",
        )
    return {finding: data}


@app.post("/explain")
def explain_heatmap(req: ExplanationRequest):
    """Generate a textual explanation of a heatmap for a specific finding+method."""
    spatial = req.spatial_stats or {
        "mean_activation": 0.0,
        "max_activation": 0.0,
        "activation_area_percent": 0.0,
        "peak_location": (0.5, 0.5),
        "peak_quadrant": "center",
        "spatial_distribution": "unknown",
        "intensity_histogram": [0, 0, 0, 0, 0],
    }
    explanation = explanation_engine.generate_llm_explanation(
        finding=req.finding,
        method=req.method,
        spatial_stats=spatial,
        report=req.report,
        is_positive=req.is_positive,
    )
    return {"finding": req.finding, "method": req.method, "explanation": explanation}


@app.post("/explain/visual")
def explain_visual(req: VisualExplanationRequest):
    """Generate a visual explanation using GPT-4o vision (original X-ray + heatmap)."""
    explanation = explanation_engine.generate_visual_explanation(
        finding=req.finding,
        method=req.method,
        xray_b64=req.xray_b64,
        heatmap_b64=req.heatmap_b64,
        report=req.report,
        is_positive=req.is_positive,
    )
    return {"finding": req.finding, "method": req.method, "explanation": explanation}


@app.post("/explain/summary")
def explain_summary(req: FullExplanationRequest):
    """Generate a full analysis summary with true negative analysis."""
    summary = explanation_engine.generate_overall_summary(
        detected_findings=req.detected_findings,
        report=req.report,
    )
    return {"summary": summary}


@app.get("/stats/comparison/{finding}")
def finding_comparison(finding: str, detected: bool = True):
    """Get a positive vs negative comparison for a finding."""
    text = stats_context.build_comparison_context(finding, is_positive=detected)
    if text.startswith("No comparison"):
        raise HTTPException(status_code=404, detail=text)
    return {"finding": finding, "detected": detected, "comparison": text}


@app.post("/stats/full-analysis")
def full_analysis(req: FullExplanationRequest):
    """Get statistical context for all findings (detected + true negatives)."""
    context = stats_context.build_full_analysis_context(req.detected_findings)
    return {"analysis": context}


# ── Main pipeline endpoints ───────────────────────────────────


@app.post("/run")
async def run_pipeline(
    file: UploadFile = File(...),
    return_type: str = "zip",
    include_negative_heatmaps: bool = False,
):
    """
    Upload an image (PNG/JPG) and run the 4 XAI explainability methods.

    return_type:
      - "zip"  -> direct zip file download
      - "url"  -> returns a one-time download URL

    include_negative_heatmaps:
      - If True, also generate heatmaps for findings NOT detected
        (true negative analysis). Increases processing time.
    """
    global _first_run_done

    if return_type not in ("zip", "url"):
        raise HTTPException(status_code=400, detail="return_type must be 'zip' or 'url'")

    # ── Trigger: bad input format ──
    bad = kb.trigger_bad_input(file.filename or "")
    if bad:
        raise HTTPException(status_code=400, detail=bad)

    work_dir = tempfile.mkdtemp(prefix="xai_")
    try:
        # Save uploaded file
        in_path = os.path.join(work_dir, file.filename)
        content = await file.read()
        with open(in_path, "wb") as f:
            f.write(content)

        # Run pipeline (output goes into the temp dir, NOT workspace/outputs)
        out_dir = os.path.join(work_dir, "out")
        os.makedirs(out_dir, exist_ok=True)
        result = runner.run_on(in_path, out_dir,
                              include_negative_heatmaps=include_negative_heatmaps)
        stdout = result.get("stdout", "")
        stderr = result.get("stderr", "")
        guidance = result.get("guidance", [])

        if stderr:
            print(f"[API] Pipeline stderr: {stderr}")

        # Check if pipeline actually produced output files
        out_files = []
        for root, dirs, files in os.walk(out_dir):
            out_files.extend(files)

        if not out_files:
            shutil.rmtree(work_dir, ignore_errors=True)
            detail = stderr if stderr else "Pipeline produced no output"
            raise HTTPException(
                status_code=500,
                detail=kb.trigger_error_help(detail),
            )

        # Zip up the results
        zip_base = os.path.join(work_dir, "results")
        shutil.make_archive(zip_base, "zip", out_dir)
        zip_path = zip_base + ".zip"

        if not os.path.exists(zip_path):
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(
                status_code=500,
                detail=kb.trigger_error_help("Pipeline produced no output"),
            )

        # ── Trigger: first run ──
        if not _first_run_done:
            guidance.append(kb.trigger_first_run())
            _first_run_done = True

        if return_type == "zip":
            # BackgroundTask cleans up AFTER the response is fully sent
            return FileResponse(
                zip_path,
                media_type="application/zip",
                filename="xai_results.zip",
                background=BackgroundTask(shutil.rmtree, work_dir, True),
            )

        # return_type == "url"
        token = uuid.uuid4().hex
        TEMP_URL_STORAGE[token] = (zip_path, work_dir)
        response_body = {
            "download_url": f"/download/{token}",
            "message": stdout or "Processing complete",
        }
        if guidance:
            response_body["guidance"] = guidance
        return JSONResponse(response_body)

    except HTTPException:
        raise
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=kb.trigger_error_help(str(e)),
        )


@app.get("/download/{token}")
def download_once(token: str):
    """One-time download endpoint. Token is consumed after first use."""
    if token not in TEMP_URL_STORAGE:
        raise HTTPException(status_code=404, detail="Invalid or expired download token")

    zip_path, work_dir = TEMP_URL_STORAGE.pop(token)
    if not os.path.exists(zip_path):
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=404, detail="File no longer available")

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="xai_results.zip",
        background=BackgroundTask(shutil.rmtree, work_dir, True),
    )
