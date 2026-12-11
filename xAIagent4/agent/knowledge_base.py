"""
Knowledge Base for the CXR 4-XAI Agent.

Provides structured information for onboarding, guidance, and contextual help.
Used by API endpoints and trigger hooks to give users a "project partner" experience.
"""

# ────────────────────────────────────────────────────────────
# Startup / Welcome
# ────────────────────────────────────────────────────────────

WELCOME = {
    "agent_name": "CXR 4-XAI Agent",
    "summary": (
        "This agent analyses chest X-ray (CXR) images using an AI radiology model "
        "(CXR-LLaVA-v2) and produces four different Explainable AI (XAI) heatmap "
        "visualisations that show *where* and *why* the model identified each clinical finding."
    ),
    "quick_start": [
        "1. Check that the service is running: GET /health",
        "2. Read the full guide: GET /guide",
        "3. Upload a chest X-ray image: POST /run  (multipart form, field name 'file')",
        "4. Receive a ZIP with the radiology report, findings summary, and heatmap images.",
        "5. Start a chat session: POST /chat/start  (with analysis context)",
        "6. Ask questions: POST /chat/message  (with session_id and message)",
        "7. Get population statistics: GET /stats/{finding}",
        "8. Get explanations: POST /explain  (with finding and method details)",
    ],
}

# ────────────────────────────────────────────────────────────
# Input requirements
# ────────────────────────────────────────────────────────────

INPUT_REQUIREMENTS = {
    "image_type": "Chest X-ray (CXR) — frontal views (PA or AP) work best.",
    "accepted_formats": ["PNG (.png)", "JPEG (.jpg / .jpeg)"],
    "resolution_note": (
        "Any resolution is accepted. The image is internally resized to 512×512 "
        "pixels to match the model's vision encoder (ViT with 16 px patches → "
        "32×32 = 1 024 patch tokens)."
    ),
    "colour": (
        "Colour and greyscale images are both accepted; the pipeline converts to "
        "the format expected by the model automatically."
    ),
    "what_not_to_upload": [
        "Non-medical photographs (e.g. selfies, landscapes)",
        "CT scans, MRI slices, or other modalities (the model is trained on CXR only)",
        "PDFs, DICOM containers, or multi-frame files (upload a single-frame image)",
        "Corrupted or zero-byte files",
    ],
    "optional_jsonl": (
        "For batch processing you can prepare a JSONL file where each line has an "
        "\"image\" field pointing to a filename inside a companion images/ folder. "
        "An optional \"conversation\" field can carry a ground-truth report for "
        "comparison."
    ),
}

# ────────────────────────────────────────────────────────────
# XAI methods
# ────────────────────────────────────────────────────────────

XAI_METHODS = {
    "counterfactual": {
        "full_name": "Counterfactual Occlusion",
        "plain_english": (
            "Systematically covers small patches of the image (an 8×8 grid) one "
            "at a time and re-runs the model. If covering a region makes the "
            "model's confidence in a finding drop, that region was important. This "
            "is the most intuitive method — 'what happens if this part is hidden?'"
        ),
        "how_to_read": (
            "Bright areas are regions whose removal caused the biggest confidence "
            "drop. These are the regions the model depends on most for that "
            "finding. This method is slower (64 forward passes) but very "
            "interpretable."
        ),
    },
    "counterfactual_fused": {
        "full_name": "Counterfactual Fused",
        "plain_english": (
            "A sophisticated multi-signal method that combines four complementary "
            "techniques: RISE++ dense random masks and per-patch counterfactual "
            "analysis in the embedding space, SmoothGrad Grad-CAM for gradient "
            "saliency, and ViT attention rollout. The signals are fused using "
            "weighted additive and multiplicative blending for robust attribution."
        ),
        "how_to_read": (
            "Bright areas are regions consistently identified as important across "
            "multiple XAI signals. Because this method fuses several independent "
            "approaches, highlighted regions have higher confidence than any "
            "single method alone. The fusion reduces noise and false positives."
        ),
    },
    "vit_gradcam": {
        "full_name": "ViT Grad-CAM",
        "plain_english": (
            "A text-conditioned gradient-based method: it computes how much "
            "changing each patch's activations in the last few ViT layers would "
            "affect the model's relevance score for a specific finding. Patches "
            "with high gradients and high activations are highlighted."
        ),
        "how_to_read": (
            "Bright areas have the strongest gradient signal — small changes there "
            "would change the model's output the most. This is the classic "
            "'saliency map' approach adapted for Vision Transformers."
        ),
    },
    "attroll": {
        "full_name": "Attention Rollout",
        "plain_english": (
            "Looks at the vision encoder's self-attention layers and 'rolls' them "
            "up from the first layer to the last. The resulting map shows which "
            "parts of the image the encoder paid the most attention to overall. "
            "An anatomical Gaussian mask is applied per finding to focus on the "
            "clinically relevant region."
        ),
        "how_to_read": (
            "Brighter / warmer areas received more cumulative attention from the "
            "vision encoder. If a bright spot overlaps with the anatomical region "
            "associated with a finding (e.g. the heart for cardiomegaly), it is a "
            "good sign the model is looking at the right place."
        ),
    },
}

# ────────────────────────────────────────────────────────────
# CheXpert 14 findings
# ────────────────────────────────────────────────────────────

FINDINGS_INFO = {
    "No Finding": "The model detected no abnormal clinical findings in the image.",
    "Enlarged Cardiomediastinum": (
        "The central chest silhouette (heart + great vessels) appears wider than "
        "normal. Can indicate aortic aneurysm or lymphadenopathy."
    ),
    "Cardiomegaly": (
        "The heart silhouette is enlarged beyond the normal cardiothoracic ratio "
        "(> 0.5). May indicate heart failure or pericardial effusion."
    ),
    "Lung Opacity": (
        "An area of increased density (whiteness) in the lung fields that could "
        "represent fluid, infection, collapse, or mass."
    ),
    "Lung Lesion": (
        "A discrete focal abnormality such as a nodule, mass, or cavitary lesion "
        "within the lung parenchyma."
    ),
    "Edema": (
        "Fluid accumulation in the lung tissue, often seen as bilateral hazy "
        "opacities (pulmonary edema) — commonly associated with heart failure."
    ),
    "Consolidation": (
        "A region of lung where the air spaces are filled with fluid, pus, or "
        "cells, appearing as a dense white area. Often indicates pneumonia."
    ),
    "Pneumonia": (
        "Infection of the lung parenchyma, typically seen as patchy or lobar "
        "consolidation. May be bacterial, viral, or fungal."
    ),
    "Atelectasis": (
        "Partial or complete collapse of lung tissue, reducing lung volume. "
        "Appears as linear opacities or volume loss on the X-ray."
    ),
    "Pneumothorax": (
        "Air trapped between the lung and the chest wall, causing partial or "
        "complete lung collapse. Seen as a dark area without lung markings."
    ),
    "Pleural Effusion": (
        "Fluid collection in the pleural space surrounding the lungs. Appears "
        "as blunting of the costophrenic angles or a meniscus sign."
    ),
    "Pleural Other": (
        "Other pleural abnormalities such as pleural thickening or calcification."
    ),
    "Fracture": (
        "A break in bone, typically a rib fracture visible on chest X-ray. "
        "May be acute (sharp edges) or healing (callus formation)."
    ),
    "Support Devices": (
        "Medical devices visible on the X-ray such as endotracheal tubes, "
        "central venous catheters, chest tubes, pacemakers, or PICC lines."
    ),
}

# ────────────────────────────────────────────────────────────
# Output format
# ────────────────────────────────────────────────────────────

OUTPUT_FORMAT = {
    "delivery": (
        "Results are returned as a ZIP file. Use return_type='zip' for a direct "
        "download, or return_type='url' to receive a one-time download link."
    ),
    "zip_contents": {
        "report.txt": "The AI-generated radiology report in plain text.",
        "summary.json": (
            "Structured JSON with: the report text, list of extracted findings, "
            "ground-truth comparison (if provided), XAI methods used, and heatmap count."
        ),
        "counterfactual/": "Heatmap PNGs from Counterfactual Occlusion, one per finding.",
        "counterfactual_fused/": "Heatmap PNGs from Counterfactual Fused (RISE++ + SmoothGrad + attention rollout), one per finding.",
        "vit_gradcam/": "Heatmap PNGs from ViT Grad-CAM, one per finding.",
        "attroll/": "Heatmap PNGs from the Attention Rollout method, one per finding.",
    },
    "interpreting_heatmaps": (
        "All heatmaps use a warm colour scale. Brighter / warmer colours indicate "
        "regions of higher importance. If multiple XAI methods highlight the same "
        "area for a finding, you can have higher confidence that the region is "
        "genuinely driving the model's prediction."
    ),
}

# ────────────────────────────────────────────────────────────
# Troubleshooting / common issues
# ────────────────────────────────────────────────────────────

TROUBLESHOOTING = [
    {
        "problem": "Pipeline produced no output / empty ZIP",
        "causes": [
            "The uploaded file may be corrupted or zero-byte.",
            "The image may not be a valid PNG or JPEG.",
            "The model found no positive findings and generated no heatmaps.",
        ],
        "suggestions": [
            "Verify the image opens correctly in an image viewer.",
            "Try a different CXR image with obvious pathology.",
            "Check the agent logs for detailed error messages.",
        ],
    },
    {
        "problem": "Slow processing / long wait",
        "causes": [
            "First request loads the model into GPU memory (~2-4 minutes).",
            "The Counterfactual method runs 64 forward passes per finding.",
            "Running on CPU is significantly slower than GPU.",
        ],
        "suggestions": [
            "Subsequent requests are faster because the model stays loaded.",
            "Ensure GPU (CUDA) is available for reasonable performance.",
        ],
    },
    {
        "problem": "HTTP 500 error from /run",
        "causes": [
            "Unsupported file type (not PNG/JPG).",
            "GPU out of memory.",
            "Missing dependency not auto-resolved.",
        ],
        "suggestions": [
            "Check the error detail in the JSON response body.",
            "Reduce GPU memory usage or use a smaller batch.",
            "Check agent logs — the self-healing mechanism may need manual help.",
        ],
    },
    {
        "problem": "Non-medical image uploaded",
        "causes": [
            "The model is trained exclusively on chest X-rays.",
            "Non-CXR images may produce nonsensical reports and heatmaps.",
        ],
        "suggestions": [
            "Only upload frontal (PA/AP) chest X-ray images.",
            "The agent will warn you if the image doesn't look like a CXR.",
        ],
    },
]

# ────────────────────────────────────────────────────────────
# API reference (concise)
# ────────────────────────────────────────────────────────────

API_REFERENCE = {
    "endpoints": [
        {
            "method": "GET",
            "path": "/health",
            "description": "Health check — returns {\"status\": \"ok\"} when the service is running.",
        },
        {
            "method": "GET",
            "path": "/guide",
            "description": "Full startup guide and knowledge base for new users.",
        },
        {
            "method": "GET",
            "path": "/input-requirements",
            "description": "What kind of images to upload, formats, constraints.",
        },
        {
            "method": "GET",
            "path": "/methods",
            "description": "Overview of all 4 XAI methods with plain-English explanations.",
        },
        {
            "method": "GET",
            "path": "/methods/{name}",
            "description": "Detailed explanation of a single XAI method (counterfactual, counterfactual_fused, vit_gradcam, attroll).",
        },
        {
            "method": "GET",
            "path": "/findings",
            "description": "The 14 CheXpert clinical findings the model can detect, with descriptions.",
        },
        {
            "method": "GET",
            "path": "/output-format",
            "description": "What the result ZIP contains and how to interpret the heatmaps.",
        },
        {
            "method": "GET",
            "path": "/troubleshooting",
            "description": "Common problems, causes, and suggestions.",
        },
        {
            "method": "POST",
            "path": "/run",
            "description": (
                "Upload a CXR image (multipart form, field 'file'). "
                "Optional query params: return_type='zip' (default) or 'url'; "
                "include_negative_heatmaps=true to generate true negative heatmaps."
            ),
        },
        {
            "method": "GET",
            "path": "/download/{token}",
            "description": "One-time download link (returned when return_type='url').",
        },
        {
            "method": "POST",
            "path": "/chat/start",
            "description": "Start a new chat session with analysis context (report, findings, summary).",
        },
        {
            "method": "POST",
            "path": "/chat/message",
            "description": "Send a message in an existing chat session. Requires session_id and message.",
        },
        {
            "method": "GET",
            "path": "/chat/session/{session_id}",
            "description": "Get information about a chat session.",
        },
        {
            "method": "DELETE",
            "path": "/chat/session/{session_id}",
            "description": "Delete a chat session.",
        },
        {
            "method": "GET",
            "path": "/stats",
            "description": "Population statistics for all 14 CheXpert findings.",
        },
        {
            "method": "GET",
            "path": "/stats/{finding}",
            "description": "Population statistics for a specific finding.",
        },
        {
            "method": "GET",
            "path": "/stats/comparison/{finding}",
            "description": "Positive vs negative comparison for a finding. Query param: detected=true/false.",
        },
        {
            "method": "POST",
            "path": "/stats/full-analysis",
            "description": "Full statistical context for detected + non-detected findings.",
        },
        {
            "method": "POST",
            "path": "/explain",
            "description": "Generate textual explanation for a specific heatmap (finding + method).",
        },
        {
            "method": "POST",
            "path": "/explain/summary",
            "description": "Generate overall analysis summary with true negative analysis.",
        },
    ],
}

# ────────────────────────────────────────────────────────────
# Contextual trigger messages
# ────────────────────────────────────────────────────────────

def trigger_first_run():
    """Guidance attached to the very first successful /run response."""
    return {
        "tip": "first_run",
        "message": (
            "This is your first analysis! Your results ZIP contains: "
            "report.txt (the AI radiology report), summary.json (structured "
            "findings), and four folders of heatmap images — one folder per "
            "XAI method. Brighter areas on the heatmaps show where the model "
            "focused for each finding. Visit GET /methods for a detailed "
            "explanation of each method."
        ),
    }


def trigger_no_findings():
    """Guidance when the model finds no positive clinical findings."""
    return {
        "tip": "no_findings",
        "message": (
            "The AI model detected no significant clinical findings in this "
            "chest X-ray. This may mean: (a) the image is a normal CXR, "
            "(b) the findings are outside the 14 supported CheXpert categories, "
            "or (c) image quality is too low for reliable analysis. "
            "No XAI heatmaps are generated when there are no positive findings."
        ),
    }


def trigger_bad_input(filename: str):
    """Guidance when the upload doesn't look like a valid CXR image."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ("png", "jpg", "jpeg"):
        return {
            "tip": "unsupported_format",
            "message": (
                f"The file '{filename}' does not have a supported image extension. "
                "This agent accepts chest X-ray images in PNG or JPEG format. "
                "Please upload a .png, .jpg, or .jpeg file."
            ),
        }
    return None


def trigger_slow_model_load():
    """Guidance shown when the model needs to be loaded for the first time."""
    return {
        "tip": "model_loading",
        "message": (
            "Loading the CXR-LLaVA-v2 model into memory. This happens once and "
            "may take 2-4 minutes depending on hardware. Subsequent requests "
            "will be much faster because the model stays cached in memory."
        ),
    }


def trigger_error_help(error_detail: str):
    """User-friendly guidance wrapping a pipeline error."""
    return {
        "tip": "error_guidance",
        "message": (
            "The pipeline encountered an error while processing your image. "
            "Common causes include: corrupted files, non-medical images, or "
            "insufficient GPU memory. Check the 'detail' field for the specific "
            "error."
        ),
        "detail": error_detail,
        "next_steps": [
            "Verify your image opens correctly in an image viewer.",
            "Ensure it is a frontal chest X-ray (PA or AP view).",
            "Visit GET /troubleshooting for more help.",
            "Check the agent container logs for full stack traces.",
        ],
    }


# ────────────────────────────────────────────────────────────
# Assemble the full guide
# ────────────────────────────────────────────────────────────

def full_guide():
    """Returns the complete knowledge base as a single dict."""
    return {
        "welcome": WELCOME,
        "input_requirements": INPUT_REQUIREMENTS,
        "xai_methods": XAI_METHODS,
        "supported_findings": FINDINGS_INFO,
        "output_format": OUTPUT_FORMAT,
        "troubleshooting": TROUBLESHOOTING,
        "api_reference": API_REFERENCE,
    }
