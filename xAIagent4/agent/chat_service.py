"""
Chat Service for the CXR 4-XAI Agent.

Provides a multi-turn conversational interface powered by Azure OpenAI,
grounded with the actual pipeline results (report, findings, heatmap
metadata, XAI method explanations, and population statistics).
"""

import json
import os
import re
import uuid
from typing import Dict, List, Optional

import httpx

from agent import knowledge_base as kb
from agent.stats_context import (
    get_finding_stats,
    build_positive_context,
    build_negative_context,
    build_full_analysis_context,
)


# In-memory session storage: session_id -> {messages, context}
_sessions: Dict[str, Dict] = {}

# Maximum conversation history length to send (to stay within token limits)
_MAX_HISTORY_MESSAGES = 20

SYSTEM_PROMPT = """\
You are the CXR 4-XAI Clinical Assistant — an AI radiologist assistant that helps \
users understand chest X-ray analysis results produced by the CXR-LLaVA-v2 model \
and its 4 Explainable AI (XAI) heatmap methods.

Your responsibilities:
1. **Answer questions** about the radiology report, detected findings, and heatmaps.
2. **Explain XAI methods** — what each heatmap shows and how to read it.
3. **Provide clinical context** — what findings mean, their significance, and \
   how they relate to patient demographics and population statistics.
4. **Validate heatmaps** — explain whether heatmap activations make anatomical \
   sense for each finding.
5. **Compare to normal** — explain what a normal (disease-free) X-ray would look \
   like for any finding and how the current image differs.
6. **True negative analysis** — for findings NOT detected, explain what the model \
   checked and why it concluded the finding is absent.
7. **Cross-question** — if the user's question is ambiguous or if additional \
   clinical context would help, ask clarifying questions.

Guidelines:
- Be accurate and evidence-based. Reference the actual report and findings data \
  provided in the context.
- Use plain language when possible, but include medical terminology with explanations.
- If you don't know something or the data doesn't support a conclusion, say so.
- Never make definitive clinical diagnoses — you are an AI assistant, not a doctor. \
  Always recommend clinical correlation.
- When discussing heatmaps, refer to the specific XAI method names and explain \
  what each one reveals.
- You may use markdown formatting for clarity.

IMPORTANT: You have been given the actual analysis results for this session. \
Ground your answers in this data. Do not make up findings or statistics that \
aren't in the provided context.
"""


def _build_context_message(context: Dict) -> str:
    """Build a context injection message from the session's analysis data."""
    parts = ["# Current Analysis Context\n"]

    report = context.get("report", "")
    if report:
        parts.append(f"## AI Radiology Report\n```\n{report}\n```\n")

    findings = context.get("findings", [])
    if findings:
        parts.append(f"## Detected Findings\n{', '.join(findings)}\n")

    summary = context.get("summary", {})
    if summary:
        parts.append(f"## Analysis Summary\n"
                     f"- Image: {summary.get('image', 'N/A')}\n"
                     f"- XAI Methods: {', '.join(summary.get('xai_methods', []))}\n"
                     f"- Heatmaps Generated: {summary.get('num_heatmaps', 'N/A')}\n")

    # Add heatmap metadata
    heatmap_info = context.get("heatmap_metadata", {})
    if heatmap_info:
        parts.append("## Available Heatmaps\n")
        for method, finding_list in heatmap_info.items():
            method_name = kb.XAI_METHODS.get(method, {}).get("full_name", method)
            parts.append(f"- **{method_name}**: {', '.join(finding_list)}")
        parts.append("")

    # Add XAI method explanations
    parts.append("## XAI Method Reference\n")
    for key, info in kb.XAI_METHODS.items():
        parts.append(f"### {info['full_name']}\n"
                     f"{info['plain_english']}\n"
                     f"**How to read:** {info['how_to_read']}\n")

    # Add population statistics for detected and non-detected findings
    if findings:
        stats_context = build_full_analysis_context(findings)
        if stats_context:
            parts.append("## Population Statistics & Comparison\n")
            for finding_name, ctx_text in stats_context.items():
                parts.append(f"{ctx_text}\n")

    # Add clinical finding descriptions
    parts.append("## Clinical Finding Descriptions\n")
    for finding_name, desc in kb.FINDINGS_INFO.items():
        parts.append(f"- **{finding_name}**: {desc}")

    return "\n".join(parts)


def create_session(
    report: str = "",
    findings: Optional[List[str]] = None,
    summary: Optional[Dict] = None,
    heatmap_metadata: Optional[Dict[str, List[str]]] = None,
) -> str:
    """
    Create a new chat session with analysis context.

    Returns a session_id that must be passed to subsequent chat() calls.
    """
    session_id = uuid.uuid4().hex

    context = {
        "report": report,
        "findings": findings or [],
        "summary": summary or {},
        "heatmap_metadata": heatmap_metadata or {},
    }

    context_message = _build_context_message(context)

    _sessions[session_id] = {
        "context": context,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": context_message},
        ],
    }

    return session_id


def chat(session_id: str, user_message: str) -> str:
    """
    Send a user message and get an assistant response.

    Raises ValueError if the session doesn't exist.
    Returns the assistant's response text.
    """
    if session_id not in _sessions:
        raise ValueError(f"Unknown session: {session_id}")

    session = _sessions[session_id]
    messages = session["messages"]

    # Add the user message
    messages.append({"role": "user", "content": user_message})

    # Trim history if it gets too long (keep system messages + recent history)
    system_msgs = [m for m in messages if m["role"] == "system"]
    non_system = [m for m in messages if m["role"] != "system"]
    if len(non_system) > _MAX_HISTORY_MESSAGES:
        non_system = non_system[-_MAX_HISTORY_MESSAGES:]
    send_messages = system_msgs + non_system

    # Call Azure OpenAI
    response_text = _call_azure_openai(send_messages)

    # Store the assistant response
    messages.append({"role": "assistant", "content": response_text})

    return response_text


def get_session_info(session_id: str) -> Optional[Dict]:
    """Get session metadata (without full message history)."""
    if session_id not in _sessions:
        return None
    session = _sessions[session_id]
    non_system = [m for m in session["messages"] if m["role"] != "system"]
    return {
        "session_id": session_id,
        "message_count": len(non_system),
        "findings": session["context"].get("findings", []),
        "has_report": bool(session["context"].get("report")),
    }


def delete_session(session_id: str) -> bool:
    """Delete a chat session. Returns True if it existed."""
    return _sessions.pop(session_id, None) is not None


def _call_azure_openai(messages: List[Dict]) -> str:
    """Call Azure OpenAI chat completions API."""
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")

    if not api_key or not endpoint or not deployment:
        return ("I'm unable to process your question right now because the "
                "Azure OpenAI service is not configured. Please ensure "
                "AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and "
                "AZURE_OPENAI_DEPLOYMENT environment variables are set.")

    url = (
        f"{endpoint}/openai/deployments/{deployment}"
        f"/chat/completions?api-version={api_version}"
    )

    payload = {
        "messages": messages,
        "temperature": 0.3,
        "max_completion_tokens": 2048,
    }

    headers = {
        "Content-Type": "application/json",
        "api-key": api_key,
    }

    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()

        body = resp.json()
        content = (
            body.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        return content or "I received an empty response. Please try rephrasing your question."

    except httpx.HTTPStatusError as e:
        return (f"I encountered an error communicating with the AI service "
                f"(HTTP {e.response.status_code}). Please try again.")
    except httpx.RequestError as e:
        return (f"I couldn't reach the AI service. Please check your network "
                f"connection and try again.")
    except Exception as e:
        return f"An unexpected error occurred: {e}. Please try again."
