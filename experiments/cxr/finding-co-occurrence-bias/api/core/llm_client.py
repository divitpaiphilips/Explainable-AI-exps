"""
Azure OpenAI client for GPT calls.
"""
import httpx
from typing import List, Dict


def call_gpt(
    messages: List[Dict[str, str]],
    api_key: str,
    endpoint: str,
    deployment: str,
    api_version: str,
    temperature: float = 0.1,
    max_tokens: int = 512,
    timeout: float = 30.0,
) -> str:
    """
    Call Azure OpenAI chat completions endpoint.
    Returns the assistant message content string.
    """
    url = (
        f"{endpoint.rstrip('/')}/openai/deployments/{deployment}"
        f"/chat/completions?api-version={api_version}"
    )
    headers = {
        "api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()

    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()
