import json
import os
import re

import httpx


class ErrorResolver:
    """
    Analyses Python / pip error text using Azure OpenAI to determine
    what packages need to be installed or upgraded.

    Required environment variables (set in the shell or a .env file):
        AZURE_OPENAI_API_KEY       – your Azure OpenAI resource key
        AZURE_OPENAI_ENDPOINT      – e.g. https://<resource>.openai.azure.com
        AZURE_OPENAI_DEPLOYMENT    – the deployment name you created
        AZURE_OPENAI_API_VERSION   – (optional) defaults to 2024-02-01
    """

    def __init__(self):
        self.api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
        self.endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
        self.deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
        self.api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")

        if not self.api_key or not self.endpoint or not self.deployment:
            missing = []
            if not self.api_key:
                missing.append("AZURE_OPENAI_API_KEY")
            if not self.endpoint:
                missing.append("AZURE_OPENAI_ENDPOINT")
            if not self.deployment:
                missing.append("AZURE_OPENAI_DEPLOYMENT")
            raise RuntimeError(
                f"[ErrorResolver] Azure OpenAI is required but not configured. "
                f"Missing environment variables: {', '.join(missing)}"
            )

        print("[ErrorResolver] Azure OpenAI configured "
              f"(deployment={self.deployment})")

    # ------------------------------------------------------------------
    # Public API  (same signature as the original ErrorResolver)
    # ------------------------------------------------------------------
    def analyze(self, stderr: str):
        """Return a dict with keys like 'missing', 'install_specs', etc.
        or None if nothing actionable was found."""
        if not stderr or not stderr.strip():
            return None

        return self._azure_analyze(stderr)

    # ------------------------------------------------------------------
    # Azure OpenAI call
    # ------------------------------------------------------------------
    def _azure_analyze(self, stderr: str):
        """Send the error text to Azure OpenAI and parse the response."""
        url = (
            f"{self.endpoint}/openai/deployments/{self.deployment}"
            f"/chat/completions?api-version={self.api_version}"
        )

        # Truncate very long errors to stay within token limits
        truncated = stderr[:4000]

        system_prompt = (
            "You are an expert Python dependency resolver. "
            "You will receive a Python error traceback or pip error output. "
            "Analyse it and respond with ONLY a JSON object (no markdown, no explanation) "
            "with these optional keys:\n"
            '  "missing"       : list of module names that are not installed (e.g. ["cv2", "accelerate"])\n'
            '  "install_specs" : list of pip install specs to fix the issue (e.g. ["opencv-python-headless", "accelerate>=0.26.0"])\n'
            '  "version_conflict" : true if there is a version conflict\n'
            '  "import_error"  : the name that cannot be imported (if applicable)\n'
            "If nothing actionable is found, respond with an empty JSON object: {}\n"
            "IMPORTANT: respond with raw JSON only, no markdown code fences."
        )

        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": truncated},
            ],
            "temperature": 0.0,
            "max_completion_tokens": 512,
        }

        headers = {
            "Content-Type": "application/json",
            "api-key": self.api_key,
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()

            body = resp.json()
            content = (
                body.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )

            # Strip markdown fences if the model wraps anyway
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)

            result = json.loads(content)
            if not isinstance(result, dict):
                return None

            print(f"[ErrorResolver] Azure OpenAI response: {result}")
            return result if result else None

        except httpx.HTTPStatusError as e:
            print(f"[ErrorResolver] Azure API HTTP error: {e.response.status_code} "
                  f"{e.response.text[:200]}")
        except httpx.RequestError as e:
            print(f"[ErrorResolver] Azure API request error: {e}")
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            print(f"[ErrorResolver] Failed to parse Azure response: {e}")
        except Exception as e:
            print(f"[ErrorResolver] Unexpected error calling Azure: {e}")

        return None
