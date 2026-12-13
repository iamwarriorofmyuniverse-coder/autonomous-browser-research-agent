"""Unified LLM client supporting Ollama (default) and Google Gemini API."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

DEPRECATED_GEMINI_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-", "gemini-1.0-")
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class LLMError(RuntimeError):
    """Raised when an LLM request fails or produces invalid structured output."""


@dataclass(slots=True)
class LLMConfig:
    """Configuration for selecting and calling the active LLM provider."""

    provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: float = 180.0

    @classmethod
    def from_env(
        cls,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> "LLMConfig":
        """Build configuration from environment variables and optional overrides."""
        use_gemini = os.getenv("USE_GEMINI", "").strip().lower() in {"1", "true", "yes"}
        env_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        provider = (provider_override or env_provider or ("gemini" if use_gemini else "ollama")).strip().lower()
        if provider not in {"ollama", "gemini"}:
            provider = "ollama"

        ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

        if model_override and model_override.strip():
            chosen = model_override.strip()
            if provider == "gemini":
                gemini_model = chosen
            else:
                ollama_model = chosen

        gemini_model = _normalize_gemini_model(gemini_model)

        try:
            timeout_seconds = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "180"))
        except ValueError:
            timeout_seconds = 180.0

        return cls(
            provider=provider,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            timeout_seconds=timeout_seconds,
        )

    @property
    def active_model(self) -> str:
        """Return the model name for the currently selected provider."""
        return self.gemini_model if self.provider == "gemini" else self.ollama_model


def _normalize_gemini_model(model: str) -> str:
    """Replace deprecated Gemini model identifiers with current defaults."""
    lowered = model.lower()
    if any(lowered.startswith(prefix) for prefix in DEPRECATED_GEMINI_PREFIXES):
        return DEFAULT_GEMINI_MODEL
    return model


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from an LLM response string."""
    text = (raw_text or "").strip()
    if not text:
        raise LLMError("LLM returned an empty response.")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise LLMError(f"Could not locate JSON object in LLM output: {text[:240]}")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : idx + 1]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError as exc:
                    raise LLMError(f"Invalid JSON payload from LLM: {exc}") from exc

    raise LLMError(f"Unclosed JSON object in LLM output: {text[:240]}")


class LLMClient:
    """Provider-agnostic structured JSON client for Ollama and Gemini API."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()

    async def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Asynchronously request a structured JSON dictionary from the active LLM."""
        return await asyncio.to_thread(
            self.generate_json_sync,
            system_prompt,
            user_prompt,
            schema,
        )

    def generate_json_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synchronously request a structured JSON dictionary from the active LLM."""
        if self.config.provider == "gemini":
            return self._call_gemini_sync(system_prompt, user_prompt, schema)
        return self._call_ollama_sync(system_prompt, user_prompt, schema)

    def _call_ollama_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        endpoint = f"{self.config.ollama_base_url}/api/chat"
        base_payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        }

        formats_to_try: list[Any] = [schema, "json"] if schema else ["json"]
        last_error: Exception | None = None

        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            for fmt in formats_to_try:
                payload = {**base_payload, "format": fmt}
                try:
                    response = client.post(endpoint, json=payload)
                    if response.status_code == 400 and fmt != "json":
                        continue
                    response.raise_for_status()
                    body = response.json()
                    content = body.get("message", {}).get("content", "")
                    return extract_json_object(content)
                except httpx.ConnectError as exc:
                    raise LLMError(
                        f"Unable to connect to Ollama at {self.config.ollama_base_url}. "
                        "Start Ollama (`ollama serve`) or switch to Gemini via LLM_PROVIDER=gemini, "
                        "or run with dry_run=true."
                    ) from exc
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    detail = exc.response.text[:300]
                    if exc.response.status_code == 404:
                        raise LLMError(
                            f"Ollama model '{self.config.ollama_model}' not found. "
                            f"Run `ollama pull {self.config.ollama_model}` or choose another model. ({detail})"
                        ) from exc
                except Exception as exc:  # noqa: BLE001
                    last_error = exc

        raise LLMError(f"Ollama request failed: {last_error}")

    def _call_gemini_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.config.gemini_api_key:
            raise LLMError(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in your environment "
                "or switch provider to Ollama."
            )

        try:
            from google import genai
        except ImportError as exc:
            raise LLMError("google-genai package is not installed.") from exc

        client = genai.Client(api_key=self.config.gemini_api_key)
        kwargs: dict[str, Any] = {
            "model": self.config.gemini_model,
            "input": user_prompt,
            "system_instruction": system_prompt,
        }
        if schema is not None:
            kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            }

        try:
            interaction = client.interactions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Gemini API request failed: {exc}") from exc

        return extract_json_object(interaction.output_text or "")


def pick_installed_ollama_model(
    models: list[str],
    preferred: str = DEFAULT_OLLAMA_MODEL,
) -> str:
    """Pick an actually installed Ollama chat model, falling back cleanly if preferred is missing."""
    chat_models = [m for m in models if "embed" not in m.lower()]
    if not chat_models:
        return preferred

    candidates = [preferred, DEFAULT_OLLAMA_MODEL, "qwen2.5", "gemma3:4b", "llama3:8b"]
    for cand in candidates:
        if cand in chat_models:
            return cand
        for installed in chat_models:
            if installed.split(":")[0] == cand:
                return installed
    return chat_models[0]


async def probe_ollama_health(base_url: str | None = None) -> dict[str, Any]:
    """Check whether Ollama is reachable and list installed models."""
    resolved_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).strip().rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{resolved_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name") for m in data.get("models", []) if m.get("name")]
            chat_models = [m for m in models if "embed" not in m.lower()]
            return {
                "reachable": True,
                "base_url": resolved_url,
                "models": models,
                "chat_models": chat_models,
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "base_url": resolved_url,
            "models": [],
            "chat_models": [],
            "detail": str(exc),
        }
