import json
import logging
import time
from typing import Iterator

import requests

from backend.config import get_settings

logger = logging.getLogger(__name__)

_MAX_RETRIES = 2
_RETRY_BACKOFF_SECONDS = 1.5


def chat_ollama(system_prompt: str, user_prompt: str, temperature: float = 0.2, max_tokens: int = 800) -> str:
    settings = get_settings()
    url = f"{settings.ollama_host}/api/chat"
    payload = {
        "model": settings.llm_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
        "stream": False,
    }

    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            r = requests.post(url, json=payload, timeout=settings.llm_timeout_seconds)
            r.raise_for_status()
            data = r.json()
            return data.get("message", {}).get("content", "").strip()
        except requests.RequestException as e:
            last_error = e
            logger.warning("Ollama call failed (attempt %d/%d): %s", attempt + 1, _MAX_RETRIES + 1, e)
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))

    logger.error("Ollama call failed after retries: %s", last_error)
    return "[LLM Error: the local language model is unavailable. Please check that Ollama is running.]"


def chat_ollama_stream(
    system_prompt: str, user_prompt: str, temperature: float = 0.2, max_tokens: int = 800
) -> Iterator[str]:
    """Yield content deltas from Ollama's streaming /api/chat NDJSON response.

    No retry loop here (unlike chat_ollama) — retrying a partially-streamed response isn't
    well-defined. A mid-stream failure just yields one inline error message and stops; this
    is an accepted v1 simplification since Ollama failures are almost always "not running at
    all" (caught immediately) rather than transient mid-generation errors.
    """
    settings = get_settings()
    url = f"{settings.ollama_host}/api/chat"
    payload = {
        "model": settings.llm_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
        "stream": True,
    }
    try:
        with requests.post(url, json=payload, timeout=settings.llm_timeout_seconds, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                content = data.get("message", {}).get("content", "")
                if content:
                    yield content
                if data.get("done"):
                    break
    except requests.RequestException as e:
        logger.error("Ollama streaming call failed: %s", e)
        yield "[LLM Error: the local language model is unavailable. Please check that Ollama is running.]"


def ping_ollama() -> bool:
    """Lightweight reachability check for health endpoints."""
    settings = get_settings()
    try:
        r = requests.get(f"{settings.ollama_host}/api/tags", timeout=3)
        return r.ok
    except requests.RequestException:
        return False
