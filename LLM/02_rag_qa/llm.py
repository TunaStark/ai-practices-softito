"""OpenAI client wrapper for a local Ollama server (chat generation only).

WHY Ollama: OpenAI-compatible endpoint on localhost, no API keys, GPU-backed.
Embeddings are handled separately by sentence-transformers (see ingest.py); this
helper is only the generator half of RAG.
"""

from __future__ import annotations

import sys
from typing import Any

from openai import OpenAI, APIConnectionError

BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"  # placeholder; ignored by Ollama
MODEL = "qwen2.5:7b-instruct"

_client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def ensure_server() -> None:
    """Fail fast with install instructions if Ollama is not reachable."""
    try:
        _client.models.list()
    except APIConnectionError:
        sys.exit(
            "ERROR: cannot reach Ollama at http://localhost:11434.\n"
            "Install from https://ollama.com, then run:\n"
            f"    ollama pull {MODEL}\n"
            "and make sure the Ollama app/service is running."
        )


def chat(messages: list[dict[str, Any]]) -> str:
    """Single deterministic completion (temperature=0 for reproducible answers)."""
    resp = _client.chat.completions.create(
        model=MODEL, messages=messages, temperature=0.0
    )
    return resp.choices[0].message.content or ""
