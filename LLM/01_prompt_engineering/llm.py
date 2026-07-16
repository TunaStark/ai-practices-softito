"""Thin wrapper around the OpenAI client pointed at a local Ollama server.

WHY Ollama: it exposes an OpenAI-compatible endpoint on localhost, so we get the
familiar `chat.completions` API with zero API keys and zero cloud cost. Everything
runs on the local GPU (qwen2.5:7b fits in 16GB at Q4 quantisation).
"""

from __future__ import annotations

import sys
import time
from typing import Any

from openai import OpenAI, APIConnectionError

# Ollama's OpenAI-compatible endpoint. The api_key is required by the client but
# ignored by Ollama, so any placeholder works.
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"  # placeholder; Ollama does not check it
MODEL = "qwen2.5:7b-instruct"

_client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def ensure_server() -> None:
    """Fail fast with a helpful message if Ollama is not reachable."""
    try:
        _client.models.list()
    except APIConnectionError:
        sys.exit(
            "ERROR: cannot reach Ollama at http://localhost:11434.\n"
            "Install from https://ollama.com, then run:\n"
            f"    ollama pull {MODEL}\n"
            "and make sure the Ollama app/service is running."
        )


def chat(messages: list[dict[str, Any]], temperature: float = 0.0) -> tuple[str, float]:
    """Send a chat request and return (assistant_text, latency_seconds).

    temperature=0 keeps outputs as deterministic as possible so the technique
    comparison measures the *prompt*, not sampling noise.
    """
    start = time.perf_counter()
    resp = _client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
    )
    latency = time.perf_counter() - start
    return resp.choices[0].message.content or "", latency
