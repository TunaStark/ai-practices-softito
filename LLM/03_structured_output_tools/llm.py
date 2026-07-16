"""OpenAI client wrapper for a local Ollama server.

Exposes two call styles used by this example:
- `chat()` for plain / JSON-mode completions (structured extraction, Part A).
- `chat_with_tools()` for OpenAI-style tool calling (the agent loop, Part B).

WHY Ollama: OpenAI-compatible endpoint on localhost, no API keys, runs on the
local GPU. qwen2.5:7b advertises the `tools` capability, so function calling works.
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


def chat(messages: list[dict[str, Any]], json_mode: bool = False) -> str:
    """Plain completion. temperature=0 for reproducible extraction.

    json_mode uses Ollama's response_format to bias toward valid JSON.
    """
    kwargs: dict[str, Any] = {"model": MODEL, "messages": messages, "temperature": 0.0}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = _client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def chat_with_tools(messages: list[dict[str, Any]], tools: list[dict[str, Any]]):
    """Tool-calling completion. Returns the raw assistant message object so the
    caller can inspect `.tool_calls` and drive the agent loop manually."""
    resp = _client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        temperature=0.0,
    )
    return resp.choices[0].message
