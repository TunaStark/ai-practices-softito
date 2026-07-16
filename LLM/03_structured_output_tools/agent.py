"""Part B — the agent loop, implemented MANUALLY (no framework).

The loop IS the lesson: frameworks hide it, but it is only a few lines. We send the
user question + tool schemas, and while the model asks for a tool we execute the
matching Python function, append the result, and ask again — until the model stops
calling tools and answers in prose.
"""

from __future__ import annotations

import json
from typing import Any

from llm import chat_with_tools
from tools import REGISTRY, TOOL_SCHEMAS

MAX_TURNS = 5  # hard cap so a confused model cannot loop forever

SYSTEM = (
    "You are a helpful assistant. Use the provided tools for any arithmetic, "
    "unit conversion, or date lookup instead of answering from memory. "
    "When you have enough information, answer the user in plain prose."
)


def run_agent(question: str) -> dict[str, Any]:
    """Drive the loop. Returns {'answer': str, 'trace': [...]} for printing."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    trace: list[dict[str, Any]] = []

    for _turn in range(MAX_TURNS):
        msg = chat_with_tools(messages, TOOL_SCHEMAS)

        # No tool call -> the model has answered; we are done.
        if not msg.tool_calls:
            return {"answer": msg.content or "", "trace": trace}

        # Record the assistant turn (with its tool calls) into the history.
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        # Execute every requested tool and feed results back as tool messages.
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = REGISTRY[name](**args)
                ok = True
            except Exception as exc:  # surface the error to the model to recover
                args = tc.function.arguments
                result = f"ERROR: {exc}"
                ok = False

            trace.append({"tool": name, "args": args, "result": result, "ok": ok})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    return {"answer": "(stopped: reached MAX_TURNS without a final answer)", "trace": trace}
