"""Prompt-engineering techniques, one function per technique.

Each technique builds the `messages` list for a given task item. The point of the
example is to MEASURE these techniques instead of taking their benefits on faith,
so we keep them small, explicit, and comparable.

Two tasks are supported via the `task` argument:
    "sentiment" -> answer is one of positive/negative/neutral
    "math"      -> answer is an integer

A matching `parse_*` helper turns the raw model text back into a clean answer.
"""

from __future__ import annotations

import json
import re
from typing import Any

Messages = list[dict[str, Any]]

VALID_LABELS = {"positive", "negative", "neutral"}

# Task-specific instructions reused across techniques.
_SENTIMENT_INSTR = (
    "Classify the sentiment of the sentence as exactly one word: "
    "positive, negative, or neutral."
)
_MATH_INSTR = "Solve the math word problem. The answer is a whole number."


# ---------------------------------------------------------------------------
# 1. Zero-shot: bare instruction, no examples, no reasoning scaffold.
#    Baseline. Whatever this scores is the floor the others must beat.
# ---------------------------------------------------------------------------
def zero_shot(text: str, task: str) -> Messages:
    if task == "sentiment":
        instr = _SENTIMENT_INSTR + " Reply with only that one word."
    else:
        instr = _MATH_INSTR + " Reply with only the final number."
    return [{"role": "user", "content": f"{instr}\n\n{text}"}]


# ---------------------------------------------------------------------------
# 2. Few-shot: prepend 4 worked examples (in-context learning).
#    WHY it helps: the model infers the exact output FORMAT and the decision
#    boundary from examples, without any weight updates. Especially strong when
#    the label space or format is ambiguous (e.g. sarcasm -> negative).
# ---------------------------------------------------------------------------
_SENTIMENT_SHOTS = [
    ("Oh brilliant, the app crashed again.", "negative"),
    ("It's not bad, actually pretty nice.", "positive"),
    ("It arrived. It's a box. It holds things.", "neutral"),
    ("I don't dislike it, but I won't reorder.", "negative"),
]
_MATH_SHOTS = [
    ("A pack has 12 pens. You buy 4 packs and give away 5 pens. How many pens remain?", "43"),
    ("A book has 300 pages. You read 20% then 30 more pages. How many pages read?", "90"),
    ("A taxi charges 3 dollars base plus 2 dollars per km for 7 km. Total cost?", "17"),
    ("There are 6 tables with 4 seats each. 9 seats are taken. How many seats are free?", "15"),
]


def few_shot(text: str, task: str) -> Messages:
    shots = _SENTIMENT_SHOTS if task == "sentiment" else _MATH_SHOTS
    instr = _SENTIMENT_INSTR if task == "sentiment" else _MATH_INSTR
    lines = [instr, "", "Examples:"]
    for q, a in shots:
        lines.append(f"Input: {q}\nAnswer: {a}")
    lines.append(f"\nInput: {text}\nAnswer:")
    return [{"role": "user", "content": "\n".join(lines)}]


# ---------------------------------------------------------------------------
# 3. Chain-of-thought: ask the model to reason step by step, then read the
#    final answer out of the reasoning.
#    WHY it helps MULTI-STEP tasks: generating intermediate steps gives the model
#    "scratch space" to hold partial results, so it does not have to compute a
#    multi-hop answer in a single forward pass. Little benefit on one-shot
#    classification like sentiment — and it costs extra tokens/latency.
# ---------------------------------------------------------------------------
def chain_of_thought(text: str, task: str) -> Messages:
    instr = _SENTIMENT_INSTR if task == "sentiment" else _MATH_INSTR
    final = "the single sentiment word" if task == "sentiment" else "the final number"
    content = (
        f"{instr}\n\n{text}\n\n"
        "Think step by step. Then, on a new final line, write exactly:\n"
        f"FINAL: {final}"
    )
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# 4. Structured JSON: demand a machine-parseable object.
#    WHY: turns free text into a software contract. We parse with json.loads and
#    retry ONCE on failure (see main). Trades a little accuracy risk for a huge
#    gain in downstream reliability.
# ---------------------------------------------------------------------------
def structured_json(text: str, task: str) -> Messages:
    if task == "sentiment":
        instr = (
            _SENTIMENT_INSTR
            + ' Respond with ONLY a JSON object: {"label": "<positive|negative|neutral>"}'
        )
    else:
        instr = _MATH_INSTR + ' Respond with ONLY a JSON object: {"answer": <integer>}'
    return [{"role": "user", "content": f"{instr}\n\n{text}"}]


# ---------------------------------------------------------------------------
# 5. Role/system persona: put an expert persona in the SYSTEM message.
#    Common folklore ("you are an expert..."). We measure it rather than assume.
# ---------------------------------------------------------------------------
def role_system(text: str, task: str) -> Messages:
    if task == "sentiment":
        system = (
            "You are a senior linguist specialising in sentiment analysis, "
            "expert at detecting sarcasm, negation, and mixed sentiment."
        )
        instr = _SENTIMENT_INSTR + " Reply with only that one word."
    else:
        system = (
            "You are a meticulous mathematics tutor who never makes "
            "arithmetic mistakes."
        )
        instr = _MATH_INSTR + " Reply with only the final number."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{instr}\n\n{text}"},
    ]


# Registry so main.py can iterate techniques by name.
TECHNIQUES = {
    "zero_shot": zero_shot,
    "few_shot": few_shot,
    "chain_of_thought": chain_of_thought,
    "structured_json": structured_json,
    "role_system": role_system,
}


# ---------------------------------------------------------------------------
# Parsing helpers: normalise raw model text into a comparable answer.
# ---------------------------------------------------------------------------
def _extract_label(raw: str) -> str:
    """Find the first valid sentiment word anywhere in the text."""
    low = raw.lower()
    for label in VALID_LABELS:
        if re.search(rf"\b{label}\b", low):
            return label
    return raw.strip().lower()


def _extract_int(raw: str) -> str:
    """Find the last integer in the text (the final answer usually comes last)."""
    nums = re.findall(r"-?\d+", raw.replace(",", ""))
    return nums[-1] if nums else raw.strip()


def parse_plain(raw: str, task: str) -> str:
    """For zero_shot / few_shot / role_system: read the answer directly."""
    return _extract_label(raw) if task == "sentiment" else _extract_int(raw)


def parse_cot(raw: str, task: str) -> str:
    """Read the answer after the FINAL: marker; fall back to plain parsing."""
    match = re.search(r"FINAL:\s*(.+)", raw, re.IGNORECASE)
    tail = match.group(1) if match else raw
    return _extract_label(tail) if task == "sentiment" else _extract_int(tail)


def parse_json(raw: str, task: str) -> str | None:
    """Parse the JSON object. Return None to signal a retry is needed."""
    # Strip markdown code fences the model sometimes adds.
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    # Grab the first {...} block to tolerate stray prose.
    brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not brace:
        return None
    try:
        obj = json.loads(brace.group(0))
    except json.JSONDecodeError:
        return None
    key = "label" if task == "sentiment" else "answer"
    if key not in obj:
        return None
    value = obj[key]
    if task == "sentiment":
        return str(value).strip().lower()
    return _extract_int(str(value))
