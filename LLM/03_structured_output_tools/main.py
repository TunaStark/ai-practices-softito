"""Structured output + tool calling — the two mechanisms that turn an LLM from a
text generator into a system component.

Part A: extract typed tickets from messy emails (pydantic contract + self-healing).
Part B: a manual tool-calling agent that must call Python tools to answer.

Run:  python main.py
"""

from __future__ import annotations

import random
import sys

# Turkish names in the demo data need UTF-8 stdout on Windows consoles.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from agent import run_agent
from extraction import EMAILS, extract_ticket
from llm import ensure_server

SEED = 42
random.seed(SEED)

# Questions that FORCE tool use (the model cannot reliably answer from memory).
AGENT_QUESTIONS = [
    "What is 17.5% of 2,340?",
    "How many kilometres is a 26.2 mile marathon?",
    "What is today's date, and how many days is 3 weeks plus 5 days from now in total days?",
]


def part_a() -> None:
    print("=" * 66)
    print("PART A — structured extraction (messy emails -> typed tickets)")
    print("=" * 66)

    rows = []
    successes = 0
    for i, email in enumerate(EMAILS, 1):
        ticket = extract_ticket(email)
        if ticket is None:
            print(f"[{i}] FAILED to extract a valid ticket")
            rows.append({"customer_name": "<parse failed>", "product": "",
                         "issue_type": "", "urgency": "", "summary": ""})
            continue
        successes += 1
        print(f"[{i}] ok -> {ticket.customer_name} | {ticket.issue_type.value} | urgency {ticket.urgency}")
        rows.append(ticket.model_dump(mode="json"))

    df = pd.DataFrame(rows)
    print("\nExtracted table:")
    with pd.option_context("display.max_colwidth", 40, "display.width", 200):
        print(df.to_string(index=False))
    print(f"\nParse-success rate: {successes}/{len(EMAILS)} = {successes / len(EMAILS):.0%}")


def part_b() -> None:
    print("\n" + "=" * 66)
    print("PART B — manual tool-calling agent")
    print("=" * 66)

    for q in AGENT_QUESTIONS:
        print(f"\nQ: {q}")
        result = run_agent(q)
        for step in result["trace"]:
            flag = "" if step["ok"] else "  <-- error, model recovers"
            print(f"   tool: {step['tool']}({step['args']}) = {step['result']}{flag}")
        print(f"A: {result['answer']}")


def main() -> None:
    ensure_server()
    part_a()
    part_b()


if __name__ == "__main__":
    main()
