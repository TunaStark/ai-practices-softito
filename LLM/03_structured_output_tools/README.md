# 03 — Structured Output & Tool Calling

Two mechanisms turn an LLM from a *text generator* into a *system component*:

1. **Structured output** — the model emits a typed, validated object your code can
   trust (an LLM → software contract).
2. **Tool calling** — the model asks your code to run functions and reasons over the
   results, so it can do things it cannot do reliably from memory (exact arithmetic,
   unit conversion, knowing today's date).

All inference is local via [Ollama](https://ollama.com) (`qwen2.5:7b-instruct`, which
advertises the `tools` capability). No API keys.

## Part A — structured extraction (self-healing)

`extraction.py` turns 6 messy support emails into `SupportTicket` records:

```
customer_name, product, issue_type (enum), urgency (1–5), summary
```

The contract is a **pydantic** model. We prompt the model with the JSON schema, then
`model_validate_json` the reply. On a `ValidationError` we **retry once with the error
message appended** — the *self-healing* pattern: the model sees exactly what it got
wrong (e.g. "urgency must be ≤ 5") and fixes it. `issue_type` is an `Enum`, so the
model cannot invent categories.

## Part B — a manual tool-calling agent

`tools.py` defines three tools, each a plain Python function plus an OpenAI-style
JSON schema:

- `calculator(expression)` — **safe** arithmetic via an **AST walker**, never raw
  `eval()`. Raw `eval` executes arbitrary Python, so a model (or a prompt-injected
  input) could run `__import__('os').system(...)`. We parse to an AST and evaluate
  only a whitelist of numeric operators.
- `unit_converter(value, from_unit, to_unit)` — length/mass/volume via a factor table.
- `todays_date()` — grounds the model in the real date (it has no clock).

`agent.py` implements the loop **by hand** (the loop is the lesson):

```
              ┌─────────────────────────────────────────────┐
              ▼                                             │
  user question + tool schemas ──► LLM                      │
                                    │                        │
                     tool_calls? ───┤                        │
                          yes       │        no              │
                          ▼         ▼                        │
              run Python tool   final prose answer ──► DONE  │
                          │                                   │
              append result to messages ────────────────────┘
                      (max 5 turns)
```

## Install & run

```bash
ollama pull qwen2.5:7b-instruct     # start Ollama first (https://ollama.com)
pip install -r requirements.txt
python main.py                      # < 5 min
```

Inference runs inside Ollama, which uses the GPU automatically if present; the Python
side is device-agnostic.

## Expected output

**Part A** — a typed table and parse-success rate (measured: **6/6 = 100%**):

```
[1] ok -> Mehmet Yılmaz | technical | urgency 5
[2] ok -> Ayşe Kaya     | billing   | urgency 3
[3] ok -> Can Demir     | delivery  | urgency 3
[4] ok -> Elif Şahin    | account   | urgency 5
[5] ok -> Burak Öztürk  | technical | urgency 3
[6] ok -> Deniz Arslan  | technical | urgency 2
Parse-success rate: 6/6 = 100%
```

**Part B** — the full trace of each agent run, including the multi-tool question:

```
Q: What is 17.5% of 2,340?
   tool: calculator({'expression': '0.175 * 2340'}) = 409.5
A: 17.5% of 2,340 is 409.5.

Q: How many kilometres is a 26.2 mile marathon?
   tool: unit_converter({'value': 26.2, 'from_unit': 'mile', 'to_unit': 'km'}) = 42.164813
A: A 26.2 mile marathon is approximately 42.165 kilometres.

Q: What is today's date, and how many days is 3 weeks plus 5 days from now ...?
   tool: todays_date({}) = 2026-07-17
   tool: calculator({'expression': '(3 * 7 + 5)'}) = 26.0
A: Today's date is July 17, 2026. Three weeks plus 5 days totals 26 days.
```

## What I learned

- **Validation is what makes LLM output usable.** A pydantic model + a one-shot retry
  turns unreliable free text into a contract the rest of the program can depend on.
- **The self-healing loop is cheap and effective** — feeding the error back is often
  enough for the model to correct itself.
- **The agent loop is tiny.** Frameworks obscure it, but it is just: ask → if tool
  call, run it and append the result → repeat until prose. Understanding this makes
  every agent framework legible.
- **Safety is a design choice.** Swapping `eval()` for an AST walker costs ~15 lines
  and removes an arbitrary-code-execution hole — the model should never widen your
  attack surface.
