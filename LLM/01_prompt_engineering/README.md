# 01 — Prompt Engineering, Measured

Prompt techniques are usually taught as folklore ("add examples", "say *think step
by step*", "give it a persona"). This example **measures** five techniques on two
tasks with a local LLM so we can see which advice actually pays off — and where it
backfires.

- **Model:** `qwen2.5:7b-instruct` served locally by [Ollama](https://ollama.com) (no API keys, no cloud cost).
- **Decoding:** `temperature=0` so we measure the *prompt*, not sampling noise.

## What it demonstrates

Five techniques (`techniques.py`), each run against two hand-written eval sets
(`eval_data.py`):

| # | Technique | Idea |
|---|-----------|------|
| 1 | `zero_shot` | Bare instruction. The baseline floor. |
| 2 | `few_shot` | + 4 worked examples (in-context learning). |
| 3 | `chain_of_thought` | "Think step by step", then parse the final answer. |
| 4 | `structured_json` | Demand `{"label": ...}` / `{"answer": ...}`; parse + retry once. |
| 5 | `role_system` | Expert persona in the system message. |

Two tasks that stress **different** techniques:

- **Sentiment** (30 sentences): sarcasm, negation, mixed feelings — a one-shot
  classification. Rewards examples, not reasoning.
- **Math** (20 word problems): 2–4 step arithmetic — rewards reasoning that needs
  intermediate scratch space.

## Theory (why these techniques work)

A frozen LLM cannot learn new weights at inference time, but its answer is
conditioned on everything in the prompt. **Few-shot** exploits this: worked examples
let the model infer the output format and decision boundary *in context*, no
training required. **Chain-of-thought** helps multi-step problems specifically
because generating intermediate steps gives the model "scratch space" — it no longer
has to compute a multi-hop answer inside a single forward pass, so arithmetic errors
drop sharply. **Structured JSON** trades a little reasoning freedom for a machine
contract: the output becomes a typed object your software can consume, with a
retry-on-parse-failure guard for robustness. **Personas** are the most folkloric
claim — the theory is that role framing shifts the model toward a more careful
distribution; whether it actually helps is exactly what we test. Because every
technique adds tokens, accuracy is only half the story: chain-of-thought's extra
reasoning tokens cost real latency, so we report accuracy **and** mean latency and
read them together as a trade-off, not in isolation.

## Install & run

```bash
# 1. Install and start Ollama (https://ollama.com), then pull the model:
ollama pull qwen2.5:7b-instruct

# 2. Python deps:
pip install -r requirements.txt

# 3. Run (≈5–10 min of local inference on an RTX 4070 Ti Super):
python main.py
```

> This example is **CPU/GPU agnostic on the Python side** — all inference happens
> inside Ollama, which uses the GPU automatically if present.

## Expected output

Per-stage progress, then a results matrix, plus `outputs/results.png` (grouped bars
for accuracy + a latency line). Measured run:

```
                  sentiment   math  mean_latency_s
zero_shot              83.3   50.0            0.19
few_shot               86.7   90.0            0.85
chain_of_thought       86.7  100.0            1.46
structured_json        90.0   55.0            0.21
role_system            66.7   60.0            0.18
```

![results](outputs/results.png)

## Five prompt-engineering rules, *derived from the measurements*

1. **Chain-of-thought is a math cheat code — at a price.** It took the math task from
   50% → **100%**, but at ~**7.7× the latency** of zero-shot (1.46s vs 0.19s). Use it
   for multi-step reasoning; skip it for simple classification.
2. **Few-shot is the best value-for-money technique.** +40 points on math
   (50 → 90%) and +3 on sentiment for only ~0.85s latency — a fraction of CoT's cost.
   Reach for examples first.
3. **Structuring output can *hurt* reasoning.** JSON gave the **best sentiment score
   (90%)** but dragged math down to 55% — forcing a bare `{"answer": N}` denies the
   model the reasoning scratch space CoT provides. Structure the *output*, but let
   the model reason *before* it emits the JSON if the task is hard.
4. **"You are an expert…" is not free — it can backfire.** The persona *lowered*
   sentiment accuracy (83.3 → **66.7%**) and barely moved math. Personas are the most
   over-sold technique; measure before trusting them.
5. **Match the technique to the task, and always price the latency.** No single
   technique won both tasks. Sentiment wanted examples/structure; math wanted
   reasoning. Pick per task and read accuracy against its token cost.

## What I learned

- The "obvious" best practices are task-dependent: the same persona that sounds
  helpful actively hurt a classification task.
- CoT's benefit is real and large, but so is its latency — accuracy numbers reported
  without cost are misleading.
- Constraining output format (JSON) and encouraging free reasoning (CoT) pull in
  opposite directions; on hard tasks you often want *reason first, then structure*.
- Measuring beats believing: a 40-line eval harness settled arguments that folklore
  leaves open.
