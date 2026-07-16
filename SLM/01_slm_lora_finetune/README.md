# SLM 01 — LoRA Fine-Tuning a Small Language Model

Turn the **base** (non-instruct) `HuggingFaceTB/SmolLM2-360M` — a raw next-token
predictor — into an **instruction follower**, using LoRA on a single 16 GB GPU in about
**4–5 minutes**. The deliverable is the *before → after* transformation, not absolute
quality: a 360M model stays small and often wrong, but it clearly learns to *follow the
task* instead of rambling.

## What this demonstrates

- **SLM vs LLM:** a Small Language Model (here 360M params, ~0.7 GB in bf16) fits and
  trains on consumer hardware. Frontier LLMs are 100–1000× larger and need clusters.
  SLMs trade raw capability for the ability to run — and be *specialised* — locally.
- **LoRA (Low-Rank Adaptation):** freeze the whole model, inject tiny trainable low-rank
  matrices into the attention projections, and train only those. Here that is
  **3,276,800 / 365,097,920 params = 0.90%** — the "<1% of weights" headline.
- **The deployment win:** we save the *adapter only* (**~13 MB**, `2.28%` of the base
  model's weight footprint) instead of a full model copy. One base model + many small
  adapters = one skill each, hot-swappable.

## Why LoRA works (the low-rank hypothesis, in 3 sentences)

Fine-tuning nudges a model's weight matrices by some update `ΔW`. The empirical low-rank
hypothesis says this task-specific `ΔW` has very low intrinsic *rank* — it can be well
approximated by the product of two skinny matrices `B (d×r)` and `A (r×d)` with `r ≪ d`.
So instead of learning all `d×d` numbers we learn only the `2·d·r` numbers in `A` and
`B` (`r=16` here), which is why we train under 1% of the weights yet still change the
model's behaviour meaningfully.

`r` is the **rank** — the width of that bottleneck. Bigger `r` = more adapter capacity
and more params; `r = 8…32` is the usual sweet spot. `alpha` scales the update; the
effective strength is roughly `alpha / r = 32 / 16 = 2`.

## Before / After (real run on an RTX 4070 Ti Super)

Same five fixed instructions, greedy decoding, base vs LoRA-tuned:

| Instruction | Before (base) | After (LoRA) |
| --- | --- | --- |
| List three benefits of regular exercise. | One run-on sentence, then invents *"### Example 2/3/4"* and repeats itself. | A clean numbered list of 3 distinct benefits, then **stops**. |
| Write a short poem about the ocean. | A prose paragraph of ocean *facts*, then *"### Discussion/Reflection/Conclusion"*. | An actual multi-stanza poem. |
| Explain what a black hole is in one sentence. | Correct sentence — then keeps inventing new Q&A pairs (neutron star, pulsar…). | One sentence, then **stops**. |
| Give me a simple recipe for scrambled eggs. | A paragraph, then drifts into *"### Example 2: recipe for a hot dog"*. | A numbered step-by-step recipe. |
| What is the capital of France, and name one famous landmark there? | Correct — then loops *"### Response:"* dozens of times. | *"The capital of France is Paris, and one famous landmark there is the Eiffel Tower."* |

The base model isn't *dumb* — it clearly knows the facts. It simply doesn't know that
text after `### Response:` is supposed to be **the answer and nothing more**. LoRA teaches
it that convention (including *when to stop*, via the EOS token). Full transcript:
[`outputs/before_after.md`](outputs/before_after.md). Loss curve:
[`outputs/loss_curve.png`](outputs/loss_curve.png).

## Files

| File | Role |
| --- | --- |
| `data.py` | Load & cache `yahma/alpaca-cleaned`, format into the `### Instruction / ### Response` template, print 2 samples. |
| `train.py` | Base-model load → BEFORE snapshot → attach LoRA → `SFTTrainer` → AFTER snapshot → save adapter. |
| `merge_and_chat.py` | Merge base + adapter and chat with your model in an interactive REPL. |
| `adapter/` | The trained LoRA adapter (~13 MB) — committed on purpose. |
| `outputs/` | `before_after.md` + `loss_curve.png` — committed so reviewers see results without running. |

## Install & run

PyTorch on Windows needs the **CUDA wheel** (the default PyPI wheel is CPU-only):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Then:

```bash
python data.py            # optional: preview the formatted dataset
python train.py           # ~4–5 min on the 4070 Ti Super; writes adapter/ + outputs/
python merge_and_chat.py  # chat with your fine-tuned SLM
```

The code auto-detects the device and prints it. **No CUDA?** It falls back to CPU +
fp32 + a tiny 200-example subset so it still runs (slowly). GPU/CPU knobs live as CAPS
constants at the top of `train.py` (`EPOCHS`, `BATCH_SIZE`, `MAX_LEN`, …) with fallback
values in comments. Random seeds (python / numpy / torch) are fixed for reproducibility.
The Alpaca dataset and model weights are cached by Hugging Face after the first download.

## Expected output

- Console: device banner, 2 formatted samples, the BEFORE generations, the
  **trainable-params table (0.90%)**, a decreasing training loss, the AFTER generations,
  and the **adapter-vs-base disk table (2.28%)**.
- `outputs/before_after.md` — full before/after transcript + side-by-side table.
- `outputs/loss_curve.png` — training loss (~2.5 → ~1.3 over 3 epochs).
- `adapter/` — `adapter_model.safetensors` + config + tokenizer.

## What I learned

- **Instruction-following is a learned *format*, not new knowledge.** The base model
  already knew the answers; LoRA mostly taught it the *response convention* and when to
  emit EOS and stop. That reframed what "fine-tuning" even means for me.
- **The `<1%` figure is the whole point.** Freezing 99%+ of the weights and training two
  skinny matrices is what makes local specialisation possible — and makes the artifact a
  13 MB file instead of a 700 MB one.
- **Adapters decouple the skill from the model.** Ship one base model and swap tiny
  adapters per task; merging is only for the deploy-one-file case.
- **Honest limit:** 360M is still a small model — it hallucinates and oversimplifies.
  The value here is the *transformation* (rambling → following), not SOTA quality.
