"""Dataset loading + prompt formatting for the LoRA fine-tuning example.

We take the ``yahma/alpaca-cleaned`` instruction-tuning dataset and reshape each
row (instruction / optional input / output) into ONE flat training string using a
simple Alpaca-style prompt template. The base SmolLM2-360M model has never seen this
template, so teaching it the "### Instruction / ### Response" convention is exactly
what turns a next-token predictor into an instruction follower.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

# The Alpaca text contains Unicode (e.g. "≤", curly quotes); the default Windows console
# codepage (cp1254 here) chokes on those. Force UTF-8 so prints never crash the run.
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:
    pass

import numpy as np
from datasets import Dataset, load_dataset

# --------------------------------------------------------------------------- #
# Constants (CPU-fallback values noted in comments)                           #
# --------------------------------------------------------------------------- #
DATASET_NAME: str = "yahma/alpaca-cleaned"
N_EXAMPLES: int = 2_000  # CPU fallback: use ~200 so a run finishes in minutes.
SEED: int = 42

# The template. Keeping it dead simple (no system prompt) makes the before/after
# contrast crisp: the model must learn that text after "### Response:" is the answer.
PROMPT_WITH_INPUT: str = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)
PROMPT_NO_INPUT: str = (
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)

# The prompt half only (no answer) — used at inference time to ask the model something.
INFERENCE_TEMPLATE_WITH_INPUT: str = (
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
INFERENCE_TEMPLATE_NO_INPUT: str = (
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# The five fixed instructions we probe the model with before AND after tuning.
EVAL_INSTRUCTIONS: list[str] = [
    "List three benefits of regular exercise.",
    "Write a short poem about the ocean.",
    "Explain what a black hole is in one sentence.",
    "Give me a simple recipe for scrambled eggs.",
    "What is the capital of France, and name one famous landmark there?",
]


def build_inference_prompt(instruction: str, input_text: str = "") -> str:
    """Return the prompt half (no response) to feed the model at generation time."""
    if input_text.strip():
        return INFERENCE_TEMPLATE_WITH_INPUT.format(
            instruction=instruction, input=input_text
        )
    return INFERENCE_TEMPLATE_NO_INPUT.format(instruction=instruction)


def _format_row(row: dict, eos_token: str) -> dict:
    """Format one raw Alpaca row into a single ``text`` field.

    We append the EOS token so the model learns WHERE an answer stops — without it a
    fine-tuned model rambles past the answer because it never saw a stop signal.
    """
    if row.get("input", "").strip():
        text = PROMPT_WITH_INPUT.format(
            instruction=row["instruction"],
            input=row["input"],
            output=row["output"],
        )
    else:
        text = PROMPT_NO_INPUT.format(
            instruction=row["instruction"], output=row["output"]
        )
    return {"text": text + eos_token}


def load_formatted_dataset(eos_token: str, n_examples: int = N_EXAMPLES) -> Dataset:
    """Load, subsample and format the Alpaca dataset into a ``text``-column Dataset.

    ``datasets`` caches the download under ~/.cache/huggingface, so repeat runs are
    offline and instant.
    """
    random.seed(SEED)
    np.random.seed(SEED)

    print(f"[data] Loading '{DATASET_NAME}' (cached after first download)...")
    full = load_dataset(DATASET_NAME, split="train")
    # Shuffle deterministically, then take a fixed-size slice for a fast, reproducible run.
    subset = full.shuffle(seed=SEED).select(range(min(n_examples, len(full))))
    print(f"[data] Using {len(subset):,} / {len(full):,} examples.")

    formatted = subset.map(
        lambda r: _format_row(r, eos_token),
        remove_columns=subset.column_names,
        desc="Formatting prompts",
    )
    return formatted


def print_samples(dataset: Dataset, n: int = 2) -> None:
    """Print a couple of fully formatted training strings for a sanity check."""
    print("\n" + "=" * 70)
    print(f"{n} FORMATTED TRAINING SAMPLES")
    print("=" * 70)
    for i in range(n):
        print(f"\n--- sample {i + 1} ---")
        print(dataset[i]["text"])
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Standalone smoke test: uses a dummy EOS marker so it runs without loading a model.
    Path("outputs").mkdir(exist_ok=True)
    ds = load_formatted_dataset(eos_token="<|endoftext|>", n_examples=50)
    print_samples(ds, n=2)
