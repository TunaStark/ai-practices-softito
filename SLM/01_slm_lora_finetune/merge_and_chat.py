"""Merge the trained LoRA adapter into the base model and chat with it in a REPL.

Run with:  python merge_and_chat.py

`merge_and_unload()` folds the low-rank Δ = B @ A back into the original weights, so
the result is a single standalone model with ZERO LoRA overhead at inference time — the
adapter was only ever a training-time convenience. You could also keep them separate and
hot-swap different adapters onto one base model; merging is the deploy-one-model path.
"""

from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import build_inference_prompt

MODEL_NAME: str = "HuggingFaceTB/SmolLM2-360M"
HERE: Path = Path(__file__).resolve().parent
ADAPTER_DIR: Path = HERE / "adapter"
MAX_NEW_TOKENS: int = 200


def load_merged_model():
    """Load base + adapter, merge, and return (model, tokenizer, device)."""
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"No adapter found at {ADAPTER_DIR}. Run `python train.py` first."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[device] Using {device} ({dtype}).")

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[model] Loading base + adapter, then merging...")
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
    merged = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    merged = merged.merge_and_unload()  # fold the adapter into the base weights
    merged.to(device).eval()
    return merged, tokenizer, device


@torch.no_grad()
def chat(model, tokenizer, device: str) -> None:
    """Tiny interactive loop: type an instruction, get a response. Blank line / 'quit' exits."""
    print("\n" + "=" * 70)
    print("Chat with your fine-tuned SmolLM2-360M. Type 'quit' or an empty line to exit.")
    print("Reminder: it's a 360M model — expect simple, sometimes wrong answers.")
    print("=" * 70)
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return
        if not user or user.lower() in {"quit", "exit"}:
            print("Bye.")
            return
        prompt = build_inference_prompt(user)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,        # a little sampling makes chat feel less robotic
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen = out[0][inputs["input_ids"].shape[1]:]
        print("Model:", tokenizer.decode(gen, skip_special_tokens=True).strip())


def main() -> None:
    model, tokenizer, device = load_merged_model()
    chat(model, tokenizer, device)


if __name__ == "__main__":
    main()
