"""LoRA fine-tune SmolLM2-360M (base) into an instruction follower.

Run with:  python train.py

Pipeline:
  1. load base model (bf16/cuda, or fp32/cpu with a tiny subset)
  2. BEFORE snapshot  -> outputs/before_after.md   (raw base model rambles)
  3. attach a LoRA adapter (trains <1% of the weights)
  4. SFTTrainer, cosine LR, a few epochs
  5. AFTER snapshot   -> appended to before_after.md (now it follows instructions)
  6. save the adapter only (~MB) and report its size vs the base model (~GB)
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from data import (
    EVAL_INSTRUCTIONS,
    build_inference_prompt,
    load_formatted_dataset,
    print_samples,
)

# --------------------------------------------------------------------------- #
# Reproducibility                                                             #
# --------------------------------------------------------------------------- #
SEED: int = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# --------------------------------------------------------------------------- #
# Constants — GPU budget on top, CPU fallback in the comment                  #
# --------------------------------------------------------------------------- #
MODEL_NAME: str = "HuggingFaceTB/SmolLM2-360M"  # the *base* model, NOT the -Instruct one
EPOCHS: int = 3                 # CPU fallback: 1
BATCH_SIZE: int = 8             # fits well under 8GB VRAM at this size; CPU fallback: 1
GRAD_ACCUM: int = 2             # effective batch = BATCH_SIZE * GRAD_ACCUM = 16
MAX_LEN: int = 512              # tokens per example; CPU fallback: 256
LEARNING_RATE: float = 2e-4     # LoRA tolerates a higher LR than full fine-tuning
LORA_R: int = 16                # rank of the low-rank update (see comment below)
LORA_ALPHA: int = 32            # scaling; effective LoRA weight ~ alpha / r = 2.0
LORA_DROPOUT: float = 0.05
MAX_NEW_TOKENS: int = 200       # generation length for the before/after snapshots

# Paths, all relative to THIS file so the script runs from anywhere.
HERE: Path = Path(__file__).resolve().parent
OUTPUTS: Path = HERE / "outputs"
ADAPTER_DIR: Path = HERE / "adapter"
REPORT: Path = OUTPUTS / "before_after.md"


def pick_device_and_dtype() -> tuple[str, torch.dtype, int]:
    """Return (device, dtype, n_examples). CUDA -> bf16 + full data; else CPU -> tiny."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[device] CUDA detected: {name} -> bf16, full dataset")
        return "cuda", torch.bfloat16, 2_000
    print("[device] No CUDA -> CPU, fp32, TINY subset (this will still be slow).")
    return "cpu", torch.float32, 200


def load_base_model(device: str, dtype: torch.dtype):
    """Load tokenizer + base causal-LM. The base model is a pure next-token predictor."""
    print(f"[model] Loading base model '{MODEL_NAME}' in {dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # SmolLM2 ships without a dedicated pad token; reuse EOS so batching/padding works.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
    model.to(device)
    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, instruction: str, device: str) -> str:
    """Greedy-decode a single response to `instruction` using the inference template.

    Greedy (do_sample=False) keeps the before/after snapshots reproducible.
    """
    prompt = build_inference_prompt(instruction)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    # Slice off the prompt tokens so we return only the freshly generated answer.
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def snapshot(model, tokenizer, device: str) -> list[str]:
    """Generate a response to each fixed eval instruction; return the list of answers."""
    answers = []
    for instr in EVAL_INSTRUCTIONS:
        ans = generate(model, tokenizer, instr, device)
        answers.append(ans)
        print(f"\n>>> {instr}\n{ans}")
    return answers


def write_report(before: list[str], after: list[str] | None) -> None:
    """Write (or append the AFTER half of) the before/after markdown report."""
    OUTPUTS.mkdir(exist_ok=True)
    if after is None:
        # First pass: write the BEFORE section.
        lines = [
            "# Before / After: LoRA fine-tuning SmolLM2-360M\n",
            "The **base** model only predicts the next token — it has never been taught "
            "to treat text after `### Response:` as an answer, so expect rambling, "
            "repetition, or it continuing to invent new instructions.\n",
            "## BEFORE (raw base model)\n",
        ]
        for instr, ans in zip(EVAL_INSTRUCTIONS, before):
            lines.append(f"### {instr}\n\n```\n{ans}\n```\n")
        REPORT.write_text("\n".join(lines), encoding="utf-8")
        print(f"[report] BEFORE snapshot written to {REPORT}")
    else:
        # Second pass: append the AFTER section + a side-by-side table.
        lines = ["\n## AFTER (LoRA fine-tuned)\n"]
        for instr, ans in zip(EVAL_INSTRUCTIONS, after):
            lines.append(f"### {instr}\n\n```\n{ans}\n```\n")
        lines.append("\n## Side by side\n")
        lines.append("| Instruction | Before (base) | After (LoRA) |")
        lines.append("| --- | --- | --- |")
        for instr, b, a in zip(EVAL_INSTRUCTIONS, before, after):
            b1 = b.replace("\n", " ").replace("|", "\\|")[:120]
            a1 = a.replace("\n", " ").replace("|", "\\|")[:120]
            lines.append(f"| {instr} | {b1}… | {a1}… |")
        with REPORT.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"[report] AFTER snapshot appended to {REPORT}")


def attach_lora(model):
    """Wrap the base model with a LoRA adapter and print the trainable-param story.

    LoRA freezes every original weight W and learns a tiny update Δ = B @ A where A is
    (r x d) and B is (d x r). With r=16 those two skinny matrices have far fewer numbers
    than the full (d x d) matrix they stand in for — that is WHY we end up training well
    under 1% of the model. `r` is the rank: the bottleneck width. Bigger r = more capacity
    but more params; r=8..32 is the sweet spot for adapting a small model to a new style.
    We target only the attention projections (q/k/v/o), where task adaptation concentrates.
    """
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print("\n" + "=" * 70)
    print("LoRA TRAINABLE PARAMETERS  (this line is the whole story)")
    print("=" * 70)
    print(f"  trainable params : {trainable:,}")
    print(f"  total params     : {total:,}")
    print(f"  trainable %      : {100 * trainable / total:.4f}%")
    print("=" * 70 + "\n")
    return model


def plot_loss_curve(log_history: list[dict]) -> None:
    """Save the training-loss curve to outputs/loss_curve.png."""
    import matplotlib

    matplotlib.use("Agg")  # headless: never pop a window, just write the PNG
    import matplotlib.pyplot as plt

    steps = [h["step"] for h in log_history if "loss" in h]
    losses = [h["loss"] for h in log_history if "loss" in h]
    if not steps:
        print("[plot] No loss points logged; skipping loss curve.")
        return
    plt.figure(figsize=(8, 5))
    plt.plot(steps, losses, marker="o", ms=3, lw=1.5, color="#2563eb")
    plt.xlabel("training step")
    plt.ylabel("cross-entropy loss")
    plt.title("LoRA fine-tuning loss — SmolLM2-360M on Alpaca")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = OUTPUTS / "loss_curve.png"
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[plot] Loss curve saved to {out}")


def _dir_size_mb(path: Path) -> float:
    """Total size of a directory's files in MB."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def report_disk_savings(model, dtype: torch.dtype) -> None:
    """Print adapter-on-disk size vs the full base model — the LoRA deployment win."""
    adapter_mb = _dir_size_mb(ADAPTER_DIR)
    # Base model weight footprint = param count * bytes-per-element (2 for bf16).
    base_params = sum(p.numel() for p in model.get_base_model().parameters())
    bytes_per = torch.finfo(dtype).bits // 8
    base_mb = base_params * bytes_per / 1e6
    print("\n" + "=" * 70)
    print("DEPLOYMENT WIN: ship the adapter, not the model")
    print("=" * 70)
    print(f"  adapter on disk : {adapter_mb:8.1f} MB")
    print(f"  base model      : {base_mb:8.1f} MB  ({base_mb / 1000:.2f} GB)")
    print(f"  ratio           : adapter is {100 * adapter_mb / base_mb:.2f}% of the base")
    print("=" * 70 + "\n")


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    device, dtype, n_examples = pick_device_and_dtype()

    # ---- data -----------------------------------------------------------------
    model, tokenizer = load_base_model(device, dtype)
    dataset = load_formatted_dataset(tokenizer.eos_token, n_examples=n_examples)
    print_samples(dataset, n=2)

    # ---- BEFORE snapshot ------------------------------------------------------
    print("\n########## BEFORE: raw base model ##########")
    before = snapshot(model, tokenizer, device)
    write_report(before, after=None)

    # ---- attach LoRA + train --------------------------------------------------
    model = attach_lora(model)

    sft_config = SFTConfig(
        output_dir=str(OUTPUTS / "trainer"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",   # warm decay to ~0: stabilises the end of training
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="no",           # we save only the adapter ourselves, at the end
        bf16=(dtype == torch.bfloat16),
        max_length=MAX_LEN,
        dataset_text_field="text",
        packing=False,
        report_to=[],                 # no W&B/experiment trackers for a portfolio run
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("\n########## TRAINING ##########")
    t0 = time.time()
    trainer.train()
    print(f"[train] Done in {(time.time() - t0) / 60:.1f} min.")
    plot_loss_curve(trainer.state.log_history)

    # ---- save the adapter only ------------------------------------------------
    ADAPTER_DIR.mkdir(exist_ok=True)
    trainer.model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"[save] Adapter saved to {ADAPTER_DIR}")

    # ---- AFTER snapshot -------------------------------------------------------
    print("\n########## AFTER: LoRA fine-tuned model ##########")
    trainer.model.eval()
    after = snapshot(trainer.model, tokenizer, device)
    write_report(before, after=after)

    report_disk_savings(trainer.model, dtype)
    print("Done. See outputs/before_after.md and outputs/loss_curve.png.")


if __name__ == "__main__":
    main()
