"""Transformer finale — the capstone of the NLP track (example 05).

Runs Part A (transformer from scratch) then Part B (fine-tune DistilBERT), then prints THE
FINAL TABLE of the entire NLP progression and saves it as a bar chart:

    TF-IDF -> avg-embeddings -> RNN -> LSTM -> BiLSTM -> BiLSTM+attention
           -> scratch transformer -> DistilBERT

Run:  python main.py
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from data import load_dataloaders, MAX_LEN, PAD_IDX
from transformer_from_scratch import TransformerClassifier
from finetune_pretrained import finetune

# --------------------------------------------------------------------------------------
# Constants — GPU defaults. CPU-fallback values in trailing comments.
# --------------------------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Part A (scratch transformer)
A_TRAIN_SIZE = 25_000      # CPU fallback: 10_000
A_TEST_SIZE = 25_000       # CPU fallback: 10_000
A_EPOCHS = 8               # CPU fallback: 3
A_BATCH = 128              # CPU fallback: 64

# Part B (DistilBERT fine-tune)
B_TRAIN_SIZE = 25_000      # CPU/no-CUDA fallback: 5_000 (see below)
B_TEST_SIZE = 25_000       # CPU/no-CUDA fallback: 5_000
B_EPOCHS = 2
B_BATCH = 32               # fits easily in 16GB VRAM at max_length=256

# Model hyperparameters for the scratch transformer.
D_MODEL, HEADS, D_FF, LAYERS, DROPOUT, LR = 128, 4, 256, 2, 0.1, 3e-4

# Earlier NLP-track numbers, hardcoded for the capstone table.
# Sources: each example's own run on 2026-07-16.
BASELINES = {
    "TF-IDF": 0.8996,            # ex01: Tfidf(1+2-gram)+LogReg
    "Avg-Embed": 0.8432,         # ex02: avg-Word2Vec+LogReg
    "RNN": 0.7392,               # ex03: vanilla RNN
    "LSTM": 0.8190,              # ex03: LSTM
    "BiLSTM": 0.8536,            # ex03/04: BiLSTM
    "BiLSTM+Attn": 0.8588,       # ex04: BiLSTM + attention
}

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

if DEVICE.type == "cpu":
    A_TRAIN_SIZE, A_TEST_SIZE, A_EPOCHS, A_BATCH = 10_000, 10_000, 3, 64
    B_TRAIN_SIZE, B_TEST_SIZE = 5_000, 5_000
    print("WARNING: no CUDA detected — using reduced subsets. Part B (DistilBERT) on CPU "
          "is slow; expect ~15-30 min even on the 5k subset.")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def run_epoch(model: nn.Module, loader, criterion, optimizer, scaler, train: bool) -> float:
    """One pass; returns accuracy. Uses fp16 autocast on CUDA (near-free speedup)."""
    model.train() if train else model.eval()
    correct, n = 0, 0
    use_amp = DEVICE.type == "cuda"
    with torch.set_grad_enabled(train):
        for ids, pad_mask, labels in loader:
            ids, pad_mask, labels = ids.to(DEVICE), pad_mask.to(DEVICE), labels.to(DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                logits = model(ids, pad_mask)
                loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            correct += ((torch.sigmoid(logits) > 0.5).float() == labels).sum().item()
            n += labels.size(0)
    return correct / n


def train_scratch_transformer(vocab_size: int, train_dl, test_dl) -> float:
    """Part A: train the from-scratch transformer; return test accuracy."""
    print(f"\n[Part A] Training scratch Transformer "
          f"(d_model={D_MODEL}, heads={HEADS}, layers={LAYERS})")
    model = TransformerClassifier(
        vocab_size=vocab_size, d_model=D_MODEL, heads=HEADS, d_ff=D_FF,
        num_layers=LAYERS, dropout=DROPOUT, max_len=MAX_LEN, pad_idx=PAD_IDX,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")

    t0, acc = time.time(), 0.0
    for epoch in range(1, A_EPOCHS + 1):
        tr = run_epoch(model, train_dl, criterion, optimizer, scaler, train=True)
        acc = run_epoch(model, test_dl, criterion, optimizer, scaler, train=False)
        print(f"  epoch {epoch}/{A_EPOCHS}  train_acc={tr:.4f}  val_acc={acc:.4f}")
    print(f"[Part A] scratch Transformer: params={n_params:,}  "
          f"time={time.time() - t0:.0f}s  test_acc={acc:.4f}")
    return acc


def plot_capstone(results: dict[str, float], path: Path) -> None:
    """Bar chart of the full NLP-track progression — the portfolio capstone figure."""
    names = list(results.keys())
    accs = list(results.values())
    colors = ["#adb5bd"] * (len(names) - 2) + ["#2a9d8f", "#264653"]  # highlight the finale
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(names, accs, color=colors)
    ax.set_ylim(0.70, 0.95)
    ax.set_ylabel("test accuracy")
    ax.set_title("NLP track: accuracy across techniques (IMDB sentiment)")
    ax.set_xticklabels(names, rotation=30, ha="right")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.003, f"{acc:.3f}",
                ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device: {DEVICE}")

    # ---- Part A ----
    train_dl, test_dl, vocab = load_dataloaders(A_TRAIN_SIZE, A_TEST_SIZE, A_BATCH, SEED)
    print(f"Vocab size: {len(vocab):,}  (MAX_LEN={MAX_LEN})")
    scratch_acc = train_scratch_transformer(len(vocab), train_dl, test_dl)

    # ---- Part B ----
    distilbert_acc = finetune(DEVICE, B_TRAIN_SIZE, B_TEST_SIZE, B_EPOCHS, B_BATCH, SEED)

    # ---- Capstone table + chart ----
    results = dict(BASELINES)
    results["Scratch-TF"] = round(scratch_acc, 4)
    results["DistilBERT"] = round(distilbert_acc, 4)

    table = pd.DataFrame({"technique": list(results.keys()), "test_acc": list(results.values())})
    print("\n===== FINAL NLP-TRACK TABLE =====")
    print(table.to_string(index=False))
    table.to_csv(OUTPUT_DIR / "final_results.csv", index=False)
    plot_capstone(results, OUTPUT_DIR / "nlp_track_capstone.png")
    print(f"\nCapstone chart + table written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
