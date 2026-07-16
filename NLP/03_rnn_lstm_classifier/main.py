"""RNN vs LSTM vs BiLSTM on IMDB sentiment — the sequence-model chapter of the NLP track.

Example 03. Where example 02 averaged word vectors (order-blind), a recurrent network reads
the review left-to-right, maintaining a hidden state — so word ORDER and context finally
matter. We train three configs with identical hyperparameters to isolate the architectural
effect: vanilla RNN (baseline, suffers vanishing gradients) -> LSTM (gated, remembers long
range) -> BiLSTM (reads both directions).

Optionally initializes the embedding layer with the Word2Vec vectors trained in example 02.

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

from data import (
    load_imdb_dataloaders, tokenize, MAX_LEN, PAD_IDX, Vocab,
)
from model import RNNClassifier

# --------------------------------------------------------------------------------------
# Constants — GPU defaults. CPU-fallback values in the trailing comments.
# --------------------------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_SIZE = 25_000        # full train set. CPU fallback: 10_000
TEST_SIZE = 25_000         # full test set.  CPU fallback: 10_000
EPOCHS = 8                 # per config.     CPU fallback: 3
BATCH_SIZE = 128           # CPU fallback: 64

EMBED_DIM = 100            # matches example 02's Word2Vec vector_size (for loading)
HIDDEN_DIM = 128
DROPOUT = 0.5
LR = 1e-3

# Baselines from earlier examples, hardcoded for the final comparison table.
#   TF-IDF (1+2-gram) + LogReg   -> example 01 run, 2026-07-16
#   Avg-Word2Vec + LogReg        -> example 02 run, 2026-07-16
TFIDF_BASELINE_ACC = 0.8996
AVG_EMBED_BASELINE_ACC = 0.8432

# Path to example 02's saved Word2Vec model (optional embedding initialization).
W2V_PATH = Path(__file__).resolve().parents[1] / "02_word_embeddings" / "outputs" / "word2vec.model"

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

# If no CUDA, shrink to the fallback subset so the example still finishes on CPU.
if DEVICE.type == "cpu":
    TRAIN_SIZE, TEST_SIZE, EPOCHS, BATCH_SIZE = 10_000, 10_000, 3, 64

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def load_pretrained_embeddings(vocab: Vocab) -> torch.Tensor | None:
    """Build an embedding matrix from example 02's Word2Vec, aligned to our vocab.

    Returns None (with a friendly message) if the file does not exist, so the example is
    self-contained. Rows for words missing from Word2Vec stay at their random init.
    """
    if not W2V_PATH.exists():
        print(f"[embeddings] {W2V_PATH.name} not found — using random init "
              f"(run example 02 first to enable Word2Vec init).")
        return None
    from gensim.models import Word2Vec  # local import: only needed on this path
    print(f"[embeddings] loading Word2Vec from {W2V_PATH}")
    wv = Word2Vec.load(str(W2V_PATH)).wv
    matrix = np.random.normal(scale=0.1, size=(len(vocab), EMBED_DIM)).astype(np.float32)
    matrix[PAD_IDX] = 0.0
    hits = 0
    for tok, idx in vocab.stoi.items():
        if tok in wv:
            matrix[idx] = wv[tok]
            hits += 1
    print(f"[embeddings] matched {hits:,}/{len(vocab):,} vocab words to Word2Vec vectors")
    return torch.tensor(matrix)


def run_epoch(model: nn.Module, loader, criterion, optimizer, train: bool) -> tuple[float, float]:
    """One pass; returns (avg_loss, accuracy). optimizer/train unused when evaluating."""
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for ids, lengths, labels in loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # tame RNN exploding grads
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += ((torch.sigmoid(logits) > 0.5).float() == labels).sum().item()
            n += labels.size(0)
    return total_loss / n, correct / n


def train_config(
    name: str, rnn_type: str, bidirectional: bool, vocab: Vocab,
    train_dl, test_dl, pretrained: torch.Tensor | None,
) -> tuple[list[float], float]:
    """Train one architecture; returns (val_acc_per_epoch, final_test_acc)."""
    print(f"\n===== Training {name} =====")
    model = RNNClassifier(
        vocab_size=len(vocab), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        rnn_type=rnn_type, bidirectional=bidirectional, dropout=DROPOUT,
        pad_idx=PAD_IDX, pretrained=pretrained, freeze_embed=False,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    val_curve: list[float] = []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, optimizer, train=True)
        val_loss, val_acc = run_epoch(model, test_dl, criterion, optimizer, train=False)
        val_curve.append(val_acc)
        print(f"  epoch {epoch}/{EPOCHS}  train_acc={tr_acc:.4f}  val_acc={val_acc:.4f}")
    print(f"  {name}: params={n_params:,}  time={time.time() - t0:.1f}s  "
          f"final_val_acc={val_curve[-1]:.4f}")
    return val_curve, val_curve[-1]


def plot_curves(curves: dict[str, list[float]], path: Path) -> None:
    """Validation-accuracy curves for all three configs on one figure."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, curve in curves.items():
        ax.plot(range(1, len(curve) + 1), curve, marker="o", label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.set_title("RNN vs LSTM vs BiLSTM — validation accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device: {DEVICE}  |  train={TRAIN_SIZE:,} test={TEST_SIZE:,} "
          f"epochs={EPOCHS} batch={BATCH_SIZE}")

    train_dl, test_dl, vocab = load_imdb_dataloaders(TRAIN_SIZE, TEST_SIZE, BATCH_SIZE, SEED)
    print(f"Vocab size: {len(vocab):,}  (MAX_LEN={MAX_LEN})")
    pretrained = load_pretrained_embeddings(vocab)

    configs = [
        ("Vanilla RNN", "rnn", False),
        ("LSTM", "lstm", False),
        ("BiLSTM", "lstm", True),
    ]
    curves: dict[str, list[float]] = {}
    finals: dict[str, float] = {}
    for name, rnn_type, bidir in configs:
        curve, final = train_config(name, rnn_type, bidir, vocab, train_dl, test_dl, pretrained)
        curves[name] = curve
        finals[name] = final

    plot_curves(curves, OUTPUT_DIR / "accuracy_curves.png")

    table = pd.DataFrame({
        "model": [
            "TF-IDF+LogReg (ex01)", "Avg-Word2Vec+LogReg (ex02)",
            "Vanilla RNN", "LSTM", "BiLSTM",
        ],
        "test_acc": [
            TFIDF_BASELINE_ACC, AVG_EMBED_BASELINE_ACC,
            finals["Vanilla RNN"], finals["LSTM"], finals["BiLSTM"],
        ],
    })
    print("\n===== FINAL COMPARISON =====")
    print(table.to_string(index=False))
    table.to_csv(OUTPUT_DIR / "results_table.csv", index=False)
    print(f"\nArtifacts written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
