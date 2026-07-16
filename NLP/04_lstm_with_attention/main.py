"""BiLSTM + attention vs plain BiLSTM on IMDB — example 04 of the NLP track.

Trains the two models under an identical budget so the ONLY difference is attention pooling
vs last-hidden-state pooling. After training, saves the attention model + vocab so
visualize.py can render attention heatmaps (the highlight of this example).

Run:  python main.py       # trains both, saves model + vocab
      python visualize.py  # renders attention heatmaps from the saved model
"""

from __future__ import annotations

import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import load_imdb_dataloaders, MAX_LEN, PAD_IDX, Vocab
from model import AttnBiLSTM

# --------------------------------------------------------------------------------------
# Constants — GPU defaults. CPU-fallback values in trailing comments.
# --------------------------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_SIZE = 25_000        # CPU fallback: 10_000
TEST_SIZE = 25_000         # CPU fallback: 10_000
EPOCHS = 8                 # CPU fallback: 3
BATCH_SIZE = 128           # CPU fallback: 64

EMBED_DIM = 100            # matches example 02 Word2Vec vectors
HIDDEN_DIM = 128
DROPOUT = 0.5
LR = 1e-3

# Path to example 02's Word2Vec (optional embedding init).
W2V_PATH = Path(__file__).resolve().parents[1] / "02_word_embeddings" / "outputs" / "word2vec.model"

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

if DEVICE.type == "cpu":
    TRAIN_SIZE, TEST_SIZE, EPOCHS, BATCH_SIZE = 10_000, 10_000, 3, 64

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def load_pretrained_embeddings(vocab: Vocab) -> torch.Tensor | None:
    """Build an embedding matrix from example 02's Word2Vec, aligned to our vocab."""
    if not W2V_PATH.exists():
        print(f"[embeddings] {W2V_PATH.name} not found — random init "
              f"(run example 02 first to enable Word2Vec init).")
        return None
    from gensim.models import Word2Vec
    print(f"[embeddings] loading Word2Vec from {W2V_PATH}")
    wv = Word2Vec.load(str(W2V_PATH)).wv
    matrix = np.random.normal(scale=0.1, size=(len(vocab), EMBED_DIM)).astype(np.float32)
    matrix[PAD_IDX] = 0.0
    hits = sum(_fill(matrix, vocab, wv))
    print(f"[embeddings] matched {hits:,}/{len(vocab):,} vocab words")
    return torch.tensor(matrix)


def _fill(matrix: np.ndarray, vocab: Vocab, wv) -> list[int]:
    """Copy matching Word2Vec rows into `matrix`; return 1/0 hit flags."""
    flags = []
    for tok, idx in vocab.stoi.items():
        if tok in wv:
            matrix[idx] = wv[tok]
            flags.append(1)
        else:
            flags.append(0)
    return flags


def run_epoch(model: nn.Module, loader, criterion, optimizer, train: bool) -> tuple[float, float]:
    """One pass; returns (avg_loss, accuracy)."""
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for ids, lengths, labels in loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            logits, _ = model(ids, lengths)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += ((torch.sigmoid(logits) > 0.5).float() == labels).sum().item()
            n += labels.size(0)
    return total_loss / n, correct / n


def train_model(name: str, use_attention: bool, vocab: Vocab, train_dl, test_dl,
                pretrained: torch.Tensor | None) -> tuple[AttnBiLSTM, float]:
    """Train one model; returns (model, final_test_acc)."""
    print(f"\n===== Training {name} =====")
    model = AttnBiLSTM(
        vocab_size=len(vocab), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
        use_attention=use_attention, dropout=DROPOUT, pad_idx=PAD_IDX,
        pretrained=pretrained, freeze_embed=False,
    ).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_acc, t0 = 0.0, time.time()
    for epoch in range(1, EPOCHS + 1):
        _, tr_acc = run_epoch(model, train_dl, criterion, optimizer, train=True)
        _, val_acc = run_epoch(model, test_dl, criterion, optimizer, train=False)
        best_acc = max(best_acc, val_acc)
        print(f"  epoch {epoch}/{EPOCHS}  train_acc={tr_acc:.4f}  val_acc={val_acc:.4f}")
    print(f"  {name}: time={time.time() - t0:.1f}s  final_val_acc={val_acc:.4f}  "
          f"best={best_acc:.4f}")
    return model, val_acc


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device: {DEVICE}  |  train={TRAIN_SIZE:,} test={TEST_SIZE:,} "
          f"epochs={EPOCHS} batch={BATCH_SIZE}")

    train_dl, test_dl, vocab = load_imdb_dataloaders(TRAIN_SIZE, TEST_SIZE, BATCH_SIZE, SEED)
    print(f"Vocab size: {len(vocab):,}  (MAX_LEN={MAX_LEN})")
    pretrained = load_pretrained_embeddings(vocab)

    plain, plain_acc = train_model("Plain BiLSTM", False, vocab, train_dl, test_dl, pretrained)
    attn, attn_acc = train_model("BiLSTM + Attention", True, vocab, train_dl, test_dl, pretrained)

    print("\n===== FINAL COMPARISON =====")
    print(f"  Plain BiLSTM        : {plain_acc:.4f}")
    print(f"  BiLSTM + Attention  : {attn_acc:.4f}")

    # Save the attention model + vocab for visualize.py.
    torch.save(attn.state_dict(), OUTPUT_DIR / "attn_model.pt")
    with open(OUTPUT_DIR / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    print(f"\nSaved attention model + vocab to {OUTPUT_DIR}. Run visualize.py for heatmaps.")


if __name__ == "__main__":
    main()
