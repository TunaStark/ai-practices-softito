"""Render attention weights as word-level heatmaps — the highlight of example 04.

Loads the trained attention model saved by main.py and, for 6 hand-picked reviews
(3 positive / 3 negative), colors each word by how much attention the model placed on it.
Sentiment-bearing words ("wonderful", "awful", ...) should visibly light up, giving a
direct, human-readable view of what the model learned to focus on.

Run main.py first, then:  python visualize.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import tokenize, MAX_LEN
from model import AttnBiLSTM

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
EMBED_DIM, HIDDEN_DIM = 100, 128

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3 positive / 3 negative short reviews (kept short so the heatmap is readable).
REVIEWS: list[tuple[str, str]] = [
    ("pos", "an absolutely wonderful film with brilliant acting and a heartwarming story"),
    ("pos", "the plot was engaging and the performances were excellent i loved every minute"),
    ("pos", "a masterpiece beautifully shot with a superb and moving soundtrack"),
    ("neg", "a boring and awful movie the acting was terrible and the plot made no sense"),
    ("neg", "what a waste of time dull predictable and painfully stupid dialogue"),
    ("neg", "the worst film i have seen this year poorly written and horribly acted"),
]


def load_model_and_vocab() -> tuple[AttnBiLSTM, object]:
    """Load the trained attention model + vocab saved by main.py."""
    with open(OUTPUT_DIR / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    model = AttnBiLSTM(vocab_size=len(vocab), embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                       use_attention=True).to(DEVICE)
    model.load_state_dict(torch.load(OUTPUT_DIR / "attn_model.pt", map_location=DEVICE))
    model.eval()
    return model, vocab


def attention_for(model: AttnBiLSTM, vocab, text: str) -> tuple[list[str], np.ndarray, float]:
    """Run one review; return (tokens, attention weights, positive probability)."""
    tokens = tokenize(text)[:MAX_LEN]
    ids = torch.tensor([vocab.encode(tokens)], dtype=torch.long, device=DEVICE)
    lengths = torch.tensor([len(tokens)], dtype=torch.long)
    with torch.no_grad():
        logit, weights = model(ids, lengths)
    prob = torch.sigmoid(logit).item()
    return tokens, weights.squeeze(0).cpu().numpy()[: len(tokens)], prob


def plot_heatmaps(rows: list[tuple[str, list[str], np.ndarray, float]], path: Path) -> None:
    """One horizontal color-strip per review; each cell a word tinted by attention weight."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 1.5 * len(rows)))
    for ax, (label, tokens, weights, prob) in zip(axes, rows):
        w = weights / (weights.max() + 1e-9)  # normalize per-review for visible contrast
        ax.imshow(w[np.newaxis, :], cmap="Reds", aspect="auto")
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
        ax.set_yticks([])
        pred = "POS" if prob > 0.5 else "NEG"
        ax.set_ylabel(f"true={label}\npred={pred} ({prob:.2f})", fontsize=8, rotation=0,
                      ha="right", va="center", labelpad=40)
    fig.suptitle("Attention weights per word (darker = more attended)", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not (OUTPUT_DIR / "attn_model.pt").exists():
        print("No trained model found. Run `python main.py` first.")
        return

    model, vocab = load_model_and_vocab()
    print(f"Device: {DEVICE}\nTop-5 attended words per review:\n")

    rows = []
    for label, text in REVIEWS:
        tokens, weights, prob = attention_for(model, vocab, text)
        rows.append((label, tokens, weights, prob))
        top_idx = np.argsort(weights)[::-1][:5]
        top = [tokens[i] for i in top_idx]
        print(f"  [{label}] pred_prob={prob:.2f}  top-5: {top}")

    plot_heatmaps(rows, OUTPUT_DIR / "attention_heatmap.png")
    print(f"\nSaved attention heatmap to {OUTPUT_DIR / 'attention_heatmap.png'}")


if __name__ == "__main__":
    main()
