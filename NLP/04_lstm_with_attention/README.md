# 04 — BiLSTM + Attention

Example 04 of the NLP track. The plain BiLSTM (example 03) squeezed the whole review into
one vector — its last hidden state. **Attention** keeps every hidden state and lets the
model *learn which words to look at*, producing both a better summary and an interpretable
picture of what it focused on.

## What it demonstrates

- **Additive (Bahdanau-style) attention** implemented by hand: score → softmax over time
  steps → weighted sum (see `model.py`, with shape annotations on every tensor op).
- Attention pooling vs last-hidden-state pooling, trained under an identical budget so the
  only variable is the pooling mechanism.
- **Attention heatmaps** (`visualize.py`, the highlight): 6 reviews rendered word-by-word,
  colored by attention weight — sentiment words visibly light up.

## The theory (5-10 sentences)

A BiLSTM produces one hidden state `h_t` per token, each a context-aware summary of the
review around position `t`. Last-hidden pooling keeps only `h_T`, forcing a single fixed
vector to remember everything — so decisive words get diluted. Attention instead scores
every hidden state with a small learned network, `score_t = v·tanh(W·h_t)`, then normalizes
the scores with a softmax so they sum to 1. These weights form a probability distribution
over positions: the model literally decides how much of each word to read. The pooled
representation is the weighted sum `Σ_t α_t·h_t`, biased toward the informative tokens.
Padding positions are masked to `-inf` before the softmax so they receive zero weight. The
same weights are fully interpretable — plotting them shows the words that drove the
decision, a rare and valuable window into a neural model. This "learn where to look" idea
is exactly the seed that the transformer (example 05) generalizes into self-attention.

## Install & run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py       # trains both models, saves the attention model + vocab
python visualize.py  # renders the attention heatmap from the saved model
```

Auto-detects CUDA and prints the device. GPU defaults: full 25k/25k, 8 epochs, batch 128;
CPU fallback 10k/3 epochs/batch 64 (constants at the top of `main.py`). Run **example 02
first** to enable Word2Vec embedding init. The data pipeline (`data.py`) is a self-contained
copy of example 03's.

## Expected output

On an RTX 4070 Ti Super (~3 min):

| model               | final val_acc | best val_acc |
|---------------------|---------------|--------------|
| Plain BiLSTM        | ~0.843        | ~0.859       |
| BiLSTM + Attention  | ~0.859        | ~0.882       |

Top-5 attended words per review (from `visualize.py`) — the model focuses on exactly the
sentiment carriers:

- pos: `wonderful, brilliant, ...` / `excellent, performances, loved` / `superb, beautifully, masterpiece`
- neg: `awful, boring, terrible` / `dull, predictable, waste` / `worst, poorly, ...`

Artifacts in `outputs/`: `attention_heatmap.png`, `attn_model.pt`, `vocab.pkl`.

## What I learned

- **Attention gives a consistent accuracy bump** over last-hidden pooling at equal budget,
  and converges faster.
- The **heatmap is the payoff**: attention weights land squarely on `wonderful`/`awful`/
  `worst`, confirming the model is reading the right words — interpretability the plain
  BiLSTM cannot offer.
- Masking pad positions before the softmax is essential; without it, attention leaks weight
  onto padding.
- This "score → softmax → weighted sum" pattern is a single-query special case of the
  self-attention that powers transformers next.
