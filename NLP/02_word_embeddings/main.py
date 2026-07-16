"""Word embeddings compared: Word2Vec vs FastText vs pretrained GloVe.

Example 02 of the NLP track. Where TF-IDF (example 01) treats every word as an independent
one-hot column, embeddings map words into a dense vector space where *geometry encodes
meaning*: similar words land near each other, and directions capture relations
(king - man + woman ~ queen). This example trains two embeddings on IMDB text, loads a
pretrained one, compares them, and bridges back to classification.

Run:  python main.py
"""

from __future__ import annotations

import random
import re
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless: save PNGs, never plt.show()
import matplotlib.pyplot as plt
import pandas as pd

from datasets import load_dataset
from gensim.models import Word2Vec, FastText
import gensim.downloader as api
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --------------------------------------------------------------------------------------
# Constants. All CPU-friendly; embeddings train in ~1-2 min on the IMDB subset below.
# --------------------------------------------------------------------------------------
SEED = 42
CORPUS_SIZE = 20_000        # IMDB reviews used to train embeddings (raw text, no labels)
VECTOR_SIZE = 100           # embedding dimensionality (matches glove-wiki-gigaword-100)
WINDOW = 5                  # context window: how many neighbor words define "context"
MIN_COUNT = 5               # drop words seen < 5 times (too rare to learn a good vector)
EPOCHS = 5                  # passes over the corpus
NEGATIVE = 10               # negative samples per positive (approx. softmax cheaply)
WORKERS = 4                 # CPU threads
CLF_TRAIN = 20_000          # labeled docs for the bonus classifier
CLF_TEST = 5_000

# TF-IDF baseline from example 01 (best config: Tfidf 1+2-gram + LogReg). Source: that
# example's own run on 2026-07-16. Hardcoded so we can print the comparison here.
TFIDF_BASELINE_ACC = 0.8996

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

# Probe words reused across all three embeddings for an apples-to-apples comparison.
PROBE_WORDS = ["great", "boring", "actor"]

# ~30 hand-picked words for the 2D PCA plot: sentiment + movie vocabulary.
PLOT_WORDS = [
    "great", "excellent", "wonderful", "amazing", "brilliant", "superb", "fantastic",
    "good", "love", "enjoyed", "best", "perfect",
    "bad", "awful", "terrible", "boring", "worst", "horrible", "dull", "poor",
    "waste", "stupid", "annoying",
    "actor", "actress", "director", "film", "movie", "plot", "scene", "character",
]

random.seed(SEED)
np.random.seed(SEED)


# --------------------------------------------------------------------------------------
# 1. Corpus
# --------------------------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and keep alphabetic tokens only."""
    return _TOKEN.findall(text.lower())


def build_corpus() -> list[list[str]]:
    """Tokenized IMDB reviews used to *train* embeddings.

    Note the labels are ignored entirely: embeddings are **self-supervised** — the learning
    signal is "predict a word from its neighbors", which needs only raw text. This is why
    embeddings can be trained on far more data than any labeled task provides.
    """
    print(f"[1/7] Loading IMDB corpus ({CORPUS_SIZE:,} reviews, labels unused)...")
    ds = load_dataset("stanfordnlp/imdb", split="train")
    texts = ds.shuffle(seed=SEED).select(range(CORPUS_SIZE))["text"]
    corpus = [tokenize(t) for t in texts]
    n_tokens = sum(len(s) for s in corpus)
    print(f"      sentences={len(corpus):,}  total tokens={n_tokens:,}")
    return corpus


# --------------------------------------------------------------------------------------
# 2. Word2Vec
# --------------------------------------------------------------------------------------
def train_word2vec(corpus: list[list[str]]) -> Word2Vec:
    """Train skip-gram Word2Vec.

    CBOW vs skip-gram: CBOW predicts the center word from the average of its context (fast,
    good for frequent words); skip-gram predicts each context word from the center word
    (slower, but better on rare words and small corpora — hence sg=1 here). `window` sets
    the context radius; `negative` sampling turns the expensive full-softmax into a handful
    of binary "is this a real neighbor?" decisions, which is what makes training tractable.
    """
    print("[2/7] Training Word2Vec (skip-gram)...")
    t0 = time.time()
    model = Word2Vec(
        sentences=corpus, vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT,
        sg=1, negative=NEGATIVE, epochs=EPOCHS, workers=WORKERS, seed=SEED,
    )
    print(f"      vocab={len(model.wv):,}  trained in {time.time() - t0:.1f}s")
    model.save(str(OUTPUT_DIR / "word2vec.model"))  # example 03 loads this file
    return model


# --------------------------------------------------------------------------------------
# 3. FastText (killer feature: out-of-vocabulary words)
# --------------------------------------------------------------------------------------
def train_fasttext(corpus: list[list[str]]) -> FastText:
    """Train FastText, then demo OOV handling.

    FastText represents each word as the sum of its character n-gram vectors. So even a word
    it never saw ("fantasttic") still gets a vector from its shared subwords ("fant", "stic",
    ...), landing near the correct region. Word2Vec has no such fallback and raises KeyError.
    """
    print("[3/7] Training FastText (subword n-grams)...")
    t0 = time.time()
    model = FastText(
        sentences=corpus, vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT,
        sg=1, negative=NEGATIVE, epochs=EPOCHS, workers=WORKERS, seed=SEED,
    )
    print(f"      vocab={len(model.wv):,}  trained in {time.time() - t0:.1f}s")
    return model


def demo_oov(w2v: Word2Vec, ft: FastText, misspelling: str = "fantasttic") -> None:
    """Side-by-side OOV behavior: Word2Vec fails, FastText recovers."""
    print(f"\n[OOV demo] vector for misspelled word {misspelling!r}:")
    try:
        _ = w2v.wv[misspelling]
        print("      Word2Vec : (unexpectedly in vocab)")
    except KeyError:
        print("      Word2Vec : KeyError — word not in vocabulary, no vector.")
    vec = ft.wv[misspelling]  # works via character n-grams
    near = ft.wv.most_similar(misspelling, topn=3)
    print(f"      FastText : vector ok (dim={vec.shape[0]}), nearest -> "
          f"{[w for w, _ in near]}")


# --------------------------------------------------------------------------------------
# 4. Pretrained GloVe
# --------------------------------------------------------------------------------------
def load_glove():
    """Load pretrained GloVe vectors (glove-wiki-gigaword-100), cached by gensim.

    GloVe differs from Word2Vec conceptually: Word2Vec learns from *local* context windows
    one example at a time, while GloVe factorizes a *global* word-word co-occurrence matrix
    built from the whole corpus at once. Both end up in similar geometric spaces, but GloVe
    bakes in corpus-wide statistics directly. These vectors were trained on 6B tokens of
    Wikipedia+Gigaword — far more than our 20k reviews — so expect cleaner neighborhoods.
    """
    print("[4/7] Loading pretrained GloVe (glove-wiki-gigaword-100, ~130MB, cached)...")
    try:
        return api.load("glove-wiki-gigaword-100")
    except Exception as exc:  # noqa: BLE001 — surface any download/offline failure clearly
        print(f"      ERROR: could not download GloVe ({exc}).")
        print("      Connect to the internet once to cache it, then re-run. Skipping GloVe.")
        return None


# --------------------------------------------------------------------------------------
# 5. Neighbors + analogy comparison
# --------------------------------------------------------------------------------------
def compare_neighbors(models: dict[str, object]) -> None:
    """Nearest neighbors for each probe word across all embeddings, plus the classic analogy."""
    print("\n[5/7] Nearest neighbors per probe word (top-5):")
    rows: list[dict[str, str]] = []
    for word in PROBE_WORDS:
        row: dict[str, str] = {"probe": word}
        for name, model in models.items():
            wv = model.wv if hasattr(model, "wv") else model
            if word in wv:
                row[name] = ", ".join(w for w, _ in wv.most_similar(word, topn=5))
            else:
                row[name] = "(OOV)"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n[analogy] king - man + woman = ? (top-3):")
    for name, model in models.items():
        wv = model.wv if hasattr(model, "wv") else model
        try:
            res = wv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
            print(f"      {name:10s}: {[w for w, _ in res]}")
        except KeyError:
            print(f"      {name:10s}: (some word OOV)")


# --------------------------------------------------------------------------------------
# 6. PCA 2D visualization
# --------------------------------------------------------------------------------------
def plot_pca(models: dict[str, object], path: Path) -> None:
    """One subplot per embedding: PCA of PLOT_WORDS to 2D."""
    print("\n[6/7] PCA 2D plot of hand-picked words...")
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 7))
    if len(models) == 1:
        axes = [axes]
    for ax, (name, model) in zip(axes, models.items()):
        wv = model.wv if hasattr(model, "wv") else model
        words = [w for w in PLOT_WORDS if w in wv]
        mat = np.array([wv[w] for w in words])
        pts = PCA(n_components=2, random_state=SEED).fit_transform(mat)
        # color positive-ish green, negative-ish red, neutral/movie gray
        pos = {"great", "excellent", "wonderful", "amazing", "brilliant", "superb",
               "fantastic", "good", "love", "enjoyed", "best", "perfect"}
        neg = {"bad", "awful", "terrible", "boring", "worst", "horrible", "dull",
               "poor", "waste", "stupid", "annoying"}
        for (x, y), w in zip(pts, words):
            c = "#2a9d8f" if w in pos else "#e76f51" if w in neg else "#6c757d"
            ax.scatter(x, y, color=c, s=30)
            ax.annotate(w, (x, y), fontsize=8, alpha=0.85)
        ax.set_title(f"{name} — PCA(2D)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 7. Bonus bridge: average-embedding document vectors + LogisticRegression
# --------------------------------------------------------------------------------------
def doc_vector(tokens: list[str], wv, dim: int) -> np.ndarray:
    """Mean of the embeddings of in-vocab tokens (zeros if none)."""
    vecs = [wv[t] for t in tokens if t in wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(dim, dtype=np.float32)


def bonus_classifier(w2v: Word2Vec) -> float:
    """Average-of-embeddings + LogisticRegression, compared to the TF-IDF baseline.

    This is the bridge to the neural examples: a document becomes the *mean* of its word
    vectors — a fixed-size dense vector regardless of length. It throws away word order
    (which is exactly what LSTMs/transformers will later recover), so expect it to trail the
    TF-IDF bigram baseline. That gap is the whole motivation for the rest of the track.
    """
    print("\n[7/7] Bonus: averaged-Word2Vec document vectors + LogReg...")
    ds = load_dataset("stanfordnlp/imdb")
    tr = ds["train"].shuffle(seed=SEED).select(range(CLF_TRAIN))
    te = ds["test"].shuffle(seed=SEED).select(range(CLF_TEST))
    wv, dim = w2v.wv, VECTOR_SIZE
    x_tr = np.array([doc_vector(tokenize(t), wv, dim) for t in tr["text"]])
    x_te = np.array([doc_vector(tokenize(t), wv, dim) for t in te["text"]])
    clf = LogisticRegression(max_iter=1000, random_state=SEED).fit(x_tr, np.array(tr["label"]))
    acc = accuracy_score(np.array(te["label"]), clf.predict(x_te))
    print(f"      avg-embedding acc = {acc:.4f}   vs   TF-IDF baseline = {TFIDF_BASELINE_ACC:.4f}")
    return acc


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    corpus = build_corpus()
    w2v = train_word2vec(corpus)
    ft = train_fasttext(corpus)
    demo_oov(w2v, ft)
    glove = load_glove()

    models: dict[str, object] = {"Word2Vec": w2v, "FastText": ft}
    if glove is not None:
        models["GloVe"] = glove

    compare_neighbors(models)
    plot_pca(models, OUTPUT_DIR / "embeddings_pca.png")
    acc = bonus_classifier(w2v)

    print("\n===== SUMMARY =====")
    print(f"  TF-IDF baseline (ex.01)      : {TFIDF_BASELINE_ACC:.4f}")
    print(f"  Avg-Word2Vec + LogReg (ex.02): {acc:.4f}")
    print(f"Artifacts written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
