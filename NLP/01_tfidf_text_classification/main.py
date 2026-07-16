"""Classical NLP baseline: TF-IDF + linear models for IMDB sentiment classification.

This is example 01 of the NLP track. It establishes the *baseline* accuracy that every
later, more sophisticated model (embeddings, LSTMs, transformers) will be measured against.

The whole point of a classical baseline is to answer: "how far can a bag-of-words model
with no notion of word order or meaning actually get?" The answer for sentiment is
"surprisingly far" (~88-90%), which is exactly why it is the honest yardstick.

Run:  python main.py
"""

from __future__ import annotations

import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless backend: we save PNGs, never call plt.show()
import matplotlib.pyplot as plt

from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix

# --------------------------------------------------------------------------------------
# Constants (tune here). This example runs entirely on CPU in a couple of minutes, so
# there is no GPU/CPU split — TF-IDF + linear models never touch the GPU.
# --------------------------------------------------------------------------------------
SEED = 42
MAX_FEATURES = 40_000          # cap the vocabulary so the sparse matrices stay small
MIN_DF = 5                     # ignore terms appearing in < 5 documents (rare noise)
TOP_K_FEATURES = 20            # how many most-positive / most-negative words to display

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

# Reproducibility: pin every RNG we might touch.
random.seed(SEED)
np.random.seed(SEED)


# --------------------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------------------
def load_imdb() -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Load the full IMDB reviews dataset (25k train / 25k test).

    TF-IDF + a linear classifier handle 50k documents on CPU in seconds, so unlike the
    deep-learning examples there is no need to subsample. Returns raw review strings and
    integer labels (0 = negative, 1 = positive).
    """
    print("[1/6] Loading IMDB dataset via `datasets` (cached after first run)...")
    ds = load_dataset("stanfordnlp/imdb")
    train_texts = list(ds["train"]["text"])
    train_labels = np.array(ds["train"]["label"])
    test_texts = list(ds["test"]["text"])
    test_labels = np.array(ds["test"]["label"])
    print(f"      train={len(train_texts):,}  test={len(test_texts):,}  "
          f"(positive share train={train_labels.mean():.2f})")
    return train_texts, train_labels, test_texts, test_labels


# --------------------------------------------------------------------------------------
# 2. Preprocessing
# --------------------------------------------------------------------------------------
_HTML_TAG = re.compile(r"<[^>]+>")
_NON_WORD = re.compile(r"[^a-z0-9\s]")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML tags, drop punctuation.

    What TF-IDF *needs*:
      - lowercasing, so "Great" and "great" map to the same feature.
      - stripping IMDB's leftover <br /> tags, which are pure noise.
      - removing punctuation, which TF-IDF would otherwise treat as tokens.

    What TF-IDF does *not* need:
      - Stemming/lemmatization. It is optional here and we skip it on purpose: TF-IDF
        keys on exact surface strings, so "movie"/"movies" become two features. Stemming
        would merge them (slightly denser signal), but modern practice leans on n-grams
        + a large vocabulary instead, because stemming is lossy ("universal" -> "univers")
        and language-specific. The accuracy difference on IMDB is marginal, so we keep the
        pipeline simple and transparent.
      - Stop-word removal is left to the vectorizer's `stop_words="english"` option, which
        we compare implicitly by keeping the vocabulary large; IDF already down-weights
        ubiquitous words automatically.
    """
    text = text.lower()
    text = _HTML_TAG.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return text


# --------------------------------------------------------------------------------------
# 3. TF-IDF theory (formula lives here so reviewers see the math next to the code)
# --------------------------------------------------------------------------------------
# TF-IDF turns a document into a vector where each dimension is a term, weighting terms
# that are frequent in THIS document but rare across the corpus.
#
#   tf(t, d)          = count of term t in document d
#   sublinear tf      = 1 + log(tf)          # dampens: the 10th "good" is not 10x the 1st
#   idf(t)            = log((1 + N) / (1 + df(t))) + 1   # sklearn's smoothed idf
#                       where N = number of documents, df(t) = docs containing t
#   tfidf(t, d)       = sublinear_tf(t, d) * idf(t)
#   final vectors are L2-normalized so review length does not dominate.
#
# CountVectorizer, by contrast, stops at raw tf — no idf, no normalization. Comparing the
# two below shows exactly what the idf term buys us.


# --------------------------------------------------------------------------------------
# 4. Vectorizer x model grid
# --------------------------------------------------------------------------------------
def run_grid(
    train_texts: list[str],
    train_labels: np.ndarray,
    test_texts: list[str],
    test_labels: np.ndarray,
) -> tuple[pd.DataFrame, LogisticRegression, TfidfVectorizer]:
    """Fit every (vectorizer, ngram, model) combination and collect test accuracy.

    Returns the results table plus the best LogisticRegression + its TF-IDF vectorizer,
    which we reuse for the interpretability demo and confusion matrix (LinearSVC has no
    predict_proba but exposes coef_ just the same; we keep LR for the downstream demo
    because its coefficients read most cleanly as "log-odds per word").
    """
    vectorizers = {
        "Count(1-gram)": CountVectorizer(ngram_range=(1, 1), min_df=MIN_DF,
                                         max_features=MAX_FEATURES),
        "Count(1+2-gram)": CountVectorizer(ngram_range=(1, 2), min_df=MIN_DF,
                                           max_features=MAX_FEATURES),
        "Tfidf(1-gram)": TfidfVectorizer(ngram_range=(1, 1), min_df=MIN_DF,
                                         max_features=MAX_FEATURES, sublinear_tf=True),
        "Tfidf(1+2-gram)": TfidfVectorizer(ngram_range=(1, 2), min_df=MIN_DF,
                                           max_features=MAX_FEATURES, sublinear_tf=True),
    }
    models = {
        "LogReg": lambda: LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
        "LinearSVC": lambda: LinearSVC(C=1.0, random_state=SEED),
    }

    rows: list[dict[str, object]] = []
    best_acc = -1.0
    best_lr: LogisticRegression | None = None
    best_vec: TfidfVectorizer | None = None

    print("[4/6] Running vectorizer x model grid...")
    for vec_name, vectorizer in vectorizers.items():
        t0 = time.time()
        x_train = vectorizer.fit_transform(train_texts)
        x_test = vectorizer.transform(test_texts)
        fit_time = time.time() - t0
        for model_name, make_model in models.items():
            model = make_model()
            model.fit(x_train, train_labels)
            acc = accuracy_score(test_labels, model.predict(x_test))
            rows.append({
                "vectorizer": vec_name,
                "model": model_name,
                "features": x_train.shape[1],
                "test_acc": round(acc, 4),
                "vec_fit_s": round(fit_time, 1),
            })
            print(f"      {vec_name:16s} + {model_name:10s} -> acc={acc:.4f}  "
                  f"(features={x_train.shape[1]:,})")
            # Keep the best TF-IDF + LogReg pair for the interpretability demo.
            if isinstance(vectorizer, TfidfVectorizer) and model_name == "LogReg" and acc > best_acc:
                best_acc = acc
                best_lr = model
                best_vec = vectorizer

    results = pd.DataFrame(rows).sort_values("test_acc", ascending=False).reset_index(drop=True)
    assert best_lr is not None and best_vec is not None
    return results, best_lr, best_vec


# --------------------------------------------------------------------------------------
# 5. Interpretability: most positive / negative words (the highlight)
# --------------------------------------------------------------------------------------
def top_features(model: LogisticRegression, vectorizer: TfidfVectorizer,
                 k: int = TOP_K_FEATURES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the k features with the largest positive and largest negative coefficients.

    A linear model over TF-IDF is fully interpretable: coef_[i] is the log-odds shift that
    feature i contributes toward the positive class. Large positive coefficients = words
    that push a review toward "positive"; large negative = toward "negative". This is the
    payoff of classical models — you can literally read what the model learned.
    """
    names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_.ravel()
    order = np.argsort(coefs)
    neg = pd.DataFrame({"word": names[order[:k]], "coef": coefs[order[:k]]})
    pos = pd.DataFrame({"word": names[order[-k:][::-1]], "coef": coefs[order[-k:][::-1]]})
    return pos, neg


def plot_top_features(pos: pd.DataFrame, neg: pd.DataFrame, path: Path) -> None:
    """Horizontal bar chart of the most sentiment-bearing words."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    axes[0].barh(pos["word"][::-1], pos["coef"][::-1], color="#2a9d8f")
    axes[0].set_title(f"Top {len(pos)} POSITIVE words (LogReg coef)")
    axes[0].set_xlabel("coefficient (log-odds toward positive)")
    axes[1].barh(neg["word"], neg["coef"], color="#e76f51")
    axes[1].set_title(f"Top {len(neg)} NEGATIVE words (LogReg coef)")
    axes[1].set_xlabel("coefficient (log-odds toward negative)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 6. Confusion matrix
# --------------------------------------------------------------------------------------
def plot_confusion(model: LogisticRegression, vectorizer: TfidfVectorizer,
                   test_texts: list[str], test_labels: np.ndarray, path: Path) -> None:
    """Save a 2x2 confusion matrix heatmap for the best model."""
    preds = model.predict(vectorizer.transform(test_texts))
    cm = confusion_matrix(test_labels, preds)
    labels = ["negative", "positive"]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix — best TF-IDF + LogReg")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_texts, train_labels, test_texts, test_labels = load_imdb()

    print("[2/6] Cleaning text (lowercase / strip HTML / drop punctuation)...")
    train_clean = [clean_text(t) for t in train_texts]
    test_clean = [clean_text(t) for t in test_texts]
    print(f"      example before: {train_texts[0][:80]!r}")
    print(f"      example after : {train_clean[0][:80]!r}")

    print("[3/6] TF-IDF theory printed in source comments (tf * idf, sublinear tf).")

    results, best_lr, best_vec = run_grid(train_clean, train_labels, test_clean, test_labels)

    print("\n===== RESULTS TABLE =====")
    print(results.to_string(index=False))
    results.to_csv(OUTPUT_DIR / "results_table.csv", index=False)

    print("\n[5/6] Most positive / negative words (best TF-IDF + LogReg):")
    pos, neg = top_features(best_lr, best_vec)
    side = pd.concat(
        [pos.rename(columns={"word": "positive_word", "coef": "pos_coef"}).reset_index(drop=True),
         neg.rename(columns={"word": "negative_word", "coef": "neg_coef"}).reset_index(drop=True)],
        axis=1,
    )
    print(side.to_string(index=False))
    plot_top_features(pos, neg, OUTPUT_DIR / "top_features.png")

    print("\n[6/6] Saving confusion matrix...")
    plot_confusion(best_lr, best_vec, test_clean, test_labels, OUTPUT_DIR / "confusion_matrix.png")

    best = results.iloc[0]
    print(f"\nDONE. Best config: {best['vectorizer']} + {best['model']} "
          f"-> {best['test_acc']:.4f} test accuracy.")
    print(f"Artifacts written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
