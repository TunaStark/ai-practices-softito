# 01 — TF-IDF Text Classification (classical NLP baseline)

The first example of the NLP track. It sets the **baseline accuracy** that every later,
fancier model (word embeddings, LSTMs, attention, transformers) will be compared against.
Task: IMDB movie-review **sentiment classification** (positive vs negative), the same task
used throughout the track so the numbers are directly comparable.

## What it demonstrates

- Loading the full IMDB dataset (25k train / 25k test) with the `datasets` library.
- Text preprocessing for bag-of-words: lowercasing, HTML-tag stripping, punctuation removal
  (and *why stemming is optional* here).
- `CountVectorizer` vs `TfidfVectorizer`, unigrams vs uni+bigrams, `LogisticRegression`
  vs `LinearSVC` — a small grid presented as a results table.
- **Model interpretability**: the top-20 most positive and most negative words by linear
  coefficient — the highlight of the example.
- A confusion matrix for the best model.

## The theory (TF-IDF in a nutshell)

A bag-of-words model represents each document as a vector over the vocabulary, ignoring
word order. Raw counts over-weight common words, so TF-IDF re-weights each term by how
*informative* it is. **Term frequency** `tf(t,d)` counts term `t` in document `d`; we use
*sublinear* tf, `1 + log(tf)`, so the 10th occurrence of "good" is not worth 10× the first.
**Inverse document frequency** `idf(t) = log((1+N)/(1+df(t))) + 1` down-weights terms that
appear in many documents (like "movie") and up-weights rare, discriminative ones. The final
weight is `tfidf = sublinear_tf · idf`, and vectors are L2-normalized so long reviews do not
dominate. A **linear classifier** on top is fully interpretable: each weight is the log-odds
that a word contributes toward "positive". Adding **bigrams** lets the model capture short
phrases like "not good" or "the worst" that unigrams miss — which is exactly why the
uni+bigram TF-IDF configuration wins. This whole pipeline has no notion of word meaning or
order beyond bigrams, yet reaches ~90% — the honest yardstick for the deep models to beat.

## Install & run

```bash
# from the repo-root virtual environment
pip install -r requirements.txt
python main.py
```

CPU-only, no GPU needed. Runs in ~1 minute after the dataset is cached (first run downloads
IMDB via Hugging Face `datasets`).

## Expected output

Console prints a results table; the best configuration is **TF-IDF (uni+bigram) +
LogisticRegression ≈ 0.90 test accuracy**:

| vectorizer      | model     | features | test_acc |
|-----------------|-----------|----------|----------|
| Tfidf(1+2-gram) | LogReg    | 40000    | 0.8996   |
| Tfidf(1+2-gram) | LinearSVC | 40000    | 0.8975   |
| Tfidf(1-gram)   | LogReg    | 27287    | 0.8891   |
| Count(1+2-gram) | LogReg    | 40000    | 0.8876   |
| ...             | ...       | ...      | ...      |

Top learned words — positive: *great, excellent, perfect, wonderful, amazing*;
negative: *bad, worst, awful, boring, waste*. Artifacts saved to `outputs/`:

- `results_table.csv` — the full grid.
- `top_features.png` — most positive / negative words.
- `confusion_matrix.png` — best model's confusion matrix.

## What I learned

- The **idf term and sublinear tf genuinely help**: TF-IDF beats raw counts by ~2-3 points
  at equal vocabulary size, purely from re-weighting.
- **Bigrams matter for sentiment** because negation and fixed phrases ("the worst", "not
  good") carry the signal — the biggest single jump in the grid.
- A linear model over TF-IDF is **transparent**: you can read off exactly which words drive
  each prediction, something the later neural models trade away for accuracy.
- ~90% from a bag-of-words baseline is a strong bar; it frames how much (or how little) the
  deep-learning examples actually buy.
