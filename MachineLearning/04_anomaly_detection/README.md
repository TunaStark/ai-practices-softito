# Anomaly Detection — Finding the Rare Points

Compact, visual anomaly-detection example in two acts.

- **Act 1 — Three detectors side by side** on a synthetic 2-D dataset (two gaussian blobs
  + 3% uniform outliers) so every decision boundary can be *seen*:
  IsolationForest, LocalOutlierFactor, One-Class SVM.
- **Act 2 — Real data**: inject 5% label-free corrupted rows into sklearn's Wine dataset
  and show IsolationForest ranks them into the most-anomalous decile (**precision@k**).

## What this demonstrates

- Three fundamentally different intuitions for "unusual", visualised as boundaries.
- Why **contamination** is the one knob that matters.
- **precision@k** — the metric that matches how anomaly output is actually consumed.

## Theory (short version)

Anomaly detection flags the rare points that don't fit the rest — usually without labels.
Three classic approaches think differently. **IsolationForest** makes random splits;
outliers get **isolated** in very few cuts (shallow tree depth), so short average isolation
depth = anomalous — fast and scales well. **LocalOutlierFactor** compares a point's local
**density** to its neighbours': a point sitting in a much sparser region than those around
it is an outlier, which handles clusters of varying density. **One-Class SVM** learns a
tight **boundary** around the normal data in kernel space; anything outside the frontier is
an anomaly, but it's sensitive to scaling and the `nu` parameter. All three take a
**contamination** knob — the expected outlier fraction. It encodes *your tolerance*, not a
property of the data: too high drowns analysts in false alarms, too low lets real anomalies
slip through. Because analysts review only the top-k flagged items, **precision@k** (how
many of the k most-anomalous rows are truly bad) is the metric that matches reality.

## Install & run

```bash
pip install -r requirements.txt
python main.py
```

CPU only, under a minute. No downloads — synthetic data + sklearn's built-in Wine set.

## Expected output

Console: per-detector flag-accuracy vs the hidden truth, Wine precision@k, and a note on
where anomaly detection matters.

Files written:
- `outputs/act1_boundaries.png` — 3-panel decision boundaries + flagged points
- `outputs/act2_wine_scores.png` — score histogram, clean vs corrupted

Representative results: all three detectors reach ~0.98–0.99 flag-accuracy on the synthetic
blobs; on Wine, IsolationForest hits **precision@8 = 1.00** — every one of the 8
most-anomalous rows was a truly corrupted one, and 100% of corrupted rows land in the
most-anomalous decile.

## What I learned

- The three methods encode **different notions of "unusual"** (isolation depth / local
  density / a boundary around normal) — the right choice depends on the data's shape.
- **Contamination is a business tolerance**, not a measurement — it sets the false-alarm vs
  miss trade-off.
- **precision@k** beats accuracy for ranking problems where humans review a fixed top slice.
- Visualising boundaries on 2-D synthetic data makes otherwise-abstract detectors
  intuitive before trusting them on high-dimensional real data.
