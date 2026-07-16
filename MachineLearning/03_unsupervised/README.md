# Unsupervised Learning — Structure Without Labels

Two acts, one narrative: **the data has structure even when no one labelled it**.

- **Act 1 — Customer segmentation** (KMeans / DBSCAN / hierarchical) on the Telco churn
  CSV (same dataset as [EDA/02](../../EDA/02_advanced_eda) and
  [ML/01](../01_supervised_classification)). The churn label is used **only to profile**
  the discovered segments, never to fit them.
- **Act 2 — Dimensionality reduction** (PCA / t-SNE / UMAP) on sklearn's 64-D digits.

## What this demonstrates

- Choosing **k** with the elbow (inertia) **and** silhouette — and why they give a range,
  not an answer.
- **Profiling** clusters into plain-language segments ("loyal veterans", "at-risk
  newcomers") and overlaying churn as an actionable insight.
- **DBSCAN** — density-based, finds noise points, needs no k but needs `eps` (chosen from a
  k-distance knee) — and a **hierarchical** dendrogram on a sample.
- **PCA** explained-variance curve (how many components for 90%?) plus a 3-panel
  PCA/t-SNE/UMAP projection.

## Theory (short version)

Unsupervised methods find structure from features alone — no target. **KMeans** partitions
points into k spherical clusters by minimising within-cluster distance; because it's
distance-based, **standardisation is mandatory** — an unscaled large-range feature would
dominate the geometry. Inertia always drops as k grows so the "elbow" is a judgement call;
**silhouette** measures cluster separation directly. Together they suggest a sensible range
and the business picks k for actionability. **DBSCAN** instead grows clusters by density:
it needs no k, labels sparse points as **noise**, but hinges on `eps` — read from the knee
of the sorted k-distance curve. **Hierarchical** clustering builds a merge tree
(dendrogram) you cut at any height. For visualisation, 64 dimensions can't be seen: **PCA**
projects onto the linear directions of maximum variance (also great for
compression/preprocessing), while **t-SNE** and **UMAP** are non-linear and preserve local
neighbourhoods, exposing cluster structure PCA blurs. UMAP also retains more global layout
and is much faster — hence the modern default.

## Install & run

```bash
pip install -r requirements.txt
python main.py
```

CPU only, under a few minutes. `umap-learn` on Python 3.13 works, but the import is
**guarded** — if the wheel breaks the UMAP panel is skipped with a message and the rest
still runs.

## Expected output

Console: silhouette-suggested k, per-cluster profile table + plain-language names, DBSCAN
cluster/noise counts, PCA components needed for 90%.

Files written:
- `outputs/act1_choose_k.png` — elbow + silhouette
- `outputs/act1_dbscan_hierarchical.png` — k-distance knee + dendrogram
- `outputs/act2_pca_variance.png` — cumulative explained variance
- `outputs/act2_projections.png` — PCA vs t-SNE vs UMAP

Representative Act-1 segments (KMeans, k=8): a ~1,550-customer **at-risk newcomers**
segment (53% churn, low tenure) versus ~920 **loyal veterans** (9% churn, high tenure) —
the retention team's priority falls out of behaviour alone. DBSCAN flags ~57 density
outliers; PCA needs **21 of 64** components for 90% variance.

## What I learned

- **Scaling is life-or-death** for distance-based clustering — skip it and the biggest-range
  feature silently owns the result.
- k selection is a **guided decision**, not an oracle — elbow and silhouette bracket it.
- Using the label **only to profile** (never to fit) keeps the segmentation honest and
  still yields the actionable churn insight.
- **DBSCAN and KMeans answer different questions** — partitions vs density + noise.
- **UMAP** matches t-SNE's local detail, keeps more global shape, and runs far faster —
  the sensible default for 2-D views.
