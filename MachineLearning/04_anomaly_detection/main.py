"""Anomaly detection: finding the rare points that don't belong.

Two acts:
  ACT 1 — three detectors side by side on a synthetic 2-D dataset (two gaussian blobs
          + 3% uniform outliers) so every decision boundary can be SEEN.
          IsolationForest / LocalOutlierFactor / One-Class SVM.
  ACT 2 — real data (sklearn Wine): inject 5% label-free corrupted rows and show
          IsolationForest ranks them into the most-anomalous decile (precision@k).

Run: python main.py
Runtime target: < 2 minutes, CPU only.
"""
from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #
SEED = 42
CONTAMINATION = 0.03      # ACT 1: fraction of injected outliers = the key knob
WINE_CORRUPT_FRAC = 0.05  # ACT 2: fraction of rows we corrupt with scaled noise
N_INLIERS = 600
N_OUTLIERS = int(N_INLIERS * CONTAMINATION / (1 - CONTAMINATION))
GRID_STEPS = 300          # resolution of the decision-boundary mesh

SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

random.seed(SEED)
np.random.seed(SEED)


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# --------------------------------------------------------------------------- #
# ACT 1 — synthetic 2-D, visualise decision boundaries                         #
# --------------------------------------------------------------------------- #
def make_synthetic() -> tuple[np.ndarray, np.ndarray]:
    """Two gaussian blobs (normal) + uniform outliers. Returns X and true labels
    (1 = inlier, -1 = outlier). Labels are for EVALUATION only, never for fitting."""
    rng = np.random.default_rng(SEED)
    blob1 = rng.normal(loc=[-2, -2], scale=0.6, size=(N_INLIERS // 2, 2))
    blob2 = rng.normal(loc=[2, 2], scale=0.6, size=(N_INLIERS // 2, 2))
    outliers = rng.uniform(low=-6, high=6, size=(N_OUTLIERS, 2))
    x = np.vstack([blob1, blob2, outliers])
    y = np.array([1] * N_INLIERS + [-1] * N_OUTLIERS)
    return x, y


def act1_boundaries(x: np.ndarray, y: np.ndarray) -> None:
    """Fit three detectors, draw their boundaries + flagged points in one 3-panel figure.

    Intuition per method:
      * IsolationForest — random splits ISOLATE outliers in fewer cuts (short tree depth);
        anomaly score = how shallow a point's average isolation depth is.
      * LocalOutlierFactor — compares a point's local DENSITY to its neighbours'; a point in
        a much sparser region than its neighbours is an outlier (great for varying density).
      * One-Class SVM — learns a tight BOUNDARY around the normal data in kernel space;
        points outside the frontier are anomalies (sensitive to scale/nu).
    """
    detectors = {
        "IsolationForest": IsolationForest(
            contamination=CONTAMINATION, random_state=SEED
        ),
        "LocalOutlierFactor": LocalOutlierFactor(
            contamination=CONTAMINATION, novelty=True  # novelty=True -> gives decision_function
        ),
        "OneClassSVM": OneClassSVM(nu=CONTAMINATION, gamma="scale"),
    }

    xx, yy = np.meshgrid(
        np.linspace(-6, 6, GRID_STEPS), np.linspace(-6, 6, GRID_STEPS)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, det) in zip(axes, detectors.items()):
        det.fit(x)
        pred = det.predict(x)                       # +1 inlier / -1 outlier
        zz = det.decision_function(grid).reshape(xx.shape)  # >0 inlier region

        ax.contourf(xx, yy, zz, levels=[zz.min(), 0], colors=["#ffd6d6"])  # anomaly zone
        ax.contour(xx, yy, zz, levels=[0], colors="red", linewidths=1)      # frontier
        ax.scatter(x[pred == 1, 0], x[pred == 1, 1], s=8, c="tab:blue", label="normal")
        ax.scatter(x[pred == -1, 0], x[pred == -1, 1], s=18, c="black",
                   marker="x", label="flagged")

        # accuracy of flags vs the (hidden) truth, for the reader
        acc = float(np.mean(pred == y))
        ax.set(title=f"{name}\nflag-accuracy={acc:.2f}", xticks=[], yticks=[])
        ax.legend(loc="upper left", fontsize=8)
        print(f"  {name:<20} flag-accuracy vs truth = {acc:.3f}")

    fig.suptitle("Three anomaly detectors — boundary (red) + flagged points (x)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "act1_boundaries.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# ACT 2 — real data, precision@k                                               #
# --------------------------------------------------------------------------- #
def act2_wine() -> None:
    """Inject scaled-noise corruption into 5% of Wine rows; IsolationForest should rank
    them into the most-anomalous decile. Report precision@k.

    WHY precision@k: in practice an analyst reviews only the top-k flagged items (a fraud
    queue, a QA sample). precision@k = of the k most-anomalous rows, how many are truly
    corrupted — the metric that matches how anomaly output is actually consumed.
    """
    x = load_wine().data
    x = StandardScaler().fit_transform(x)  # scale so noise magnitude is comparable
    n = len(x)
    n_bad = int(n * WINE_CORRUPT_FRAC)

    rng = np.random.default_rng(SEED)
    bad_idx = rng.choice(n, n_bad, replace=False)
    is_bad = np.zeros(n, dtype=bool)
    is_bad[bad_idx] = True
    # Corrupt = add strong scaled noise so the rows are "off" without a label telling us.
    x_corrupt = x.copy()
    x_corrupt[bad_idx] += rng.normal(0, 4.0, size=(n_bad, x.shape[1]))

    iso = IsolationForest(contamination=WINE_CORRUPT_FRAC, random_state=SEED).fit(x_corrupt)
    scores = -iso.score_samples(x_corrupt)  # higher = more anomalous
    order = np.argsort(scores)[::-1]

    k = n_bad  # review exactly as many as we corrupted
    top_k = order[:k]
    precision_at_k = float(is_bad[top_k].mean())
    decile = order[: n // 10]
    recall_in_decile = float(is_bad[decile].sum() / n_bad)

    print(f"  Wine rows: {n}  corrupted: {n_bad} ({WINE_CORRUPT_FRAC:.0%})")
    print(f"  precision@{k}: {precision_at_k:.2f}  "
          f"({int(is_bad[top_k].sum())}/{k} top-ranked rows were truly corrupted)")
    print(f"  {recall_in_decile:.0%} of corrupted rows land in the most-anomalous decile")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(scores[~is_bad], bins=40, alpha=0.6, label="clean", color="tab:blue")
    ax.hist(scores[is_bad], bins=40, alpha=0.8, label="corrupted", color="tab:red")
    ax.axvline(np.sort(scores)[::-1][k - 1], color="k", ls="--", label=f"top-{k} cutoff")
    ax.set(xlabel="IsolationForest anomaly score", ylabel="Count",
           title="Corrupted rows score higher (more anomalous)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "act2_wine_scores.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    _banner("ACT 1 — THREE DETECTORS ON SYNTHETIC 2-D DATA")
    x, y = make_synthetic()
    print(f"Points: {len(x)} ({N_INLIERS} inliers + {N_OUTLIERS} outliers, "
          f"contamination={CONTAMINATION:.0%})")
    act1_boundaries(x, y)

    _banner("ACT 2 — ISOLATION FOREST ON CORRUPTED WINE (precision@k)")
    act2_wine()

    _banner("WHERE THIS MATTERS")
    print("  Fraud detection, sensor/equipment faults, and data-quality gates all reduce")
    print("  to 'flag the rare unlike-everything-else row'. Contamination is the key knob:")
    print("  set it too high and you drown analysts in false alarms; too low and real")
    print("  anomalies slip through. It encodes your tolerance, not a property of the data.")

    _banner("DONE")
    print(f"Plots -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
