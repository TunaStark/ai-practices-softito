"""Unsupervised learning: finding structure without labels.

Two acts sharing one narrative — "the data has structure even when no one labelled it".

ACT 1 — customer segmentation (KMeans / DBSCAN / hierarchical) on the Telco churn CSV
        (same dataset as EDA/02 and MachineLearning/01; churn label used ONLY to profile
        clusters, never to fit them).
ACT 2 — dimensionality reduction (PCA / t-SNE / UMAP) on sklearn's 8x8 digits.

Run: python main.py
Runtime target: < 5 minutes, CPU only.
"""
from __future__ import annotations

import random
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #
SEED = 42
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
DATA_FILE = DATA_DIR / "Telco-Customer-Churn.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs"

K_RANGE = range(2, 9)  # candidate cluster counts for elbow/silhouette
DBSCAN_EPS = 0.4       # neighbourhood radius (chosen from k-distance knee)
DBSCAN_MIN_SAMPLES = 10
DENDROGRAM_SAMPLE = 500  # hierarchical clustering is O(n^2) — sample for the plot
TSNE_PERPLEXITY = 30

random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=UserWarning)

# UMAP on Python 3.13: guard the import so the example still runs if the wheel breaks.
try:
    import umap  # noqa: F401

    UMAP_OK = True
except Exception as exc:  # noqa: BLE001
    UMAP_OK = False
    print(f"[warn] umap-learn unavailable ({exc}); the UMAP panel will be skipped.")


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def download_telco() -> pd.DataFrame:
    """Download the Telco CSV once (cache check); load from disk thereafter."""
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_FILE.exists():
        print(f"Cache miss — downloading Telco dataset to {DATA_FILE} ...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        except (urllib.error.URLError, OSError) as exc:
            raise SystemExit(
                "Failed to download the Telco Customer Churn dataset.\n"
                f"  URL: {DATA_URL}\n  Save it manually as {DATA_FILE} and re-run.\n"
                f"Original error: {exc}"
            )
    else:
        print(f"Cache hit — loading {DATA_FILE}")
    return pd.read_csv(DATA_FILE)


# --------------------------------------------------------------------------- #
# ACT 1 — customer segmentation                                                #
# --------------------------------------------------------------------------- #
def prepare_telco(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Select numeric behaviour features + a few encoded services, then scale.

    WHY scale: KMeans, DBSCAN and hierarchical clustering are DISTANCE based. Without
    standardisation a large-range feature (TotalCharges: 0-8000) dominates a small-range
    one (tenure: 0-72) and the geometry becomes meaningless. StandardScaler puts every
    feature on a mean-0 / std-1 footing so distance treats them fairly.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # A few binary services encoded to 0/1 to add behavioural texture beyond spend.
    for col in ["OnlineSecurity", "TechSupport", "PaperlessBilling"]:
        df[col + "_enc"] = (df[col] == "Yes").astype(int)

    features = ["tenure", "MonthlyCharges", "TotalCharges",
                "OnlineSecurity_enc", "TechSupport_enc", "PaperlessBilling_enc"]
    x = df[features].to_numpy(dtype=float)
    x_scaled = StandardScaler().fit_transform(x)
    churn = (df["Churn"] == "Yes").astype(int).to_numpy()  # for PROFILING only
    return x_scaled, df[features], churn


def choose_k(x: np.ndarray) -> int:
    """Elbow (inertia) AND silhouette across K_RANGE; return the silhouette pick.

    WHY both, and WHY they're a guide not an oracle: inertia always falls as k grows
    (the "elbow" is a judgement call), while silhouette measures how separated clusters
    are (higher is better). They usually suggest a RANGE of sensible k; the business
    picks a k inside it that yields actionable segments.
    """
    inertia, sil = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(x)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(x, km.labels_))
    best_k = list(K_RANGE)[int(np.argmax(sil))]
    print(f"  Silhouette suggests k={best_k} (peak={max(sil):.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(list(K_RANGE), inertia, "o-")
    axes[0].set(xlabel="k", ylabel="Inertia", title="Elbow (inertia always falls)")
    axes[1].plot(list(K_RANGE), sil, "s-", color="tab:green")
    axes[1].axvline(best_k, color="red", ls="--", label=f"best k={best_k}")
    axes[1].set(xlabel="k", ylabel="Silhouette", title="Silhouette (higher = better)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "act1_choose_k.png", dpi=120)
    plt.close(fig)
    return best_k


def profile_clusters(
    x: np.ndarray, feat_df: pd.DataFrame, churn: np.ndarray, k: int
) -> np.ndarray:
    """Fit final KMeans and profile each cluster (feature means + churn rate).

    WHY churn is only PROFILING: we never fed the label to KMeans — the segments are
    discovered from behaviour alone. Overlaying churn afterwards tells us which
    behavioural segment is the retention risk, which is the actionable insight.
    """
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(x)
    labels = km.labels_
    prof = feat_df.copy()
    prof["cluster"] = labels
    prof["churn"] = churn
    summary = prof.groupby("cluster").mean(numeric_only=True)
    summary["size"] = prof.groupby("cluster").size()
    print("\n  Cluster profiles (means + churn rate):")
    print(summary.round(2).to_string())

    # Plain-language names from tenure vs spend (heuristic, for the reader).
    tenure_mean, charge_mean, churn_mean = (
        prof["tenure"].mean(), prof["MonthlyCharges"].mean(), churn.mean()
    )
    for c in range(k):
        row = summary.loc[c]
        long_tenure, high_spend, high_churn = (
            row["tenure"] > tenure_mean, row["MonthlyCharges"] > charge_mean,
            row["churn"] > churn_mean,
        )
        name = (
            "loyal veterans" if long_tenure and not high_churn
            else "at-risk newcomers" if not long_tenure and high_churn
            else "high-spend risk" if high_spend and high_churn
            else "budget steady"
        )
        print(f"    cluster {c}: ~{int(row['size'])} customers, churn {row['churn']:.0%} -> '{name}'")
    return labels


def contrast_dbscan_hier(x: np.ndarray) -> None:
    """DBSCAN (density, finds noise, needs eps) + hierarchical dendrogram on a sample."""
    # k-distance plot: sorted distance to the k-th neighbour; the 'knee' suggests eps.
    nn = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES).fit(x)
    kdist = np.sort(nn.kneighbors(x)[0][:, -1])

    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit(x)
    n_noise = int(np.sum(db.labels_ == -1))
    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    print(f"  DBSCAN: {n_clusters} clusters + {n_noise} noise points "
          f"(no k needed; eps={DBSCAN_EPS} from k-distance knee)")

    rng = np.random.default_rng(SEED)
    sample = x[rng.choice(len(x), DENDROGRAM_SAMPLE, replace=False)]
    linkmat = linkage(sample, method="ward")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(kdist)
    axes[0].axhline(DBSCAN_EPS, color="red", ls="--", label=f"eps={DBSCAN_EPS}")
    axes[0].set(xlabel="Points (sorted)", ylabel=f"{DBSCAN_MIN_SAMPLES}-NN distance",
                title="k-distance: knee -> eps")
    axes[0].legend()
    dendrogram(linkmat, ax=axes[1], no_labels=True, color_threshold=0)
    axes[1].set(title=f"Hierarchical (Ward, {DENDROGRAM_SAMPLE}-row sample)",
                xlabel="Customers", ylabel="Merge distance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "act1_dbscan_hierarchical.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# ACT 2 — dimensionality reduction                                             #
# --------------------------------------------------------------------------- #
def reduce_digits() -> None:
    """PCA variance curve + 3-panel PCA/t-SNE/UMAP projection of the 64-D digits.

    WHY reduce: 64 dimensions can't be seen and carry redundant signal. PCA finds the
    orthogonal directions of maximum variance — great for compression/preprocessing and
    a linear 2-D view. t-SNE and UMAP are non-linear and preserve LOCAL neighbourhoods,
    revealing cluster structure PCA blurs; UMAP also keeps more GLOBAL layout and is far
    faster, which is why it's the modern default.
    """
    digits = load_digits()
    x, y = digits.data, digits.target  # labels used ONLY to colour points

    pca_full = PCA(random_state=SEED).fit(x)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_90 = int(np.argmax(cum >= 0.90) + 1)
    print(f"  PCA: {n_90} components explain 90% of variance (from 64 dims)")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(range(1, len(cum) + 1), cum, "o-", ms=3)
    ax.axhline(0.90, color="red", ls="--", label="90%")
    ax.axvline(n_90, color="gray", ls=":", label=f"{n_90} comps")
    ax.set(xlabel="Components", ylabel="Cumulative explained variance",
           title="PCA: how many components for 90%?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "act2_pca_variance.png", dpi=120)
    plt.close(fig)

    pca_2d = PCA(n_components=2, random_state=SEED).fit_transform(x)
    tsne_2d = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY,
                   random_state=SEED, init="pca").fit_transform(x)
    panels = [("PCA (linear, global)", pca_2d), ("t-SNE (local structure)", tsne_2d)]
    if UMAP_OK:
        umap_2d = umap.UMAP(n_components=2, random_state=SEED).fit_transform(x)
        panels.append(("UMAP (local + global, fast)", umap_2d))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (title, emb) in zip(axes, panels):
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=6, alpha=0.7)
        ax.set(title=title, xticks=[], yticks=[])
    fig.colorbar(sc, ax=axes, label="digit", fraction=0.02)
    fig.savefig(OUTPUT_DIR / "act2_projections.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    _banner("ACT 1 — CUSTOMER SEGMENTATION (KMeans on Telco)")
    x, feat_df, churn = prepare_telco(download_telco())
    print(f"Segmentation features: {list(feat_df.columns)}  (n={len(x)})")
    k = choose_k(x)
    profile_clusters(x, feat_df, churn, k)

    _banner("ACT 1 — CONTRAST: DBSCAN + HIERARCHICAL")
    contrast_dbscan_hier(x)

    _banner("ACT 2 — DIMENSIONALITY REDUCTION (PCA / t-SNE / UMAP on digits)")
    reduce_digits()

    _banner("DONE")
    print(f"Plots -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
