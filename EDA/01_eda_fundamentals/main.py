"""Systematic EDA walkthrough on the Titanic dataset.

This script is organised as ONE function per checklist step. The checklist itself
is the deliverable: it is a reusable template a data scientist can apply to almost
any tabular dataset before touching a model. Each function prints a header, its
findings, and carries a comment block explaining WHY the step matters.

Run: python main.py
Runtime: < 1 minute, CPU only (no GPU needed for EDA).
"""
from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: we SAVE figures, never plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #
SEED = 42
TARGET = "survived"
OUTPUT_DIR = Path(__file__).parent / "outputs"
NEAR_CONSTANT_THRESHOLD = 0.99  # a column whose top value covers >99% of rows is dead weight

random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid")


def _banner(title: str) -> None:
    """Print a labelled section header so the console log reads like a report."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def load_data() -> pd.DataFrame:
    """Load the Titanic dataset from seaborn's cache.

    WHY seaborn: it ships a clean, well-known teaching dataset offline-cached in the
    user's home dir, so we get reproducibility without a fragile HTTP download.
    """
    try:
        df = sns.load_dataset("titanic")
    except Exception as exc:  # network / cache miss
        raise SystemExit(
            "Could not load the Titanic dataset. It normally caches offline via "
            "seaborn. If this is the first run, connect to the internet once so "
            f"seaborn can fetch it.\nOriginal error: {exc}"
        )
    return df


# --------------------------------------------------------------------------- #
# 1. First contact                                                            #
# --------------------------------------------------------------------------- #
def step_01_first_contact(df: pd.DataFrame) -> None:
    """Shape, dtypes, head, memory usage.

    WHY: before any analysis you must know how big the data is, what each column's
    type is (numbers vs strings vs categories drive every later choice), and roughly
    what a row looks like. Memory usage flags whether you can hold it in RAM and
    whether dtypes are wasteful (e.g. object columns that should be category).
    """
    _banner("STEP 1 — FIRST CONTACT")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("Dtypes:")
    print(df.dtypes.to_string())
    print("\nHead:")
    print(df.head().to_string())
    mem_kb = df.memory_usage(deep=True).sum() / 1024
    print(f"\nMemory usage (deep): {mem_kb:,.1f} KB")


# --------------------------------------------------------------------------- #
# 2. Data quality                                                             #
# --------------------------------------------------------------------------- #
def step_02_data_quality(df: pd.DataFrame) -> None:
    """Missing values, duplicates, constant / near-constant columns.

    WHY: garbage in, garbage out. Missingness decides imputation vs dropping;
    duplicates can silently inflate metrics and leak between train/test; constant
    columns carry zero signal and only add noise and compute.
    """
    _banner("STEP 2 — DATA QUALITY")

    # --- Missing values: count AND percentage, because 5 nulls means very different
    # things in a 20-row vs a 20-million-row table. ---
    miss = df.isna().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    miss_tbl = pd.DataFrame({"missing": miss, "pct": miss_pct})
    miss_tbl = miss_tbl[miss_tbl["missing"] > 0].sort_values("missing", ascending=False)
    print("Missing values per column:")
    print(miss_tbl.to_string() if not miss_tbl.empty else "  (none)")

    fig, ax = plt.subplots(figsize=(8, 4))
    if not miss_tbl.empty:
        sns.barplot(x=miss_tbl["pct"], y=miss_tbl.index, hue=miss_tbl.index,
                    palette="Reds_r", legend=False, ax=ax)
        ax.set_xlabel("% missing")
        ax.set_title("Missing values by column")
    else:
        ax.text(0.5, 0.5, "No missing values", ha="center")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_missing.png", dpi=120)
    plt.close(fig)

    # --- Duplicates ---
    dupes = df.duplicated().sum()
    print(f"\nFully duplicated rows: {dupes}")

    # --- Constant / near-constant columns ---
    near_constant = []
    for col in df.columns:
        top_freq = df[col].value_counts(normalize=True, dropna=False).iloc[0]
        if top_freq >= NEAR_CONSTANT_THRESHOLD:
            near_constant.append((col, round(top_freq, 3)))
    print("\nConstant / near-constant columns "
          f"(top value covers >= {NEAR_CONSTANT_THRESHOLD:.0%}):")
    print("  " + (str(near_constant) if near_constant else "(none)"))


# --------------------------------------------------------------------------- #
# 3. Univariate                                                               #
# --------------------------------------------------------------------------- #
def step_03_univariate(df: pd.DataFrame) -> None:
    """Distribution of each variable on its own.

    WHY: shape drives everything downstream. Skew and outliers in numerics suggest
    log-transforms or robust scalers; rare categories may need grouping into 'other'
    to avoid overfitting and unstable encodings.
    """
    _banner("STEP 3 — UNIVARIATE ANALYSIS")

    numeric = df.select_dtypes(include="number").columns.tolist()
    print(f"Numeric columns: {numeric}")

    # Histograms + boxplots side by side per numeric feature.
    fig, axes = plt.subplots(len(numeric), 2, figsize=(10, 3 * len(numeric)))
    for i, col in enumerate(numeric):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i, 0], color="steelblue")
        axes[i, 0].set_title(f"{col} — distribution")
        sns.boxplot(x=df[col].dropna(), ax=axes[i, 1], color="salmon")
        axes[i, 1].set_title(f"{col} — boxplot (outliers)")
        skew = df[col].skew()
        print(f"  {col:12s} skew={skew:+.2f} "
              f"({'right-skewed' if skew > 1 else 'left-skewed' if skew < -1 else 'roughly symmetric'})")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_numeric_univariate.png", dpi=120)
    plt.close(fig)

    # Bar charts for categoricals; flag rare categories (< 5% of rows).
    categoricals = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    print(f"\nCategorical columns: {categoricals}")
    fig, axes = plt.subplots(1, len(categoricals), figsize=(4 * len(categoricals), 4))
    for ax, col in zip(np.atleast_1d(axes), categoricals):
        counts = df[col].value_counts(dropna=False)
        sns.barplot(x=counts.index.astype(str), y=counts.values, hue=counts.index.astype(str),
                    palette="viridis", legend=False, ax=ax)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=45)
        rare = counts[counts / len(df) < 0.05]
        if not rare.empty:
            print(f"  {col}: rare categories (<5%): {list(rare.index.astype(str))}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_categorical_univariate.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. Bivariate vs target                                                      #
# --------------------------------------------------------------------------- #
def step_04_bivariate(df: pd.DataFrame) -> None:
    """Relationship of each feature WITH the target (survived).

    WHY: this is where hypotheses form. A feature that separates the target well is a
    candidate predictor. Survival rate by group is more honest than raw counts because
    groups have different sizes.
    """
    _banner("STEP 4 — BIVARIATE ANALYSIS vs TARGET")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Survival rate by sex.
    by_sex = df.groupby("sex")[TARGET].mean()
    sns.barplot(x=by_sex.index, y=by_sex.values, hue=by_sex.index,
                palette="coolwarm", legend=False, ax=axes[0])
    axes[0].set_title("Survival rate by sex")
    axes[0].set_ylabel("survival rate")
    print("Survival rate by sex:\n" + by_sex.round(3).to_string())

    # Survival rate by class.
    by_class = df.groupby("pclass")[TARGET].mean()
    sns.barplot(x=by_class.index, y=by_class.values, hue=by_class.index,
                palette="coolwarm", legend=False, ax=axes[1])
    axes[1].set_title("Survival rate by passenger class")
    print("\nSurvival rate by class:\n" + by_class.round(3).to_string())

    # Survival rate by age bin.
    age_bins = pd.cut(df["age"], bins=[0, 12, 18, 35, 60, 100],
                      labels=["child", "teen", "young_adult", "adult", "senior"])
    by_age = df.groupby(age_bins, observed=True)[TARGET].mean()
    sns.barplot(x=by_age.index.astype(str), y=by_age.values, hue=by_age.index.astype(str),
                palette="coolwarm", legend=False, ax=axes[2])
    axes[2].set_title("Survival rate by age bin")
    axes[2].tick_params(axis="x", rotation=45)
    print("\nSurvival rate by age bin:\n" + by_age.round(3).to_string())

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_survival_rates.png", dpi=120)
    plt.close(fig)

    # Numeric-vs-target boxplots: does fare/age differ between survivors?
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=df, x=TARGET, y="fare", hue=TARGET, palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Fare by survival")
    sns.boxplot(data=df, x=TARGET, y="age", hue=TARGET, palette="Set2", legend=False, ax=axes[1])
    axes[1].set_title("Age by survival")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_numeric_vs_target.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 5. Correlations                                                             #
# --------------------------------------------------------------------------- #
def step_05_correlations(df: pd.DataFrame) -> None:
    """Correlation heatmap of numeric features.

    WHY: linear models suffer from multicollinearity (correlated features make
    coefficients unstable and uninterpretable), so you may drop or combine them.
    Tree-based models split one feature at a time and are far more robust to it, so
    they care much less. And crucially: correlation != causation — a correlation is a
    hypothesis to investigate, never proof of a mechanism.
    """
    _banner("STEP 5 — CORRELATIONS")
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()
    print("Correlation matrix (numeric):")
    print(corr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numeric feature correlations")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_correlations.png", dpi=120)
    plt.close(fig)
    print("\nNote: correlation != causation, and tree models tolerate collinearity "
          "far better than linear models.")


# --------------------------------------------------------------------------- #
# 6. Outliers                                                                 #
# --------------------------------------------------------------------------- #
def step_06_outliers(df: pd.DataFrame) -> None:
    """IQR rule on fare.

    WHY: outliers can be data errors OR the most interesting rows (a first-class
    fare really was extreme). The IQR rule is a distribution-free flag. You then
    DECIDE: keep (they're real and informative), cap/winsorise (limit their leverage
    on sensitive models), or drop (only if they're genuine errors) — never blindly.
    """
    _banner("STEP 6 — OUTLIERS (IQR rule on fare)")
    q1, q3 = df["fare"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    flagged = df[(df["fare"] > upper) | (df["fare"] < lower)]
    print(f"Q1={q1:.2f}  Q3={q3:.2f}  IQR={iqr:.2f}  "
          f"bounds=[{lower:.2f}, {upper:.2f}]")
    print(f"Flagged {len(flagged)} outlier rows on 'fare'. Sample:")
    print(flagged[["pclass", "sex", "age", "fare", TARGET]].head(10).to_string())
    print("\nDecision guide: keep (real & informative), cap (limit leverage), "
          "or drop (only genuine errors).")


# --------------------------------------------------------------------------- #
# 7. Findings summary                                                         #
# --------------------------------------------------------------------------- #
def step_07_findings(df: pd.DataFrame) -> None:
    """Concrete, data-derived insights — the payoff of every step above.

    WHY: EDA is worthless if it does not end in decisions. These are REAL numbers
    computed from the data, phrased as insights a stakeholder can act on.
    """
    _banner("STEP 7 — FINDINGS SUMMARY")

    women_1st = df[(df["sex"] == "female") & (df["pclass"] == 1)][TARGET].mean()
    men_3rd = df[(df["sex"] == "male") & (df["pclass"] == 3)][TARGET].mean()
    overall = df[TARGET].mean()
    female = df[df["sex"] == "female"][TARGET].mean()
    male = df[df["sex"] == "male"][TARGET].mean()
    child = df[df["age"] < 12][TARGET].mean()

    findings = [
        f"Overall survival rate was {overall:.1%}.",
        f"Sex was the strongest driver: women survived at {female:.1%} vs men at {male:.1%}.",
        f"Women in 1st class survived at {women_1st:.1%} — the safest group aboard.",
        f"Men in 3rd class survived at {men_3rd:.1%} — the most at-risk group.",
        f"Children (<12) survived at {child:.1%}, above the overall rate — 'women and children first'.",
        "'age' has substantial missingness (~20%) and needs imputation before modelling.",
        "'deck' is >70% missing and likely unusable without heavy imputation.",
        "'fare' is strongly right-skewed with real high-value outliers tied to 1st class.",
    ]
    for i, f in enumerate(findings, 1):
        print(f"  {i}. {f}")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device: CPU (EDA is not GPU-bound). Outputs -> {OUTPUT_DIR}")
    df = load_data()
    step_01_first_contact(df)
    step_02_data_quality(df)
    step_03_univariate(df)
    step_04_bivariate(df)
    step_05_correlations(df)
    step_06_outliers(df)
    step_07_findings(df)
    _banner("DONE — figures saved to outputs/")


if __name__ == "__main__":
    main()
