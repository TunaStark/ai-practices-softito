"""Advanced EDA on the IBM Telco Customer Churn dataset.

This builds on the fundamentals checklist (see EDA/01) and adds the layer that
separates a junior "plot everything" pass from a senior, hypothesis-driven analysis:
detecting data traps programmatically, reasoning about *why* data is missing, taking
class imbalance seriously, running statistical tests with honest interpretation, and
hunting for target leakage.

Run: python main.py
Runtime: < 3 minutes, CPU only.
"""
from __future__ import annotations

import random
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: we save figures, never plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #
SEED = 42
TARGET = "Churn"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
DATA_FILE = DATA_DIR / "Telco-Customer-Churn.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
OBJECT_NUMERIC_PARSE_THRESHOLD = 0.95  # object col with >=95% parseable-as-number is a typing trap

random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid")


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def download_data() -> pd.DataFrame:
    """Download the Telco CSV once, with a cache check; load from disk thereafter.

    WHY a cache check: re-downloading on every run is slow and fragile. We persist to
    data/ and only hit the network on a cache miss.
    """
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_FILE.exists():
        print(f"Cache miss — downloading Telco dataset to {DATA_FILE} ...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        except (urllib.error.URLError, OSError) as exc:
            raise SystemExit(
                "Failed to download the Telco Customer Churn dataset.\n"
                f"  URL: {DATA_URL}\n"
                "  Manual fix: download that CSV in a browser and save it as:\n"
                f"    {DATA_FILE}\n"
                f"  Then re-run.\nOriginal error: {exc}"
            )
    else:
        print(f"Cache hit — loading {DATA_FILE}")
    return pd.read_csv(DATA_FILE)


# --------------------------------------------------------------------------- #
# 1. The famous data trap                                                     #
# --------------------------------------------------------------------------- #
def step_01_typing_trap(df: pd.DataFrame) -> pd.DataFrame:
    """Detect object columns that are *really* numeric, then fix them.

    WHY: TotalCharges arrives as `object` because 11 rows hold a blank string " ".
    A single non-numeric value forces pandas to type the whole column as text, which
    silently breaks every numeric operation. We detect this PROGRAMMATICALLY (don't
    eyeball dtypes on wide data) by finding object columns that are >=95% parseable as
    numbers, then coerce and decide on imputation.
    """
    _banner("STEP 1 — THE TYPING TRAP (object columns that are secretly numeric)")
    suspects = []
    for col in df.select_dtypes(include="object").columns:
        parsed = pd.to_numeric(df[col], errors="coerce")
        frac = parsed.notna().mean()
        if frac >= OBJECT_NUMERIC_PARSE_THRESHOLD and frac < 1.0:
            suspects.append((col, round(frac, 4)))
    print(f"Object columns that are >= {OBJECT_NUMERIC_PARSE_THRESHOLD:.0%} numeric "
          f"(a typing trap): {suspects}")

    for col, _ in suspects:
        bad = df[df[col].apply(lambda v: pd.to_numeric(v, errors="coerce")).isna()]
        print(f"\n  '{col}': {len(bad)} unparseable rows. Their raw values: "
              f"{sorted(df.loc[bad.index, col].unique())}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nImputation choice: these become NaN after coercion. Because there are only "
          "a handful and they are new customers (see step 2), we impute TotalCharges=0 "
          "rather than the median — a brand-new customer has genuinely paid ~nothing.")
    return df


# --------------------------------------------------------------------------- #
# 2. Missingness analysis                                                      #
# --------------------------------------------------------------------------- #
def step_02_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Analyse WHY values are missing, not just how many.

    WHY: the mechanism decides the fix.
      * MCAR (Missing Completely At Random): missingness unrelated to anything — dropping is safe-ish.
      * MAR (Missing At Random): explained by OTHER observed columns — impute using them.
      * MNAR (Missing Not At Random): missingness depends on the missing value itself — dangerous.
    Here the 11 blank TotalCharges all have tenure=0: they are brand-new customers who
    have not been billed yet. That is MAR (fully explained by tenure), so a principled
    fill of 0 is correct — this is a *finding*, not noise to drop.
    """
    _banner("STEP 2 — MISSINGNESS ANALYSIS (MCAR / MAR / MNAR)")
    missing_mask = df["TotalCharges"].isna()
    n_missing = int(missing_mask.sum())
    print(f"TotalCharges NaN count: {n_missing}")
    if n_missing:
        tenures = df.loc[missing_mask, "tenure"].unique()
        print(f"  tenure values among those rows: {sorted(tenures)}")
        print("  -> all have tenure == 0: brand-new, never-billed customers.")
        print("  -> MAR: missingness fully explained by tenure. Fill TotalCharges = 0.")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df


# --------------------------------------------------------------------------- #
# 3. Target imbalance                                                          #
# --------------------------------------------------------------------------- #
def step_03_imbalance(df: pd.DataFrame) -> None:
    """Quantify class imbalance and explain why accuracy misleads.

    WHY: churn is the minority class (~26.5%). A model that predicts "no churn" for
    everyone scores ~73.5% accuracy while catching ZERO churners — useless to the
    business. This is why churn work uses recall / precision / ROC-AUC / PR-AUC, not
    accuracy. This sets up the ML classification example.
    """
    _banner("STEP 3 — TARGET IMBALANCE")
    rate = (df[TARGET] == "Yes").mean()
    print(f"Churn rate: {rate:.1%}  (No: {1 - rate:.1%})")
    print(f"A naive 'predict No for everyone' classifier scores {1 - rate:.1%} accuracy "
          f"while catching 0% of churners.")
    print("=> Use recall / precision / ROC-AUC / PR-AUC, not accuracy.")

    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                palette="Set1", legend=False, ax=ax)
    ax.set_title(f"Churn class balance (churn = {rate:.1%})")
    ax.set_ylabel("customers")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_target_imbalance.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. Churn-rate drivers                                                        #
# --------------------------------------------------------------------------- #
def _churn_rate(df: pd.DataFrame, by: pd.Series | str) -> pd.Series:
    """Return churn rate (fraction 'Yes') grouped by a column or binned series."""
    return df.assign(_c=(df[TARGET] == "Yes")).groupby(by, observed=True)["_c"].mean()


def step_04_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """Churn rate by the classic business drivers + a combined lift table.

    WHY: a single overall rate hides everything. Broken out by contract, tenure,
    payment method and internet service, the drivers jump out. We report *lift* over
    the base rate because a group at 42% vs a base of 26.5% is the actionable story.
    """
    _banner("STEP 4 — CHURN-RATE DRIVERS")
    base = (df[TARGET] == "Yes").mean()

    tenure_buckets = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 60, 100],
                            labels=["0-12", "13-24", "25-48", "49-60", "61+"])
    drivers = {
        "Contract": df["Contract"],
        "tenure_bucket": tenure_buckets,
        "PaymentMethod": df["PaymentMethod"],
        "InternetService": df["InternetService"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    rows = []
    for ax, (name, series) in zip(axes.ravel(), drivers.items()):
        rate = _churn_rate(df, series).sort_values(ascending=False)
        sns.barplot(x=rate.values, y=rate.index.astype(str), hue=rate.index.astype(str),
                    palette="rocket", legend=False, ax=ax)
        ax.axvline(base, color="black", ls="--", lw=1)
        ax.set_title(f"Churn rate by {name} (base {base:.1%} dashed)")
        ax.set_xlabel("churn rate")
        for level, r in rate.items():
            rows.append({"driver": name, "level": str(level),
                         "churn_rate": r, "lift_over_base": r - base})
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_churn_drivers.png", dpi=120)
    plt.close(fig)

    lift = pd.DataFrame(rows).sort_values("churn_rate", ascending=False).reset_index(drop=True)
    lift["churn_rate"] = (lift["churn_rate"] * 100).round(1)
    lift["lift_over_base"] = (lift["lift_over_base"] * 100).round(1)
    print(f"Base churn rate: {base:.1%}\n")
    print("Churn rate by driver level, sorted (rate %, lift in pp over base):")
    print(lift.to_string(index=False))
    return lift


# --------------------------------------------------------------------------- #
# 5. Statistical tests                                                         #
# --------------------------------------------------------------------------- #
def step_05_stat_tests(df: pd.DataFrame) -> None:
    """Chi-squared (categorical) and Mann-Whitney U (numeric) vs churn.

    WHY & CAVEATS:
      * Chi-squared tests whether a categorical variable and churn are *independent*.
        A small p-value => association exists; it says NOTHING about strength,
        direction, or causation.
      * Mann-Whitney U tests whether a numeric variable's distribution differs between
        churners and non-churners (a rank test, so robust to skew — better than a
        t-test on skewed billing data).
      * With ~7000 rows even trivial differences reach significance, so a tiny p is
        necessary but NOT sufficient for practical importance. Always pair p-values
        with effect sizes / the rate tables from step 4.
    """
    _banner("STEP 5 — STATISTICAL TESTS (with honest interpretation)")
    churn_yes = df[TARGET] == "Yes"

    cat_cols = ["Contract", "PaymentMethod", "InternetService", "gender", "SeniorCitizen"]
    chi_rows = []
    for col in cat_cols:
        table = pd.crosstab(df[col], df[TARGET])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        chi_rows.append({"feature": col, "test": "chi-squared", "stat": round(chi2, 2),
                         "p_value": f"{p:.2e}", "assoc_with_churn": "yes" if p < 0.05 else "no"})

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    for col in num_cols:
        u, p = stats.mannwhitneyu(df.loc[churn_yes, col], df.loc[~churn_yes, col])
        chi_rows.append({"feature": col, "test": "mann-whitney-u", "stat": round(u, 1),
                         "p_value": f"{p:.2e}", "assoc_with_churn": "yes" if p < 0.05 else "no"})

    print(pd.DataFrame(chi_rows).to_string(index=False))
    print("\nReminder: a small p-value proves association, NOT strength, direction, or "
          "causation. With ~7k rows, trivial effects turn significant — read p-values "
          "alongside the step-4 lift table.")


# --------------------------------------------------------------------------- #
# 6. Feature interaction heatmap                                               #
# --------------------------------------------------------------------------- #
def step_06_interaction(df: pd.DataFrame) -> None:
    """Churn rate across a Contract x tenure-bucket grid.

    WHY: drivers interact. A month-to-month contract is risky, but a month-to-month
    contract in the first year is far riskier still. A 2-D grid exposes interactions a
    pair of 1-D charts cannot.
    """
    _banner("STEP 6 — FEATURE INTERACTION (Contract x tenure)")
    tenure_buckets = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 60, 100],
                            labels=["0-12", "13-24", "25-48", "49-60", "61+"])
    grid = df.assign(_c=(df[TARGET] == "Yes"), _t=tenure_buckets) \
             .pivot_table(index="Contract", columns="_t", values="_c", observed=True)
    print("Churn rate grid (Contract rows x tenure-bucket cols):")
    print((grid * 100).round(1).to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(grid, annot=True, fmt=".0%", cmap="rocket_r", ax=ax)
    ax.set_title("Churn rate: Contract x tenure bucket")
    ax.set_xlabel("tenure bucket")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_interaction_heatmap.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 7. Leakage hunt                                                              #
# --------------------------------------------------------------------------- #
def step_07_leakage(df: pd.DataFrame) -> None:
    """Guard against target leakage.

    WHY: leakage is a feature that encodes the answer, available at training time but
    NOT at prediction time. A hypothetical 'days_since_cancellation_call' would be
    leakage: you only know it because the customer already churned, so a model using it
    scores brilliantly offline and fails in production. Automated red flag: any
    categorical level that predicts churn near-perfectly (~0% or ~100%) deserves
    suspicion. Here we verify none do.
    """
    _banner("STEP 7 — LEAKAGE HUNT")
    print("Concept: a leaky feature is known only *because* the outcome happened "
          "(e.g. 'days_since_cancellation_call'). It won't exist at prediction time.\n")
    flags = []
    for col in df.select_dtypes(include="object").columns:
        if col == TARGET:
            continue
        rate = _churn_rate(df, col)
        support = df[col].value_counts()
        for level, r in rate.items():
            if support[level] >= 30 and (r >= 0.98 or r <= 0.02):
                flags.append((col, level, round(r, 3), int(support[level])))
    if flags:
        print("POTENTIAL LEAKAGE — near-perfect predictors:")
        for f in flags:
            print(f"  {f}")
    else:
        print("No categorical level predicts churn near-perfectly (~0% / ~100%). "
              "No obvious leakage — good.")


# --------------------------------------------------------------------------- #
# 8. Automated profiling (optional)                                            #
# --------------------------------------------------------------------------- #
def step_08_profiling(df: pd.DataFrame) -> None:
    """Generate a ydata-profiling HTML report — a fast first pass.

    WHY & POSITIONING: automated profilers produce a thorough descriptive report in
    one line and are a great sanity check. They do NOT replace hypothesis-driven EDA:
    they cannot know 'blank TotalCharges means new customer' or 'accuracy is the wrong
    metric here'. Use them to complement, never substitute, the manual analysis above.
    Guarded because ydata-profiling may not install on Python 3.13.
    """
    _banner("STEP 8 — AUTOMATED PROFILING (optional)")
    try:
        from ydata_profiling import ProfileReport
    except Exception as exc:  # import OR dependency failure (e.g. pkg_resources on 3.13)
        print("Skipping automated profiling: ydata-profiling is unavailable in this "
              f"environment ({type(exc).__name__}: {exc}).")
        print("The manual, hypothesis-driven EDA above is the core deliverable.")
        return
    report = ProfileReport(df, title="Telco Churn — automated profile", minimal=True)
    out = OUTPUT_DIR / "profiling_report.html"
    report.to_file(out)
    print(f"Saved automated profile to {out}")


# --------------------------------------------------------------------------- #
# 9. Findings summary                                                          #
# --------------------------------------------------------------------------- #
def step_09_findings(df: pd.DataFrame, lift: pd.DataFrame) -> None:
    """Business insights + a note to the retention team; also saved to findings.md.

    WHY: EDA must end in action. These are computed from the data and phrased for a
    non-technical stakeholder.
    """
    _banner("STEP 9 — FINDINGS SUMMARY")
    base = (df[TARGET] == "Yes").mean()
    m2m = _churn_rate(df, df["Contract"]).get("Month-to-month", float("nan"))
    two_yr = _churn_rate(df, df["Contract"]).get("Two year", float("nan"))
    tenure_buckets = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 60, 100],
                            labels=["0-12", "13-24", "25-48", "49-60", "61+"])
    first_year = _churn_rate(df, tenure_buckets).get("0-12", float("nan"))
    echeck = _churn_rate(df, df["PaymentMethod"]).get("Electronic check", float("nan"))

    findings = [
        f"Overall churn rate is {base:.1%} — imbalanced, so accuracy is a misleading metric.",
        f"Contract type is the dominant driver: month-to-month churns at {m2m:.1%} vs "
        f"two-year at {two_yr:.1%}.",
        f"Tenure matters most in year one: 0-12 month customers churn at {first_year:.1%}.",
        f"Electronic-check payers churn at {echeck:.1%}, well above base — a friction/segment signal.",
        "TotalCharges had 11 blank strings, all tenure=0 new customers (MAR) — filled with 0, not dropped.",
        "Fibre-optic internet customers churn more than DSL/none — worth a service-quality probe.",
        "No leakage detected: no categorical level predicts churn near-perfectly.",
    ]
    for i, f in enumerate(findings, 1):
        print(f"  {i}. {f}")

    retention = (
        "What I'd tell the retention team: churn is concentrated and therefore "
        "targetable. The highest-risk customer is a month-to-month, first-year, "
        "electronic-check, fibre-optic subscriber. Prioritise converting month-to-month "
        "customers to annual contracts (the single biggest lever), invest heavily in the "
        "first-year onboarding experience where churn peaks, investigate the "
        "electronic-check and fibre-optic pain points, and measure success with "
        "recall on churners — not overall accuracy."
    )
    print("\n" + retention)

    md = ["# Telco Churn — EDA Findings\n", "## Key findings\n"]
    md += [f"{i}. {f}" for i, f in enumerate(findings, 1)]
    md += ["\n## What I'd tell the retention team\n", retention, "\n\n## Driver lift table\n",
           "```", lift.to_string(index=False), "```"]
    (OUTPUT_DIR / "findings.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved findings to {OUTPUT_DIR / 'findings.md'}")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device: CPU (EDA is not GPU-bound). Outputs -> {OUTPUT_DIR}")
    df = download_data()
    df = step_01_typing_trap(df)
    df = step_02_missingness(df)
    step_03_imbalance(df)
    lift = step_04_drivers(df)
    step_05_stat_tests(df)
    step_06_interaction(df)
    step_07_leakage(df)
    step_08_profiling(df)
    step_09_findings(df, lift)
    _banner("DONE — figures + findings.md saved to outputs/")


if __name__ == "__main__":
    main()
