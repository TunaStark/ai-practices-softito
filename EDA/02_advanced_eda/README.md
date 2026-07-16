# Advanced EDA — IBM Telco Customer Churn

## What this demonstrates
The layer that separates a "plot everything" pass from **senior, hypothesis-driven
EDA**: detecting data traps programmatically, reasoning about *why* data is missing,
taking class imbalance seriously, running statistical tests with honest interpretation,
finding feature interactions, and hunting for target leakage — on real, messy,
business data. Builds on the fundamentals checklist in [../01_eda_fundamentals](../01_eda_fundamentals).

## The theory (in short)
Real datasets lie to you in specific, recurring ways, and advanced EDA is the practice
of catching them. A single bad value can mistype a whole column (`TotalCharges` arrives
as text because 11 rows hold a blank string), so you detect type traps by *parseability*,
not by eyeballing dtypes. Missing data has a **mechanism** — MCAR (random), MAR
(explained by other columns), or MNAR (depends on the missing value itself) — and the
mechanism, not the count, decides the fix. When the target is imbalanced (churn ≈ 26.5%),
accuracy rewards a model that predicts the majority class and catches zero churners, so
you switch to recall / precision / ROC-AUC. Statistical tests (chi-squared for
categorical, the rank-based Mann-Whitney U for skewed numerics) confirm associations,
but with thousands of rows even trivial effects turn "significant", so a p-value is
never enough on its own — pair it with effect size. Drivers **interact** (month-to-month
*and* first-year is far worse than either alone), which only a 2-D view reveals. Finally,
**leakage** — a feature that secretly encodes the answer — is the mistake that makes a
model look brilliant offline and fail in production, so you actively hunt for it.

## Steps
1. **Typing trap** — programmatically detect object columns that are ≥95% numeric; fix + choose imputation.
2. **Missingness analysis** — the 11 blanks are all `tenure=0` new customers (MAR), a finding not noise.
3. **Target imbalance** — churn ≈ 26.5%; why accuracy misleads.
4. **Churn drivers** — rate by contract / tenure / payment / internet + a lift-over-base table.
5. **Statistical tests** — chi-squared + Mann-Whitney U with what p-values do and don't mean.
6. **Interaction heatmap** — churn across a Contract × tenure grid.
7. **Leakage hunt** — the concept + a check that no level predicts churn near-perfectly.
8. **Automated profiling** — ydata-profiling HTML report, positioned as a complement (optional-guarded).
9. **Findings** — business insights + a note to the retention team, also saved to `outputs/findings.md`.

## Install & run
```bash
pip install -r requirements.txt
python main.py
```
CPU only. The dataset downloads once to `data/` with a cache check; if offline, the
script prints manual-download instructions. `ydata-profiling` is optional and does not
install on Python 3.13 (it needs the removed `pkg_resources`) — step 8 skips cleanly and
the manual EDA (the core) still runs.

## Expected output
- Full labelled console report for all nine steps.
- Figures in `outputs/`: `01_target_imbalance.png`, `02_churn_drivers.png`,
  `03_interaction_heatmap.png` (+ `profiling_report.html` where ydata-profiling installs).
- `outputs/findings.md` with the written summary and lift table.
- Headline numbers: churn 26.5%; month-to-month 42.7% vs two-year 2.8%; first-year 47.4%;
  electronic-check 45.3%; 11 mistyped `TotalCharges` all `tenure=0`; no leakage.

## What I learned
- The most valuable EDA moves are *diagnostic*, not decorative: catching the type trap
  and explaining the missingness mechanism changed the data, not just the plots.
- A p-value on 7k rows is cheap; the lift table is what tells the business where to act.
- Leakage is the failure mode you must look for *before* modelling, because no metric
  on a leaky feature can warn you.
