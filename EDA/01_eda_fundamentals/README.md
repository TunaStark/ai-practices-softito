# EDA Fundamentals — a reusable checklist (Titanic)

## What this demonstrates
A **systematic, repeatable Exploratory Data Analysis walkthrough**. The code is
organised as one function per checklist step, so the structure itself is the lesson:
apply these seven steps, in order, to any tabular dataset before you build a model.

## The theory (in short)
EDA is the phase where you *understand* the data instead of modelling it. You do it
first because every modelling decision — imputation, scaling, encoding, feature
selection, even which metric to trust — depends on facts you can only learn by
looking. The workflow moves from the whole table inward: first its size and types,
then its quality (missingness, duplicates, dead columns), then each variable alone
(univariate: shape, skew, outliers, rare categories), then each variable against the
**target** (bivariate: which features separate the outcome), then relationships
between features (correlations, which matter to linear models but far less to trees).
Two ideas recur: *correlation is not causation* (a relationship is a hypothesis, not a
mechanism), and *outliers are a decision, not an error* (keep, cap, or drop — each on
purpose). EDA ends not with plots but with a written list of concrete findings that
drive the next step.

## The reusable checklist
1. **First contact** — shape, dtypes, head, memory usage.
2. **Data quality** — missing values (count + %), duplicates, constant/near-constant columns.
3. **Univariate** — histograms + boxplots (numeric), bar charts (categorical); note skew, outliers, rare categories.
4. **Bivariate vs target** — group survival/outcome rates and numeric-vs-target boxplots.
5. **Correlations** — heatmap; remember correlation ≠ causation; trees tolerate collinearity, linear models don't.
6. **Outliers** — IQR rule; decide keep / cap / drop deliberately.
7. **Findings summary** — a numbered list of concrete, data-derived insights.

## Install & run
```bash
pip install -r requirements.txt
python main.py
```
No GPU needed — EDA is CPU-only. The Titanic dataset loads from seaborn's offline
cache (needs internet only on the very first run).

## Expected output
- Labelled console report for all seven steps (shapes, tables, p-free findings).
- Figures saved to `outputs/`: `01_missing.png`, `02_numeric_univariate.png`,
  `03_categorical_univariate.png`, `04_survival_rates.png`, `05_numeric_vs_target.png`,
  `06_correlations.png`.
- Key findings: women survived at ~74% vs men ~19%; women in 1st class ~97%;
  men in 3rd class ~14%; overall rate ~38%.

## What I learned
- EDA is a *process*, not a pile of plots — the checklist ordering (whole → parts →
  target → relationships) is what makes it repeatable and hard to skip a blind spot.
- Group **rates** beat raw counts because groups differ in size.
- The single most important early output is the findings list: numbers phrased as
  decisions ("age needs imputation", "deck is unusable"), which is what actually
  shapes the modelling that follows.
