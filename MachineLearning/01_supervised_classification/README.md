# Supervised Classification — Telco Customer Churn

Flagship end-to-end classification example: predict which telecom customers will churn,
then explain *why*. Same IBM Telco dataset as [EDA/02_advanced_eda](../../EDA/02_advanced_eda)
(the full data exploration lives there). The fitted pipeline saved here is served by the
[Docker microservices example](../../Docker/ml_microservices).

## What this demonstrates

- **sklearn `Pipeline` + `ColumnTransformer`** — impute, scale, one-hot inside one object
  so nothing leaks from test into train and the whole thing deploys as one `.joblib`.
- **Model bake-off** with 5-fold stratified CV: LogisticRegression, RandomForest,
  XGBoost, LightGBM.
- **Optuna** Bayesian hyperparameter tuning (optimising CV ROC-AUC).
- **Honest single** held-out test evaluation, confusion matrix, ROC + PR curves.
- **Business threshold tuning** — trading precision for recall on purpose.
- **SHAP** interpretability — beeswarm + a single-customer waterfall.

## Theory (short version)

Churn is an **imbalanced** binary problem (~26.5% positive). Accuracy is a trap: always
predicting "no churn" scores 73.5% while catching zero churners. So we judge models by
**ROC-AUC** (threshold-free ranking quality) and **F1** (precision/recall balance on the
churn class). A **pipeline** is essential because preprocessing statistics (medians, means,
category sets) must be learned from the training fold only — computing them over the whole
dataset leaks information and inflates scores. We **stratify** every split so the 26.5%
churn ratio is preserved. Tree ensembles get class weights / `scale_pos_weight` so the
rarer churn class carries more cost. Tuning uses **Optuna's TPE sampler**: instead of a
grid that wastes trials on bad regions and explodes combinatorially, it models which
hyperparameters produced good AUC and samples where improvement is most likely. Finally,
the default 0.5 **threshold** assumes false positives and false negatives cost the same —
in churn they don't (losing a customer >> a wasted discount), so we lower the threshold to
buy recall. **SHAP** attributes each prediction to its features via Shapley values, turning
the model into business-readable churn drivers.

## Install & run

```bash
pip install -r requirements.txt
python main.py
```

The four core libraries (scikit-learn, xgboost, lightgbm) run on **CPU**; XGBoost auto-uses
CUDA if a GPU wheel is present (probed at startup, prints the device). No GPU required —
the whole run finishes in a few minutes on CPU.

## Expected output

Console: device banner, load/split summary, CV bake-off table, Optuna best params, test
classification report + ROC-AUC (~0.84), chosen business threshold, saved-artifact paths.

Files written:
- `outputs/confusion_matrix.png`
- `outputs/roc_pr_curves.png`
- `outputs/threshold_tuning.png`
- `outputs/shap_beeswarm.png`
- `outputs/shap_waterfall.png`
- `models/churn_pipeline.joblib` + `models/metadata.json` (consumed by the Docker example)

Representative test-set result (LogisticRegression won the bake-off; boosting models are
within ~0.004 AUC):

| metric | value |
|---|---|
| Test ROC-AUC | ~0.84 |
| Churn recall @ 0.5 | ~0.78 |
| Churn recall @ tuned threshold | ~0.80 |

### SHAP — drivers of churn

![SHAP summary](outputs/shap_beeswarm.png)

The dominant drivers are month-to-month **contract**, short **tenure**, and high
**MonthlyCharges** — customers with no long-term commitment, little history, and a high
bill are the retention team's priority list.

## What I learned

- A **pipeline is the deliverable**, not the model alone — leakage-free preprocessing and
  deployment are the same problem solved once.
- On imbalanced data the **metric choice is the whole game**; accuracy hides failure.
- The **0.5 threshold is a business decision**, not a law — move it to match the cost of
  each error type.
- A well-regularised **LogisticRegression can match boosting** on tabular data this size;
  always keep a strong linear baseline in the bake-off.
- **SHAP** closes the loop from "the model is accurate" to "here's who to call and why".
