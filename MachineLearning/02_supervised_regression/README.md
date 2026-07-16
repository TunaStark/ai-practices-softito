# Supervised Regression — California Housing

Predict the median house value of California census blocks from 8 numeric features.
Dataset ships **inside scikit-learn** (`fetch_california_housing`) — no download, fully
reproducible. The saved model uses the same `.joblib` + `metadata.json` contract as
[01_supervised_classification](../01_supervised_classification); the
[Docker gateway](../../Docker/ml_microservices) serves both.

## What this demonstrates

- **EDA-lite** — a few prints + one scatter (full method lives in the EDA track).
- **Baselines first** — `DummyRegressor(mean)` then `LinearRegression` before anything fancy.
- **Regularisation story** — Ridge vs Lasso across a swept `alpha`; Lasso zeroes
  coefficients = built-in feature selection.
- **Gradient boosting** — XGBoost + LightGBM with **early stopping** on a validation split.
- **One metrics table** — RMSE / MAE / R² for every model.
- **Diagnostics** — predicted-vs-actual, residual distribution, residuals-vs-predicted,
  learning curve.

## Theory (short version)

Regression predicts a continuous number, so error is measured by distance, not
correctness. **RMSE** squares errors — it punishes big misses hardest, use it when large
errors are costly. **MAE** is the average absolute error — robust to outliers, reads in
plain units. **R²** is relative — the fraction of variance explained versus just predicting
the mean (0 = no better than the mean, 1 = perfect). Always establish a **dumb baseline**
(the mean) first: it sets the R²=0 line and catches pipeline bugs. Plain linear regression
can over-fit correlated features with large unstable weights; **Ridge (L2)** shrinks
weights, **Lasso (L1)** shrinks and zeroes them, selecting features automatically. Tree
**gradient boosting** captures the non-linear geography of housing prices and wins here by
a wide margin; **early stopping** halts training once validation error stops improving, so
we never over-fit the round count. Residual **diagnostics** are the honesty check — any
pattern in residuals-vs-predicted means structure the model failed to capture.

## Install & run

```bash
pip install -r requirements.txt
python main.py
```

All models run on **CPU** in under a couple of minutes; XGBoost auto-uses CUDA if a GPU
wheel is present (probed at startup, prints the device). No GPU required.

## Expected output

Console: device banner, EDA-lite prints, best Lasso alpha, metrics table, winner,
saved-artifact paths.

Files written:
- `outputs/eda_income_vs_price.png`
- `outputs/regularisation_sweep.png`
- `outputs/diagnostics.png`
- `models/housing_model.joblib` + `models/metadata.json`

Representative test-set results:

| model | RMSE | MAE | R² |
|---|---|---|---|
| **LightGBM** | **0.44** | **0.29** | **0.85** |
| XGBoost | 0.44 | 0.29 | 0.85 |
| Lasso | 0.74 | 0.54 | 0.58 |
| LinearRegression | 0.74 | 0.53 | 0.58 |
| DummyMean | 1.14 | 0.91 | 0.00 |

Boosting roughly **halves** the linear RMSE — the price surface is strongly non-linear
(geography, income interactions).

## What I learned

- The **baseline is non-negotiable** — the DummyMean R²≈0 makes every later number
  interpretable.
- **RMSE, MAE, R² answer different questions**; report all three, don't pick one blindly.
- **Lasso doubles as feature selection**, but on only 8 informative features it kept them
  all — regularisation isn't automatic pruning.
- **Early stopping** removes the "how many trees?" guess and prevents over-fitting for free.
- **Residual plots** reveal what a single score hides — flat, centered residuals are the
  goal.
