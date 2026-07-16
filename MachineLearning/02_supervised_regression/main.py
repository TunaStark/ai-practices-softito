"""Supervised regression example: predicting California house prices.

Dataset: sklearn's built-in California Housing (20,640 census blocks, 8 numeric
features, target = median house value in $100k). It ships with scikit-learn, so no
network download is needed — reliable and reproducible.

The story mirrors a real regression workflow:
  1. EDA-lite (see the EDA track for the full method).
  2. Dumb baselines FIRST (mean, then LinearRegression).
  3. Regularisation (Ridge / Lasso) with an alpha sweep — Lasso as feature selection.
  4. Gradient boosting (XGBoost + LightGBM) with early stopping.
  5. One metrics table (RMSE / MAE / R2) for every model.
  6. Diagnostics on the winner: predicted-vs-actual, residuals, learning curve.
  7. Save the best model + metadata (same contract as 01 — Docker serves both).

Run: python main.py
Runtime target: < 5 minutes (CPU is fine; XGBoost uses CUDA if available).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import joblib
import lightgbm as lgb
import sklearn
import xgboost as xgb
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Constants — knobs at the top                                                 #
# --------------------------------------------------------------------------- #
SEED = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # carved from train for early stopping
ALPHAS = np.logspace(-3, 2, 30)  # regularisation strengths to sweep
BOOST_ROUNDS = 2000  # early stopping cuts this short; CPU-fallback: fine as-is (<1 min)
EARLY_STOP = 50

SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
MODELS_DIR = SCRIPT_DIR / "models"

random.seed(SEED)
np.random.seed(SEED)


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def detect_xgb_device() -> str:
    """Return 'cuda' if XGBoost can use the GPU, else 'cpu' (probe, don't assume)."""
    try:
        xgb.XGBRegressor(device="cuda", n_estimators=1, tree_method="hist").fit(
            np.zeros((2, 2)), np.array([0.0, 1.0])
        )
        return "cuda"
    except Exception:  # noqa: BLE001 — any GPU/driver error means fall back
        return "cpu"


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# --------------------------------------------------------------------------- #
# 1. EDA-lite                                                                  #
# --------------------------------------------------------------------------- #
def eda_lite(df: pd.DataFrame, target: str) -> None:
    """Five prints + one scatter. Full EDA method lives in the EDA track."""
    print(f"Shape: {df.shape}")
    print(f"Target '{target}' range: {df[target].min():.2f} - {df[target].max():.2f} ($100k)")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Median income corr with price: {df['MedInc'].corr(df[target]):.3f}")
    print(f"Features: {[c for c in df.columns if c != target]}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(df["MedInc"], df[target], s=5, alpha=0.2)
    ax.set(xlabel="Median income (block)", ylabel="Median house value ($100k)",
           title="Income is the dominant price driver")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_income_vs_price.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. Regularisation sweep                                                      #
# --------------------------------------------------------------------------- #
def alpha_sweep(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray
) -> None:
    """Validation curve for Ridge and Lasso across ALPHAS; show Lasso zeroing coefs.

    WHY regularise: unconstrained linear regression can over-fit correlated features
    and produce large, unstable coefficients. Ridge (L2) shrinks them; Lasso (L1)
    shrinks AND drives some to exactly zero — built-in feature selection. The alpha
    that minimises validation RMSE is the sweet spot between bias and variance.
    """
    ridge_rmse, lasso_rmse, lasso_nonzero = [], [], []
    for a in ALPHAS:
        r = Ridge(alpha=a, random_state=SEED).fit(x_train, y_train)
        l = Lasso(alpha=a, random_state=SEED, max_iter=10000).fit(x_train, y_train)
        ridge_rmse.append(rmse(y_val, r.predict(x_val)))
        lasso_rmse.append(rmse(y_val, l.predict(x_val)))
        lasso_nonzero.append(int(np.sum(np.abs(l.coef_) > 1e-6)))

    best_a = ALPHAS[int(np.argmin(lasso_rmse))]
    print(f"  Best Lasso alpha (val RMSE): {best_a:.4f} "
          f"-> {lasso_nonzero[int(np.argmin(lasso_rmse))]}/8 features kept")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(ALPHAS, ridge_rmse, "o-", label="Ridge", ms=3)
    axes[0].plot(ALPHAS, lasso_rmse, "s-", label="Lasso", ms=3)
    axes[0].set(xscale="log", xlabel="alpha", ylabel="Validation RMSE",
                title="Regularisation strength vs error")
    axes[0].legend()
    axes[1].plot(ALPHAS, lasso_nonzero, "s-", color="tab:orange", ms=3)
    axes[1].set(xscale="log", xlabel="alpha", ylabel="Non-zero coefficients",
                title="Lasso zeroes features as alpha grows")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "regularisation_sweep.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4-5. Model comparison                                                        #
# --------------------------------------------------------------------------- #
def evaluate_all(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    xgb_device: str,
) -> tuple[pd.DataFrame, Any]:
    """Fit every model, score on test, return the metrics table + the best estimator.

    Metric intuition:
      * RMSE punishes big errors most (squared) — use when large misses hurt.
      * MAE is robust to outliers (absolute) — the typical error in plain units.
      * R2 is relative — fraction of variance explained vs the mean baseline (1.0 = perfect,
        0.0 = no better than predicting the mean).
    """
    models: dict[str, Any] = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=SEED),
        "Lasso": Lasso(alpha=0.01, random_state=SEED, max_iter=10000),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)

    # Boosting with early stopping on the validation split (stops when val stops improving).
    xgb_model = xgb.XGBRegressor(
        n_estimators=BOOST_ROUNDS, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        device=xgb_device, early_stopping_rounds=EARLY_STOP, random_state=SEED,
    )
    xgb_model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    models["XGBoost"] = xgb_model

    lgb_model = lgb.LGBMRegressor(
        n_estimators=BOOST_ROUNDS, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.9, random_state=SEED, n_jobs=-1, verbose=-1,
    )
    lgb_model.fit(
        x_train, y_train, eval_set=[(x_val, y_val)],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    models["LightGBM"] = lgb_model

    rows = []
    for name, model in models.items():
        pred = model.predict(x_test)
        rows.append({
            "model": name,
            "RMSE": rmse(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred),
        })
        print(f"  {name:<18} RMSE={rows[-1]['RMSE']:.4f}  R2={rows[-1]['R2']:.4f}")

    table = pd.DataFrame(rows).set_index("model").sort_values("RMSE")
    best_name = table.index[0]
    return table, (best_name, models[best_name])


# --------------------------------------------------------------------------- #
# 6. Diagnostics                                                               #
# --------------------------------------------------------------------------- #
def diagnostics(
    model: Any, name: str,
    x_train: np.ndarray, y_train: np.ndarray,
    x_test: np.ndarray, y_test: np.ndarray,
) -> None:
    """Predicted-vs-actual, residual distribution, residuals-vs-predicted, learning curve."""
    pred = model.predict(x_test)
    resid = y_test - pred

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    axes[0, 0].scatter(y_test, pred, s=5, alpha=0.2)
    lims = [y_test.min(), y_test.max()]
    axes[0, 0].plot(lims, lims, "r--", label="perfect")
    axes[0, 0].set(xlabel="Actual", ylabel="Predicted",
                   title=f"{name}: predicted vs actual")
    axes[0, 0].legend()

    axes[0, 1].hist(resid, bins=50, edgecolor="k", alpha=0.7)
    axes[0, 1].axvline(0, color="r", ls="--")
    axes[0, 1].set(xlabel="Residual (actual - pred)", ylabel="Count",
                   title="Residuals should center on 0, look normal")

    # Residuals vs predicted: any pattern (fan, curve) = signal the model missed.
    axes[1, 0].scatter(pred, resid, s=5, alpha=0.2)
    axes[1, 0].axhline(0, color="r", ls="--")
    axes[1, 0].set(xlabel="Predicted", ylabel="Residual",
                   title="Patterns here = missed structure")

    # Learning curve: does more data help, or have we plateaued?
    sizes, train_scores, val_scores = learning_curve(
        model, x_train, y_train, cv=3, scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1, random_state=SEED,
    )
    axes[1, 1].plot(sizes, -train_scores.mean(axis=1), "o-", label="train RMSE")
    axes[1, 1].plot(sizes, -val_scores.mean(axis=1), "s-", label="val RMSE")
    axes[1, 1].set(xlabel="Training samples", ylabel="RMSE",
                   title="Learning curve: does more data help?")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagnostics.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 7. Persist                                                                   #
# --------------------------------------------------------------------------- #
def save_artifacts(
    model: Any, name: str, feature_names: list[str],
    scaler: StandardScaler, test_rmse: float, test_r2: float,
) -> None:
    """Save the winner wrapped WITH its scaler so serving feeds raw rows.

    WHY wrap in a pipeline: the boosting models were trained on scaled inputs; the
    served artifact must apply the identical scaling. Bundling scaler + model in one
    Pipeline keeps the deployment contract identical to example 01.
    """
    MODELS_DIR.mkdir(exist_ok=True)
    served = Pipeline([("scale", scaler), ("model", model)])
    joblib.dump(served, MODELS_DIR / "housing_model.joblib")
    metadata = {
        "model": name,
        "raw_feature_names": feature_names,
        "target": "MedHouseVal ($100k)",
        "test_rmse": round(test_rmse, 4),
        "test_r2": round(test_r2, 4),
        "sklearn_version": sklearn.__version__,
        "note": "Feed RAW feature rows; the pipeline scales internally.",
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"  Saved housing_model.joblib + metadata.json to {MODELS_DIR}")


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    xgb_device = detect_xgb_device()
    print(f"XGBoost device: {xgb_device.upper()}")

    _banner("1. EDA-LITE")
    raw = fetch_california_housing(as_frame=True)
    df = raw.frame
    target = raw.target.name
    feature_names = list(raw.feature_names)
    eda_lite(df, target)

    x = df[feature_names].to_numpy()
    y = df[target].to_numpy()

    # Split: 60% train / 20% val (early stopping + alpha sweep) / 20% test.
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=VAL_SIZE, random_state=SEED
    )
    print(f"Train {len(x_train)} | Val {len(x_val)} | Test {len(x_test)}")

    # Scale once, fit on TRAIN only (no leakage), apply to val/test.
    scaler = StandardScaler().fit(x_train)
    x_train_s = scaler.transform(x_train)
    x_val_s = scaler.transform(x_val)
    x_test_s = scaler.transform(x_test)

    _banner("2-3. BASELINES + REGULARISATION SWEEP")
    print("  Establishing a dumb baseline before anything fancy...")
    alpha_sweep(x_train_s, y_train, x_val_s, y_val)

    _banner("4-5. MODEL COMPARISON (RMSE / MAE / R2 on test)")
    table, (best_name, best_model) = evaluate_all(
        x_train_s, y_train, x_val_s, y_val, x_test_s, y_test, xgb_device
    )
    print("\nMetrics table (sorted by RMSE):")
    print(table.round(4).to_string())
    print(f"\nWinner: {best_name}")

    _banner("6. DIAGNOSTICS ON WINNER")
    diagnostics(best_model, best_name, x_train_s, y_train, x_test_s, y_test)

    _banner("7. SAVE ARTIFACTS")
    save_artifacts(
        best_model, best_name, feature_names, scaler,
        float(table.loc[best_name, "RMSE"]), float(table.loc[best_name, "R2"]),
    )

    _banner("DONE")
    print(f"Plots -> {OUTPUT_DIR}")
    print(f"Model -> {MODELS_DIR / 'housing_model.joblib'}")


if __name__ == "__main__":
    main()
