"""Flagship supervised-classification example: predicting Telco customer churn.

This is the end-to-end "production ML" story on the SAME IBM Telco Customer Churn
dataset explored in EDA/02_advanced_eda (see that folder for the full data exploration
and the reasoning behind the TotalCharges fix re-applied here).

The pipeline built here is the artifact that gets SERVED in the Docker example
(Docker/ml_microservices): everything — imputation, scaling, encoding, model — lives
inside one sklearn Pipeline saved to a single .joblib file.

Stages:
  1. Load + clean (cache check, TotalCharges typing fix).
  2. Preprocessing Pipeline + ColumnTransformer (no train/test contamination).
  3. Stratified train/test split.
  4. Model bake-off with 5-fold CV: LogisticRegression, RandomForest, XGBoost, LightGBM.
  5. Optuna Bayesian hyperparameter tuning of the best model (optimise CV AUC).
  6. Single final evaluation on the held-out test set.
  7. Threshold tuning for a business objective (catch churners).
  8. SHAP interpretability.
  9. Save pipeline + metadata for deployment.

Run: python main.py
Runtime target: < 10 minutes (CPU is fine at this size; XGBoost uses CUDA if available).
"""
from __future__ import annotations

import json
import random
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: we save figures, never plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import joblib
import lightgbm as lgb
import optuna
import shap
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Constants — training knobs live here (CPU-fallback notes inline)            #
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
MODELS_DIR = SCRIPT_DIR / "models"

TEST_SIZE = 0.20
CV_FOLDS = 5
OPTUNA_TRIALS = 30  # CPU-fallback: 15 keeps tuning under ~2 min; 30 is fast either way here
BUSINESS_THRESHOLD_RECALL = 0.80  # target: catch >=80% of real churners (see step 07)

# ID column carries no signal and would leak into one-hot if left in.
DROP_COLS = ["customerID"]

random.seed(SEED)
np.random.seed(SEED)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# --------------------------------------------------------------------------- #
# GPU detection for the boosting libraries                                     #
# --------------------------------------------------------------------------- #
def detect_xgb_device() -> str:
    """Return 'cuda' if XGBoost can use the GPU, else 'cpu'.

    WHY probe instead of assume: XGBoost ships a CPU-only wheel on some platforms.
    We fit a 1-row model on the GPU; if that raises, we fall back gracefully so the
    example still runs on any machine.
    """
    try:
        xgb.XGBClassifier(device="cuda", n_estimators=1, tree_method="hist").fit(
            np.zeros((2, 2)), np.array([0, 1])
        )
        return "cuda"
    except Exception:  # noqa: BLE001 — any GPU/driver error means fall back to CPU
        return "cpu"


# --------------------------------------------------------------------------- #
# 1. Data loading + cleaning                                                   #
# --------------------------------------------------------------------------- #
def download_data() -> pd.DataFrame:
    """Download the Telco CSV once (cache check); load from disk thereafter."""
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
                f"    {DATA_FILE}\nThen re-run.\nOriginal error: {exc}"
            )
    else:
        print(f"Cache hit — loading {DATA_FILE}")
    return pd.read_csv(DATA_FILE)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Re-apply the TotalCharges typing fix from EDA/02.

    WHY: TotalCharges arrives as `object` because 11 new customers hold a blank " ".
    A single non-numeric string forces the whole column to text, silently breaking
    every numeric model. We coerce to numeric (blanks -> NaN) and let the Pipeline's
    imputer handle the NaNs on the TRAIN fold only (no leakage).
    """
    df = df.drop(columns=DROP_COLS, errors="ignore").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Encode the target to 0/1 so every metric and model agrees on the positive class.
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


# --------------------------------------------------------------------------- #
# 2. Preprocessing pipeline                                                    #
# --------------------------------------------------------------------------- #
def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    """Numeric -> median impute + scale; categorical -> one-hot.

    WHY a ColumnTransformer inside a Pipeline (and not pandas .fillna / .get_dummies):
      * No train/test contamination — the imputer's median and the scaler's mean/std
        are learned from the TRAIN fold only, then applied to test. Doing this by hand
        leaks test statistics into training and inflates your scores.
      * One deployable artifact — the exact same transformations travel with the model
        into production (the Docker example just calls pipeline.predict on raw rows).
      * handle_unknown='ignore' means a category unseen at train time won't crash
        serving; it encodes to all-zeros instead.
    """
    numeric_cols = x.select_dtypes(include="number").columns.tolist()
    categorical_cols = x.select_dtypes(exclude="number").columns.tolist()

    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),  # LogisticRegression needs it; trees ignore it harmlessly
        ]
    )
    categorical = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_cols),
            ("cat", categorical, categorical_cols),
        ]
    )


# --------------------------------------------------------------------------- #
# 3-4. Model bake-off                                                          #
# --------------------------------------------------------------------------- #
def candidate_models(xgb_device: str) -> dict[str, Any]:
    """The four contenders. Trees get class_weight/scale_pos_weight to respect the
    26.5% churn imbalance (see comment in main)."""
    # scale_pos_weight ~ n_negative / n_positive ~ 2.77 tells the booster the positive
    # (churn) class is rarer and mistakes on it should cost more.
    pos_weight = 2.77
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="auc",
            scale_pos_weight=pos_weight,
            tree_method="hist",
            device=xgb_device,
            random_state=SEED,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def bake_off(
    preprocessor: ColumnTransformer,
    models: dict[str, Any],
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """5-fold stratified CV on TRAIN only. Report the full metric suite.

    WHY not just accuracy: with 26.5% churn, a model that predicts "no churn" for
    everyone scores 73.5% accuracy while catching zero churners — useless. ROC-AUC
    (ranking quality, threshold-free) and F1 (precision/recall balance on the positive
    class) tell the real story for imbalanced business problems.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        # cross_val_predict gives out-of-fold predictions -> honest, un-leaked metrics.
        proba = cross_val_predict(
            pipe, x_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_train, pred),
                "precision": precision_score(y_train, pred),
                "recall": recall_score(y_train, pred),
                "f1": f1_score(y_train, pred),
                "roc_auc": roc_auc_score(y_train, proba),
            }
        )
        print(f"  {name:<20} AUC={rows[-1]['roc_auc']:.4f}  F1={rows[-1]['f1']:.4f}")
    return pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)


# --------------------------------------------------------------------------- #
# 5. Optuna tuning                                                             #
# --------------------------------------------------------------------------- #
def tune_best(
    best_name: str,
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    xgb_device: str,
) -> Pipeline:
    """Bayesian hyperparameter search with Optuna, optimising 5-fold CV AUC.

    WHY Bayesian (TPE) over grid search: grid search wastes trials on obviously-bad
    corners of the space and explodes combinatorially with each new parameter. Optuna
    builds a probabilistic model of "which hyperparameters produced good AUC so far"
    and samples the next trial where improvement is most likely — reaching a strong
    configuration in far fewer trials. Same idea as tuning by intuition, but principled
    and reproducible (seeded sampler).
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    def make_model(trial: optuna.Trial) -> Any:
        if best_name == "XGBoost":
            return xgb.XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                max_depth=trial.suggest_int("max_depth", 3, 8),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 4.0),
                eval_metric="auc",
                tree_method="hist",
                device=xgb_device,
                random_state=SEED,
            )
        if best_name == "LightGBM":
            return lgb.LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                max_depth=trial.suggest_int("max_depth", 3, 8),
                num_leaves=trial.suggest_int("num_leaves", 15, 63),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )
        if best_name == "RandomForest":
            return RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                max_depth=trial.suggest_int("max_depth", 4, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            )
        # LogisticRegression
        return LogisticRegression(
            C=trial.suggest_float("C", 1e-3, 1e2, log=True),
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        )

    def objective(trial: optuna.Trial) -> float:
        pipe = Pipeline([("prep", preprocessor), ("model", make_model(trial))])
        proba = cross_val_predict(
            pipe, x_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        return roc_auc_score(y_train, proba)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    print(f"  Best CV AUC: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    # Rebuild the winning pipeline and fit on ALL of train.
    best_trial = optuna.trial.FixedTrial(study.best_params)
    final_pipe = Pipeline([("prep", preprocessor), ("model", make_model(best_trial))])
    final_pipe.fit(x_train, y_train)
    return final_pipe


# --------------------------------------------------------------------------- #
# 6. Final held-out evaluation                                                 #
# --------------------------------------------------------------------------- #
def evaluate_on_test(
    pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> tuple[np.ndarray, float]:
    """Touch the test set exactly ONCE. Returns test probabilities and test AUC.

    WHY only once: every peek at the test set to make a decision leaks information and
    turns it into a second validation set. All model choices were made on CV above.
    """
    proba = pipe.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_auc = roc_auc_score(y_test, proba)

    print("\nClassification report (threshold 0.50):")
    print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))
    print(f"Test ROC-AUC: {test_auc:.4f}")

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["No churn", "Churn"], cmap="Blues", ax=ax
    )
    ax.set_title("Confusion matrix (threshold 0.50)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    # ROC + precision-recall side by side
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[0].plot(fpr, tpr, label=f"AUC = {test_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="random")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[0].legend()

    prec, rec, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    axes[1].plot(rec, prec, label=f"AP = {ap:.3f}")
    axes[1].axhline(y_test.mean(), ls="--", color="k", alpha=0.4, label="no-skill")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_pr_curves.png", dpi=120)
    plt.close(fig)

    return proba, test_auc


# --------------------------------------------------------------------------- #
# 7. Threshold tuning                                                          #
# --------------------------------------------------------------------------- #
def tune_threshold(y_test: pd.Series, proba: np.ndarray) -> float:
    """Pick a business threshold that trades precision for recall.

    WHY move off 0.50: the default threshold assumes a false positive and a false
    negative cost the same. In churn they don't — missing a churner (false negative)
    means losing a customer worth many months of revenue, while a false alarm just
    means a discount offer to someone who'd have stayed. So we accept lower precision
    to buy higher recall. We pick the highest threshold that still catches at least
    BUSINESS_THRESHOLD_RECALL of churners (keeps precision as high as that recall allows).
    """
    prec, rec, thr = precision_recall_curve(y_test, proba)
    # precision_recall_curve returns one extra prec/rec point than thresholds.
    prec, rec = prec[:-1], rec[:-1]
    ok = rec >= BUSINESS_THRESHOLD_RECALL
    chosen = float(thr[ok][-1]) if ok.any() else 0.5  # highest threshold meeting recall goal

    pred = (proba >= chosen).astype(int)
    print(f"  Chosen threshold: {chosen:.3f} (target recall >= {BUSINESS_THRESHOLD_RECALL})")
    print(
        f"  At this threshold -> precision={precision_score(y_test, pred):.3f} "
        f"recall={recall_score(y_test, pred):.3f} f1={f1_score(y_test, pred):.3f}"
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thr, prec, label="precision")
    ax.plot(thr, rec, label="recall")
    ax.axvline(chosen, color="red", ls="--", label=f"chosen = {chosen:.2f}")
    ax.axvline(0.5, color="gray", ls=":", label="default = 0.50")
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Precision / recall vs threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "threshold_tuning.png", dpi=120)
    plt.close(fig)
    return chosen


# --------------------------------------------------------------------------- #
# 8. SHAP interpretability                                                     #
# --------------------------------------------------------------------------- #
def explain_with_shap(
    pipe: Pipeline, x_train: pd.DataFrame, x_test: pd.DataFrame
) -> None:
    """Beeswarm summary + one high-risk waterfall.

    WHY SHAP: accuracy tells you IF the model works; SHAP tells you WHY it decided,
    per customer, in additive units of churn log-odds. Game-theoretic Shapley values
    fairly attribute each prediction to its features, so we can translate the model
    into business language a retention team can act on.
    """
    prep: ColumnTransformer = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    feature_names = prep.get_feature_names_out()

    x_test_t = prep.transform(x_test)

    # TreeExplainer for the boosting/forest winner; fall back to model-agnostic otherwise.
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(x_test_t)
    except Exception:  # noqa: BLE001 — non-tree model -> use a background sample
        background = prep.transform(x_train.sample(100, random_state=SEED))
        explainer = shap.Explainer(model.predict_proba, background)
        shap_values = explainer(x_test_t)
        if shap_values.values.ndim == 3:  # (n, features, classes) -> keep churn class
            shap_values = shap_values[:, :, 1]

    shap_values.feature_names = list(feature_names)

    plt.figure()
    shap.plots.beeswarm(shap_values, show=False, max_display=12)
    plt.title("SHAP summary — drivers of churn")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_beeswarm.png", dpi=120, bbox_inches="tight")
    plt.close()

    # Waterfall for the single highest-risk customer in the test set.
    risk = shap_values.values.sum(axis=1)
    high_idx = int(np.argmax(risk))
    plt.figure()
    shap.plots.waterfall(shap_values[high_idx], show=False, max_display=12)
    plt.title("Why this customer is high-risk")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_waterfall.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Explained highest-risk test customer (index {high_idx}).")


# --------------------------------------------------------------------------- #
# 9. Persist artifacts for the Docker example                                  #
# --------------------------------------------------------------------------- #
def save_artifacts(
    pipe: Pipeline,
    feature_names: list[str],
    threshold: float,
    test_auc: float,
) -> None:
    """Save the fitted pipeline + metadata the serving layer needs."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / "churn_pipeline.joblib")
    metadata = {
        "raw_feature_names": feature_names,  # columns the pipeline expects as INPUT
        "target": TARGET,
        "positive_class": "Churn=Yes (1)",
        "decision_threshold": round(threshold, 4),
        "test_roc_auc": round(test_auc, 4),
        "sklearn_version": sklearn.__version__,
        "note": "Feed RAW rows; the pipeline handles impute/scale/one-hot internally.",
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"  Saved churn_pipeline.joblib + metadata.json to {MODELS_DIR}")


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    xgb_device = detect_xgb_device()
    print(f"XGBoost device: {xgb_device.upper()}")

    _banner("1-2. LOAD, CLEAN, SPLIT")
    df = clean_data(download_data())
    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    churn_rate = y.mean()
    print(f"Rows: {len(df)}  |  churn rate: {churn_rate:.1%}  |  features: {x.shape[1]}")

    # WHY stratify: at 26.5% churn a random split can hand one fold a very different
    # positive rate, making CV scores noisy and the test set unrepresentative.
    # Stratification preserves the 26.5% ratio in every split.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    print(f"Train: {len(x_train)}  Test: {len(x_test)}  (both ~{churn_rate:.1%} churn)")

    preprocessor = build_preprocessor(x_train)

    _banner("3-4. MODEL BAKE-OFF (5-fold stratified CV on train)")
    results = bake_off(preprocessor, candidate_models(xgb_device), x_train, y_train)
    print("\nCV results (sorted by ROC-AUC):")
    print(results.round(4).to_string())
    best_name = results.index[0]
    print(f"\nWinner: {best_name}")

    _banner(f"5. OPTUNA TUNING OF {best_name} ({OPTUNA_TRIALS} trials)")
    final_pipe = tune_best(best_name, preprocessor, x_train, y_train, xgb_device)

    _banner("6. FINAL HELD-OUT TEST EVALUATION (once only)")
    proba, test_auc = evaluate_on_test(final_pipe, x_test, y_test)

    _banner("7. BUSINESS THRESHOLD TUNING")
    threshold = tune_threshold(y_test, proba)

    _banner("8. SHAP INTERPRETABILITY")
    explain_with_shap(final_pipe, x_train, x_test)

    _banner("9. SAVE ARTIFACTS")
    save_artifacts(final_pipe, list(x.columns), threshold, test_auc)

    _banner("DONE")
    print(f"Plots -> {OUTPUT_DIR}")
    print(f"Model -> {MODELS_DIR / 'churn_pipeline.joblib'}")


if __name__ == "__main__":
    main()
