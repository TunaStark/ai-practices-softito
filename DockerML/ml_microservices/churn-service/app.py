"""Churn prediction microservice.

A thin Flask API that serves the trained ``churn_pipeline.joblib`` model.
The pipeline expects RAW customer rows (impute/scale/one-hot happen inside it),
so this service only validates the payload, builds a one-row DataFrame, and
returns the churn probability plus a thresholded decision.

WHY a dedicated service: keeping each model behind its own small API lets it be
scaled, deployed and versioned independently of the other models (the whole
point of a microservice architecture).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from pydantic import BaseModel, ValidationError

# --- Paths (relative to this file, never hardcoded absolute) ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

# --- Load model + metadata ONCE at import time ------------------------------
# WHY at import: gunicorn imports this module in every worker, so the model is
# loaded once per worker and reused across requests (no per-request disk I/O).
MODEL = joblib.load(MODEL_PATH)
METADATA: dict = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
DECISION_THRESHOLD: float = float(METADATA.get("decision_threshold", 0.5))


class ChurnFeatures(BaseModel):
    """Raw customer features expected by the pipeline.

    pydantic validates types and rejects unknown fields, so a malformed
    payload returns a clean 400 instead of an exploding scikit-learn call.
    """

    model_config = {"extra": "forbid"}  # reject unexpected keys

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int
    PhoneService: Literal["Yes", "No"]
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


app = Flask(__name__)


@app.get("/health")
def health() -> tuple:
    """Liveness probe used by Docker HEALTHCHECK and compose depends_on."""
    return (
        jsonify(
            status="ok",
            service="churn-service",
            model_loaded=MODEL is not None,
            target=METADATA.get("target"),
            test_roc_auc=METADATA.get("test_roc_auc"),
        ),
        200,
    )


@app.get("/model-info")
def model_info() -> tuple:
    """Return the full model metadata card (features, metrics, sklearn ver.)."""
    return jsonify(METADATA), 200


@app.post("/predict")
def predict() -> tuple:
    """Validate a raw customer row and return churn probability + decision."""
    try:
        features = ChurnFeatures(**(request.get_json(force=True) or {}))
    except ValidationError as exc:
        # Helpful, structured 400 — never a stack trace to the client.
        return jsonify(error="Invalid payload", details=exc.errors()), 400
    except Exception:
        return jsonify(error="Body must be valid JSON"), 400

    # Pipeline was fitted on a DataFrame, so feed it a one-row DataFrame with
    # the exact raw column names it saw during training.
    row = pd.DataFrame([features.model_dump()])
    probability = float(MODEL.predict_proba(row)[0, 1])
    will_churn = probability >= DECISION_THRESHOLD

    return (
        jsonify(
            churn=will_churn,
            probability=round(probability, 4),
            threshold=DECISION_THRESHOLD,
            label="Yes" if will_churn else "No",
        ),
        200,
    )


if __name__ == "__main__":
    # Dev-only entrypoint. In the container we serve with gunicorn instead.
    app.run(host="0.0.0.0", port=8000)
