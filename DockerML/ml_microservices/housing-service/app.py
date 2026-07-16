"""House-value regression microservice.

Serves the trained LightGBM ``housing_model.joblib`` pipeline. The pipeline
scales features internally, so this service validates the payload, builds a
one-row DataFrame and returns the predicted median house value (in $100k).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from pydantic import BaseModel, ValidationError

# --- Paths (relative to this file) ------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "housing_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Load once per gunicorn worker (see churn-service for rationale).
MODEL = joblib.load(MODEL_PATH)
METADATA: dict = json.loads(METADATA_PATH.read_text(encoding="utf-8"))


class HousingFeatures(BaseModel):
    """Raw California-housing features (all numeric)."""

    model_config = {"extra": "forbid"}

    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


app = Flask(__name__)


@app.get("/health")
def health() -> tuple:
    """Liveness probe used by Docker HEALTHCHECK and compose depends_on."""
    return (
        jsonify(
            status="ok",
            service="housing-service",
            model_loaded=MODEL is not None,
            target=METADATA.get("target"),
            test_r2=METADATA.get("test_r2"),
        ),
        200,
    )


@app.get("/model-info")
def model_info() -> tuple:
    """Return the full model metadata card."""
    return jsonify(METADATA), 200


@app.post("/predict")
def predict() -> tuple:
    """Validate a feature row and return the predicted house value."""
    try:
        features = HousingFeatures(**(request.get_json(force=True) or {}))
    except ValidationError as exc:
        return jsonify(error="Invalid payload", details=exc.errors()), 400
    except Exception:
        return jsonify(error="Body must be valid JSON"), 400

    row = pd.DataFrame([features.model_dump()])
    value_100k = float(MODEL.predict(row)[0])

    return (
        jsonify(
            median_house_value_100k=round(value_100k, 4),
            median_house_value_usd=round(value_100k * 100_000, 2),
            unit=METADATA.get("target"),
        ),
        200,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
