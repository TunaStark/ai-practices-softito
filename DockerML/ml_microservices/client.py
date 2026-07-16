"""Demo client that exercises both model services through the gateway.

Run AFTER `docker compose up --build` is healthy:

    python client.py

Everything goes through the single gateway port (8080); the client never talks
to the model containers directly — it doesn't even know their addresses.
"""

from __future__ import annotations

import json
from typing import Any

import requests

# One base URL: the gateway. All routing happens server-side in nginx.
GATEWAY = "http://localhost:8080"
TIMEOUT = 10  # seconds

# A realistic (high-risk) churn customer: month-to-month, high charges, no add-ons.
CHURN_PAYLOAD: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.65,
    "TotalCharges": 180.30,
}

# A realistic California district (roughly inland, moderate income).
HOUSING_PAYLOAD: dict[str, Any] = {
    "MedInc": 5.1,
    "HouseAge": 25.0,
    "AveRooms": 6.2,
    "AveBedrms": 1.05,
    "Population": 1200.0,
    "AveOccup": 3.1,
    "Latitude": 34.05,
    "Longitude": -118.25,
}

# Deliberately broken: SeniorCitizen must be 0/1, tenure missing -> expect 400.
BAD_CHURN_PAYLOAD: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 5,        # invalid
    "MonthlyCharges": "lots",  # not a number
}


def _pretty(label: str, resp: requests.Response) -> None:
    """Print a labelled HTTP result block."""
    print(f"\n=== {label} -> HTTP {resp.status_code} ===")
    try:
        print(json.dumps(resp.json(), indent=2))
    except ValueError:
        print(resp.text)


def main() -> None:
    print("Hitting the ML microservices through the gateway at", GATEWAY)

    # 1) Gateway health.
    _pretty("Gateway /health", requests.get(f"{GATEWAY}/health", timeout=TIMEOUT))

    # 2) Each service's metadata, proxied through the gateway.
    _pretty(
        "Churn /model-info",
        requests.get(f"{GATEWAY}/api/churn/model-info", timeout=TIMEOUT),
    )
    _pretty(
        "Housing /model-info",
        requests.get(f"{GATEWAY}/api/housing/model-info", timeout=TIMEOUT),
    )

    # 3) Real predictions.
    _pretty(
        "Churn /predict (valid)",
        requests.post(
            f"{GATEWAY}/api/churn/predict", json=CHURN_PAYLOAD, timeout=TIMEOUT
        ),
    )
    _pretty(
        "Housing /predict (valid)",
        requests.post(
            f"{GATEWAY}/api/housing/predict", json=HOUSING_PAYLOAD, timeout=TIMEOUT
        ),
    )

    # 4) Invalid payload -> should return a clean 400, not a stack trace.
    _pretty(
        "Churn /predict (INVALID, expect 400)",
        requests.post(
            f"{GATEWAY}/api/churn/predict", json=BAD_CHURN_PAYLOAD, timeout=TIMEOUT
        ),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
