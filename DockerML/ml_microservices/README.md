# ML Microservices Demo (Docker Compose)

Two trained ML models, each wrapped in its own Flask API, served with
**gunicorn**, and placed behind a single **nginx API gateway** — all wired
together with **Docker Compose**. It packages the models produced by
`MachineLearning/01_supervised_classification` (customer churn) and
`MachineLearning/02_supervised_regression` (California house values) as
independently deployable services.

## What this demonstrates

- Turning a `.joblib` model into a small, validated HTTP API.
- The **API-gateway pattern**: one public entrypoint hiding internal topology.
- Docker best practices: slim base, cached dependency layers, non-root user,
  healthchecks, build-time model baking.
- Container orchestration and service discovery with Docker Compose.

## Architecture

```text
                         host machine
                              |
                     :8080 (only published port)
                              |
                 +------------v------------+
                 |     nginx gateway       |   one public door;
                 |  /api/churn/*   ---->   |   auth / rate-limit / TLS
                 |  /api/housing/* ---->   |   would live here
                 +----+---------------+----+
                      |               |
        (internal ml-net, NOT exposed to the host)
                      |               |
          +-----------v---+     +-----v-------------+
          | churn-service |     | housing-service   |
          | Flask+gunicorn|     | Flask+gunicorn    |
          |  :8000        |     |  :8000            |
          | churn_pipeline|     | housing_model     |
          |   .joblib     |     |   .joblib (LGBM)  |
          +---------------+     +-------------------+
```

The two model services have **no `ports:` mapping** — they are reachable only
from inside the private `ml-net` network, via the gateway. That is the whole
point of the microservice split.

## Endpoints (per model service, proxied through the gateway)

| Method | Gateway path                    | Purpose                             |
|--------|---------------------------------|-------------------------------------|
| GET    | `/api/churn/health`             | liveness + model metadata           |
| GET    | `/api/churn/model-info`         | full metadata card                  |
| POST   | `/api/churn/predict`            | churn probability + decision        |
| GET    | `/api/housing/health`           | liveness + model metadata           |
| GET    | `/api/housing/model-info`       | full metadata card                  |
| POST   | `/api/housing/predict`          | predicted median house value        |
| GET    | `/health`                       | gateway's own health                |

Inputs are validated with **pydantic** — a bad payload gets a helpful `400`
JSON message, never a stack trace.

## Prerequisites

- **Docker Desktop** installed and running (Windows/macOS/Linux).
- The trained models must exist (run ML examples 01 and 02 first):
  - `MachineLearning/01_supervised_classification/models/churn_pipeline.joblib`
  - `MachineLearning/02_supervised_regression/models/housing_model.joblib`
- For `client.py` on the host: `pip install requests`.

> Library versions inside the containers are pinned to the training versions
> (scikit-learn 1.9.0, lightgbm 4.6.0) so the pickles load cleanly.
> `gunicorn` is Linux-only — that's fine, it runs **inside** the Linux
> containers, not on your Windows host.

## Build & run

From this folder:

```bash
docker compose up --build
```

Compose builds all three images and starts the stack. `depends_on` with
`condition: service_healthy` makes the gateway wait until both models report
healthy before it starts routing.

Then, in a second terminal, run the demo client:

```bash
python client.py
```

Stop and clean up:

```bash
docker compose down
```

## Test with curl

```bash
# Gateway health
curl http://localhost:8080/health

# Churn prediction
curl -X POST http://localhost:8080/api/churn/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":89.65,"TotalCharges":180.30}'

# Housing prediction
curl -X POST http://localhost:8080/api/housing/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":5.1,"HouseAge":25,"AveRooms":6.2,"AveBedrms":1.05,"Population":1200,"AveOccup":3.1,"Latitude":34.05,"Longitude":-118.25}'

# Invalid payload -> clean 400
curl -X POST http://localhost:8080/api/housing/predict \
  -H "Content-Type: application/json" -d '{"MedInc":"lots"}'
```

## Expected output

- `client.py` prints gateway health, both `model-info` cards, a churn result
  (high probability -> `"churn": true` for the risky customer above), a house
  value around `~$250k`, and a `400` block for the deliberately broken payload.

## Why microservices (and the trade-offs)

**Upsides**

- **Independent scaling** — if churn traffic spikes, scale only that service.
- **Independent deploys** — retrain and redeploy one model without touching the
  other; no shared release train.
- **Technology isolation** — churn needs only scikit-learn; housing also pulls
  in LightGBM. Each image carries just its own dependencies.
- **Fault isolation** — one model crashing doesn't take the other down.

**Honest trade-offs**

- **Operational complexity** — more containers, a gateway, a network, and
  healthchecks to run and monitor than a single process would need.
- **Network latency & failure modes** — calls now cross a network hop; you have
  to reason about timeouts and partial failures.
- For a two-model demo a monolith would be simpler; the pattern pays off as the
  number of models, teams, and scaling needs grows.
