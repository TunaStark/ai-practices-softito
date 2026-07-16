# Build context is the REPO ROOT (see docker-compose.yml) so we can COPY the
# .joblib that lives under MachineLearning/ into the image at build time.

# Slim glibc base — see churn-service/Dockerfile for the alpine caveat.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# libgomp1 is LightGBM's runtime OpenMP dependency; curl is for the HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Cache the (heavier) dependency layer before copying code.
COPY DockerML/ml_microservices/housing-service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code + model artifact + metadata.
COPY DockerML/ml_microservices/housing-service/app.py .
COPY MachineLearning/02_supervised_regression/models/housing_model.joblib ./model/housing_model.joblib
COPY MachineLearning/02_supervised_regression/models/metadata.json ./model/metadata.json

# Non-root user.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD curl -fs http://localhost:8000/health || exit 1

# gunicorn (production WSGI server), 2 workers — see churn-service for the why.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "60", "app:app"]
