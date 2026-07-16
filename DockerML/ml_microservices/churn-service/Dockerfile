# Build context is the REPO ROOT (see docker-compose.yml) so we can COPY the
# .joblib that lives under MachineLearning/ into the image at build time.

# Slim base: small image, official, security-patched. WHY not alpine? musl libc
# breaks many scientific wheels (numpy/scipy) — debian-slim keeps glibc.
FROM python:3.12-slim

# Don't buffer stdout/err (logs appear immediately) and don't write .pyc files.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# curl is needed by the HEALTHCHECK below; --no-install-recommends keeps it lean.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Copy ONLY requirements first so this layer is cached and pip does not re-run
# on every code change (Docker layer-caching best practice).
COPY DockerML/ml_microservices/churn-service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the application code and the model artifact + metadata.
COPY DockerML/ml_microservices/churn-service/app.py .
COPY MachineLearning/01_supervised_classification/models/churn_pipeline.joblib ./model/churn_pipeline.joblib
COPY MachineLearning/01_supervised_classification/models/metadata.json ./model/metadata.json

# Run as a non-root user (defence in depth: a compromised app has no root).
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Documents the port the service listens on (does not publish it by itself).
EXPOSE 8000

# Container-level liveness check; compose waits on this before starting nginx.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD curl -fs http://localhost:8000/health || exit 1

# Serve with gunicorn, NOT `flask run`. WHY: the Flask dev server is single-
# threaded and explicitly "not for production"; gunicorn is a real WSGI server
# with multiple worker processes. gunicorn is Linux-only, which is fine because
# it runs INSIDE this Linux container (the Windows host never runs it directly).
# 2 workers = a sensible small-demo default (roughly 2*CPU+1 in production).
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "60", "app:app"]
