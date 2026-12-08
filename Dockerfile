# ---------------------------------------------------------------------------
# Image de production de l'API Employee Attrition Prediction
#   docker build -t <dockerhub_user>/employee-attrition-api:latest .
#   docker run -p 8000:8000 <dockerhub_user>/employee-attrition-api:latest
# Prérequis : models/model.joblib et models/model_metadata.json (produits par `dvc repro`)
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements-api.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements-api.txt


FROM python:3.13-slim AS runtime

LABEL org.opencontainers.image.title="employee-attrition-api" \
      org.opencontainers.image.description="FastAPI - prédiction du risque de départ des employés (IBM HR Analytics)" \
      org.opencontainers.image.source="https://github.com/<github_user>/employee-attrition-mlops"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_PATH=/app/models/model.joblib \
    MODEL_METADATA_PATH=/app/models/model_metadata.json

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY params.yaml .
COPY src/ src/
COPY api/ api/
COPY models/model.joblib models/model_metadata.json models/

RUN mkdir -p /app/reports/drift /app/logs && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
