"""API REST FastAPI de prédiction du risque de départ des employés.

Endpoints :
  GET  /              -> informations générales
  GET  /health        -> état de l'API et du modèle (sonde Docker / CI)
  GET  /model-info    -> version, seuil et métriques du modèle servi
  POST /predict       -> prédiction pour un employé
  POST /predict/batch -> prédictions pour une liste d'employés
  GET  /metrics       -> métriques Prometheus (requêtes, latence, prédictions, dérive)

Lancement : uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import csv
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import REGISTRY, GaugeMetricFamily
from starlette.responses import Response

from api.schemas import BatchPrediction, BatchRequest, Employee, Health, ModelInfo, Prediction
from src.config import FEATURES, MODEL_METADATA_PATH, MODEL_PATH, REPORTS_DIR

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

DRIFT_SUMMARY_PATH = Path(os.getenv("DRIFT_SUMMARY_PATH", REPORTS_DIR / "drift" / "drift_summary.json"))
# si défini, chaque requête de prédiction est journalisée (données « de production » pour Evidently)
PREDICTION_LOG_PATH = os.getenv("PREDICTION_LOG_PATH")

# ------------------------------------------------------------------ métriques Prometheus
REQUESTS = Counter("api_requests_total", "Nombre de requêtes HTTP", ["method", "endpoint", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Latence des requêtes HTTP", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("attrition_predictions_total", "Prédictions émises", ["outcome"])
PROBA = Histogram("attrition_probability", "Distribution des probabilités prédites",
                  buckets=[i / 10 for i in range(1, 11)])
MODEL_LOADED = Gauge("attrition_model_loaded", "1 si le modèle est chargé")
MODEL_INFO = Gauge("attrition_model_info", "Version du modèle servi", ["model_name", "model_version"])


class DriftCollector:
    """Expose le dernier résumé Evidently (reports/drift/drift_summary.json) à Prometheus."""

    def collect(self):
        if not DRIFT_SUMMARY_PATH.exists():
            return
        try:
            s = json.loads(DRIFT_SUMMARY_PATH.read_text())
        except (OSError, json.JSONDecodeError):
            return
        yield GaugeMetricFamily("attrition_data_drift_share", "Part des colonnes en dérive", value=s["drift_share"])
        yield GaugeMetricFamily("attrition_data_drift_detected", "1 si dérive du dataset",
                                value=float(s["dataset_drift"]))
        g = GaugeMetricFamily("attrition_feature_drift_score", "Score de dérive par variable", labels=["feature"])
        for col, v in s.get("columns", {}).items():
            g.add_metric([col], v["score"])
        yield g


_drift_collector = DriftCollector()
try:
    REGISTRY.register(_drift_collector)
except ValueError:  # déjà enregistré (rechargement à chaud)
    pass


# ------------------------------------------------------------------ chargement du modèle
class ModelService:
    def __init__(self) -> None:
        self.model = None
        self.metadata: dict = {}
        self._log_lock = threading.Lock()

    def load(self, model_path: Path = MODEL_PATH, metadata_path: Path = MODEL_METADATA_PATH) -> None:
        self.model = joblib.load(model_path)
        self.metadata = json.loads(Path(metadata_path).read_text()) if Path(metadata_path).exists() else {}
        MODEL_LOADED.set(1)
        MODEL_INFO.labels(self.metadata.get("model_name", "unknown"),
                          str(self.metadata.get("model_version", "unknown"))).set(1)
        log.info("Modèle chargé : %s (v%s)", self.metadata.get("model_name"), self.metadata.get("model_version"))

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))

    def predict(self, employees: list[Employee]) -> list[Prediction]:
        if self.model is None:
            raise HTTPException(status_code=503, detail="Modèle non chargé")
        df = pd.DataFrame([e.model_dump() for e in employees])[FEATURES]
        probas = self.model.predict_proba(df)[:, 1]
        results = []
        for p in probas:
            label = "Yes" if p >= self.threshold else "No"
            risk = "high" if p >= 0.7 else "medium" if p >= self.threshold else "low"
            PREDICTIONS.labels(label).inc()
            PROBA.observe(float(p))
            results.append(Prediction(attrition=label, attrition_probability=round(float(p), 4), risk_level=risk))
        self._log(df, results)
        return results

    def _log(self, df: pd.DataFrame, results: list[Prediction]) -> None:
        if not PREDICTION_LOG_PATH:
            return
        path = Path(PREDICTION_LOG_PATH)
        out = df.assign(prediction=[r.attrition for r in results],
                        probability=[r.attrition_probability for r in results],
                        timestamp=pd.Timestamp.now(tz="UTC").isoformat())
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_lock:
                out.to_csv(path, mode="a", header=not path.exists(), index=False, quoting=csv.QUOTE_MINIMAL)
        except OSError as exc:  # la journalisation ne doit jamais bloquer une prédiction
            log.warning("Journalisation impossible (%s) : %s", path, exc)


service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        service.load()
    except FileNotFoundError:
        MODEL_LOADED.set(0)
        log.error("Modèle introuvable (%s). Lancez d'abord `dvc repro` ou `python -m src.train`.", MODEL_PATH)
    yield


app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Prédiction du risque de départ des employés (IBM HR Analytics) — projet MLOps de bout en bout.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    endpoint = request.url.path
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        if endpoint != "/metrics":
            LATENCY.labels(endpoint).observe(time.perf_counter() - start)
            REQUESTS.labels(request.method, endpoint, str(status)).inc()


@app.get("/", tags=["info"])
def root():
    return {"service": "employee-attrition-api", "docs": "/docs", "health": "/health", "metrics": "/metrics"}


@app.get("/health", response_model=Health, tags=["info"])
def health():
    loaded = service.model is not None
    return Health(status="ok" if loaded else "degraded", model_loaded=loaded,
                  model_version=str(service.metadata.get("model_version")) if loaded else None)


@app.get("/model-info", response_model=ModelInfo, tags=["info"])
def model_info():
    if service.model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    m = service.metadata
    return ModelInfo(model_name=m.get("model_name", "unknown"), model_version=str(m.get("model_version", "unknown")),
                     threshold=service.threshold, trained_at=m.get("trained_at", ""),
                     test_metrics=m.get("test_metrics", {}), features=FEATURES)


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(employee: Employee):
    return service.predict([employee])[0]


@app.post("/predict/batch", response_model=BatchPrediction, tags=["prediction"])
def predict_batch(request: BatchRequest):
    preds = service.predict(request.employees)
    return BatchPrediction(predictions=preds, n_at_risk=sum(p.attrition == "Yes" for p in preds))


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
