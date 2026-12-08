"""Tests de l'API FastAPI (TestClient)."""
import json

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, service
from api.schemas import EXAMPLE_EMPLOYEE


@pytest.fixture(scope="module")
def client(trained_artifacts):
    with TestClient(app) as c:
        service.load(*trained_artifacts)  # modèle de test, indépendant du pipeline DVC
        yield c


def test_root(client):
    assert client.get("/").json()["docs"] == "/docs"


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "test"}


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["model_name"] == "logistic_regression"
    assert len(body["features"]) == 30


def test_predict_valid_employee(client):
    r = client.post("/predict", json=EXAMPLE_EMPLOYEE)
    assert r.status_code == 200
    body = r.json()
    assert body["attrition"] in {"Yes", "No"}
    assert 0 <= body["attrition_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}


def test_high_risk_profile_scores_higher_than_low_risk(client):
    low = {**EXAMPLE_EMPLOYEE, "OverTime": "No", "MonthlyIncome": 15000, "JobLevel": 4, "Age": 45,
           "TotalWorkingYears": 20, "YearsAtCompany": 12, "JobSatisfaction": 4, "EnvironmentSatisfaction": 4,
           "WorkLifeBalance": 3, "StockOptionLevel": 1, "MaritalStatus": "Married", "BusinessTravel": "Non-Travel",
           "DistanceFromHome": 2, "NumCompaniesWorked": 1}
    p_high = client.post("/predict", json=EXAMPLE_EMPLOYEE).json()["attrition_probability"]
    p_low = client.post("/predict", json=low).json()["attrition_probability"]
    assert p_high > p_low


@pytest.mark.parametrize(
    "patch",
    [
        {"OverTime": "Maybe"},          # catégorie inconnue
        {"Age": 12},                    # hors bornes
        {"JobSatisfaction": 7},         # hors échelle 1-4
        {"MonthlyIncome": "beaucoup"},  # mauvais type
        {"UnknownField": 1},            # champ non autorisé
    ],
)
def test_predict_rejects_invalid_input(client, patch):
    assert client.post("/predict", json={**EXAMPLE_EMPLOYEE, **patch}).status_code == 422


def test_predict_rejects_missing_field(client):
    payload = {k: v for k, v in EXAMPLE_EMPLOYEE.items() if k != "Age"}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"employees": [EXAMPLE_EMPLOYEE] * 3})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 3
    assert body["n_at_risk"] == sum(p["attrition"] == "Yes" for p in body["predictions"])


def test_predict_batch_rejects_empty(client):
    assert client.post("/predict/batch", json={"employees": []}).status_code == 422


def test_prometheus_metrics(client):
    client.post("/predict", json=EXAMPLE_EMPLOYEE)
    text = client.get("/metrics").text
    assert "api_requests_total" in text
    assert "attrition_predictions_total" in text
    assert "api_request_latency_seconds_bucket" in text
    assert "attrition_model_loaded 1.0" in text


def test_drift_metrics_exposed(client, tmp_path, monkeypatch):
    summary = {"drift_share": 0.3, "dataset_drift": True, "columns": {"Age": {"score": 0.42}}}
    path = tmp_path / "drift_summary.json"
    path.write_text(json.dumps(summary))
    monkeypatch.setattr(api_main, "DRIFT_SUMMARY_PATH", path)
    text = client.get("/metrics").text
    assert "attrition_data_drift_share 0.3" in text
    assert 'attrition_feature_drift_score{feature="Age"} 0.42' in text


def test_prediction_logging(client, tmp_path, monkeypatch):
    log_path = tmp_path / "production_data.csv"
    monkeypatch.setattr(api_main, "PREDICTION_LOG_PATH", str(log_path))
    client.post("/predict/batch", json={"employees": [EXAMPLE_EMPLOYEE] * 2})
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 3  # en-tête + 2 lignes
    assert "probability" in lines[0]


def test_503_when_model_not_loaded(trained_artifacts):
    with TestClient(app) as c:
        saved = service.model
        service.model = None
        try:
            assert c.post("/predict", json=EXAMPLE_EMPLOYEE).status_code == 503
            assert c.get("/health").json()["status"] == "degraded"
        finally:
            service.model = saved
