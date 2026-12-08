"""Smoke test d'une API déployée (bibliothèque standard uniquement : utilisable partout).

Usage : python scripts/smoke_test.py --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

EMPLOYEE = {
    "Age": 29, "BusinessTravel": "Travel_Frequently", "DailyRate": 350, "Department": "Sales",
    "DistanceFromHome": 22, "Education": 2, "EducationField": "Marketing", "EnvironmentSatisfaction": 1,
    "Gender": "Male", "HourlyRate": 45, "JobInvolvement": 2, "JobLevel": 1, "JobRole": "Sales Representative",
    "JobSatisfaction": 1, "MaritalStatus": "Single", "MonthlyIncome": 2100, "MonthlyRate": 9000,
    "NumCompaniesWorked": 5, "OverTime": "Yes", "PercentSalaryHike": 11, "PerformanceRating": 3,
    "RelationshipSatisfaction": 2, "StockOptionLevel": 0, "TotalWorkingYears": 4, "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 1, "YearsAtCompany": 1, "YearsInCurrentRole": 0, "YearsSinceLastPromotion": 0,
    "YearsWithCurrManager": 0,
}


def call(url: str, payload: dict | None = None) -> tuple[int, str]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    base = parser.parse_args().url.rstrip("/")

    checks = []
    status, body = call(f"{base}/health")
    checks.append(("GET /health", status == 200 and json.loads(body)["model_loaded"], body))
    status, body = call(f"{base}/model-info")
    checks.append(("GET /model-info", status == 200, body[:120]))
    status, body = call(f"{base}/predict", EMPLOYEE)
    ok = status == 200 and 0 <= json.loads(body)["attrition_probability"] <= 1
    checks.append(("POST /predict", ok, body))
    status, body = call(f"{base}/predict", {**EMPLOYEE, "OverTime": "Maybe"})
    checks.append(("POST /predict (entrée invalide -> 422)", status == 422, f"HTTP {status}"))
    status, body = call(f"{base}/metrics")
    checks.append(("GET /metrics", status == 200 and "api_requests_total" in body, "prometheus OK"))

    for name, ok, info in checks:
        print(f"[{'OK' if ok else 'ÉCHEC'}] {name} -> {info}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
