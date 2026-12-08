"""Fixtures partagées.

Les tests utilisent un petit échantillon versionné (tests/fixtures/sample_employees.csv,
300 lignes du dataset) : ils sont rapides et ne dépendent ni du téléchargement des
données ni d'un entraînement préalable, ce qui permet de les lancer en tout début de CI.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import FEATURES
from src.features import build_pipeline
from src.prepare import clean

FIXTURES = Path(__file__).parent / "fixtures"
DROP = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]


@pytest.fixture(scope="session")
def raw_sample() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "sample_employees.csv")


@pytest.fixture(scope="session")
def clean_sample(raw_sample) -> pd.DataFrame:
    return clean(raw_sample, "Attrition", DROP)


@pytest.fixture(scope="session")
def trained_artifacts(clean_sample, tmp_path_factory) -> tuple[Path, Path]:
    """Entraîne un petit modèle sur l'échantillon et le sauvegarde comme le ferait train.py."""
    out = tmp_path_factory.mktemp("model")
    pipe = build_pipeline(LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=0))
    pipe.fit(clean_sample[FEATURES], clean_sample["Attrition"])
    model_path, meta_path = out / "model.joblib", out / "model_metadata.json"
    joblib.dump(pipe, model_path)
    meta_path.write_text(json.dumps({
        "model_name": "logistic_regression", "model_version": "test", "threshold": 0.5,
        "trained_at": "2026-01-01T00:00:00+00:00",
        "test_metrics": {"roc_auc": 0.8, "f1": 0.5}, "features": FEATURES,
    }))
    return model_path, meta_path
