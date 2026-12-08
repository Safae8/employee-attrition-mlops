"""Tests du modèle : entraînement, métriques, quality gate et performance du modèle exporté."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, MODEL_METADATA_PATH, MODEL_PATH, load_params, resolve
from src.evaluate import quality_gate
from src.metrics import compute_metrics


def test_trained_pipeline_predicts_probabilities(trained_artifacts, clean_sample):
    model = joblib.load(trained_artifacts[0])
    proba = model.predict_proba(clean_sample[FEATURES])[:, 1]
    assert proba.shape == (len(clean_sample),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_beats_random_on_sample(trained_artifacts, clean_sample):
    model = joblib.load(trained_artifacts[0])
    proba = model.predict_proba(clean_sample[FEATURES])[:, 1]
    assert compute_metrics(clean_sample["Attrition"], proba)["roc_auc"] > 0.7


def test_compute_metrics_values():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5)
    assert set(m) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["roc_auc"] == 0.75


def test_quality_gate():
    cfg = {"min_roc_auc": 0.75, "min_recall": 0.5}
    assert quality_gate({"roc_auc": 0.8, "recall": 0.6}, cfg) == []
    assert len(quality_gate({"roc_auc": 0.7, "recall": 0.4}, cfg)) == 2


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle non entraîné (lancer `dvc repro`)")
def test_exported_model_meets_quality_gate():
    """Test de non-régression sur le vrai modèle produit par le pipeline DVC."""
    params = load_params()
    test_path = resolve(params["data"]["test_path"])
    if not test_path.exists():
        pytest.skip("jeu de test absent")
    test = pd.read_csv(test_path)
    model = joblib.load(MODEL_PATH)
    meta = json.loads(MODEL_METADATA_PATH.read_text())
    proba = model.predict_proba(test[FEATURES])[:, 1]
    metrics = compute_metrics(test[params["data"]["target"]], proba, meta["threshold"])
    assert quality_gate(metrics, params["evaluate"]) == []
