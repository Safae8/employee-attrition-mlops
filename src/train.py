"""Étape DVC `train` : entraînement, comparaison et sélection des modèles avec suivi MLflow.

Pour chaque modèle déclaré dans params.yaml (Logistic Regression, Random Forest) :
  1. recherche d'hyperparamètres par GridSearchCV (validation croisée stratifiée) ;
  2. évaluation sur le jeu de test (Precision, Recall, F1, ROC-AUC, PR-AUC) ;
  3. enregistrement dans MLflow (run imbriqué) : hyperparamètres, métriques,
     matrice de confusion, courbe ROC et modèle (avec signature).
Le meilleur modèle (selon `train.selection_metric`) est enregistré dans le
MLflow Model Registry (alias `champion`) et exporté dans models/ pour l'API.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import warnings
from datetime import UTC, datetime

import joblib
import mlflow
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import FEATURES, MODELS_DIR, REPORTS_DIR, ROOT_DIR, load_params, resolve
from src.features import build_pipeline
from src.metrics import compute_metrics, plot_confusion_matrix, plot_roc

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train")

# Types sérialisés par MLflow (format skops) que l'on déclare explicitement comme sûrs :
# ce sont nos propres objets, créés par ce script.
SKOPS_TRUSTED_TYPES = ["src.features.FeatureEngineer", "sklearn.tree._tree.Tree"]

ESTIMATORS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def setup_mlflow(experiment_name: str) -> None:
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT_DIR / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        # artefacts stockés localement dans mlartifacts/ (ou sur le serveur MLflow s'il est utilisé)
        artifact_location = None if uri.startswith("http") else (ROOT_DIR / "mlartifacts").as_uri()
        mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)
    log.info("MLflow tracking URI : %s", uri)


def load_split(params: dict) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    target = params["data"]["target"]
    train = pd.read_csv(resolve(params["data"]["train_path"]))
    test = pd.read_csv(resolve(params["data"]["test_path"]))
    return train[FEATURES], train[target], test[FEATURES], test[target]


def grid_for(model_params: dict) -> dict:
    return {f"classifier__{k}": v for k, v in model_params.items()}


def train_one(name, model_params, p_train, engineered, seed, X_train, y_train, X_test, y_test):
    estimator_cls = ESTIMATORS[name]
    kwargs = {"random_state": seed}
    if name == "random_forest":
        kwargs["n_jobs"] = -1
    pipeline = build_pipeline(estimator_cls(**kwargs), engineered=engineered)

    search = GridSearchCV(
        pipeline,
        param_grid=grid_for(model_params),
        scoring=p_train["scoring"],
        cv=StratifiedKFold(n_splits=p_train["cv_folds"], shuffle=True, random_state=seed),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    proba = best.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, proba, p_train["threshold"])
    best_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    return best, best_params, float(search.best_score_), metrics, proba


def main() -> None:
    params = load_params()
    p_train, p_mlflow = params["train"], params["mlflow"]
    seed = params["split"]["random_state"]
    engineered = params["features"]["engineered"]

    X_train, y_train, X_test, y_test = load_split(params)
    setup_mlflow(p_mlflow["experiment_name"])
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    results = []
    with mlflow.start_run(run_name=f"training-{datetime.now():%Y%m%d-%H%M%S}") as parent:
        mlflow.set_tags({"stage": "training", "dataset": "IBM HR Analytics Employee Attrition"})
        mlflow.log_params({
            "n_train": len(X_train), "n_test": len(X_test), "n_features": len(FEATURES),
            "engineered_features": engineered, "cv_folds": p_train["cv_folds"],
            "cv_scoring": p_train["scoring"], "threshold": p_train["threshold"],
        })

        for name, model_params in p_train["models"].items():
            log.info("Entraînement : %s", name)
            with mlflow.start_run(run_name=name, nested=True) as run:
                model, best_params, cv_score, metrics, proba = train_one(
                    name, model_params, p_train, engineered, seed, X_train, y_train, X_test, y_test
                )
                mlflow.set_tag("model_type", name)
                mlflow.log_params({f"hp_{k}": v for k, v in best_params.items()})
                mlflow.log_metric(f"cv_{p_train['scoring']}", cv_score)
                mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
                mlflow.log_figure(plot_confusion_matrix(y_test, proba, p_train["threshold"], name),
                                  f"plots/confusion_matrix_{name}.png")
                mlflow.log_figure(plot_roc(y_test, proba, name), f"plots/roc_curve_{name}.png")
                signature = infer_signature(X_test, model.predict_proba(X_test)[:, 1])
                model_info = mlflow.sklearn.log_model(model, name="model", signature=signature,
                                         input_example=X_test.head(3),
                                         skops_trusted_types=SKOPS_TRUSTED_TYPES)
                log.info("  %s -> CV %s=%.4f | test %s", name, p_train["scoring"], cv_score, metrics)
                results.append({
                    "model": name, "run_id": run.info.run_id, "model_uri": model_info.model_uri,
                    "cv_score": round(cv_score, 4), "best_params": best_params, **metrics, "_estimator": model,
                })

        # ---- sélection du meilleur modèle -------------------------------------------------
        sel = p_train["selection_metric"]
        best = max(results, key=lambda r: (r[sel], r["roc_auc"]))
        log.info("Meilleur modèle : %s (%s = %.4f)", best["model"], sel, best[sel])
        mlflow.set_tags({"best_model": best["model"], "best_run_id": best["run_id"]})
        mlflow.log_metric(f"best_test_{sel}", best[sel])

        comparison = pd.DataFrame([{k: v for k, v in r.items() if k not in ("_estimator", "model_uri")}
                                   for r in results])
        comparison.to_csv(REPORTS_DIR / "models_comparison.csv", index=False)
        mlflow.log_artifact(str(REPORTS_DIR / "models_comparison.csv"))

        # ---- Model Registry ---------------------------------------------------------------
        version = None
        try:
            mv = mlflow.register_model(best["model_uri"], p_mlflow["registered_model_name"])
            version = mv.version
            MlflowClient().set_registered_model_alias(p_mlflow["registered_model_name"], "champion", version)
            log.info("Modèle enregistré : %s v%s (alias 'champion')", p_mlflow["registered_model_name"], version)
        except Exception as exc:  # registry indisponible (ex. stockage fichier)
            log.warning("Enregistrement dans le Model Registry impossible : %s", exc)

        # ---- export pour l'API --------------------------------------------------------------
        joblib.dump(best["_estimator"], MODELS_DIR / "model.joblib")
        metadata = {
            "model_name": best["model"],
            "model_version": str(version) if version else "local",
            "registered_model_name": p_mlflow["registered_model_name"],
            "mlflow_run_id": best["run_id"],
            "parent_run_id": parent.info.run_id,
            "mlflow_model_uri": best["model_uri"],
            "best_params": best["best_params"],
            "threshold": p_train["threshold"],
            "selection_metric": sel,
            "test_metrics": {k: best[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")},
            "features": FEATURES,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        }
        (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
        mlflow.log_artifact(str(MODELS_DIR / "model_metadata.json"))

    print(comparison.drop(columns=["run_id"]).to_string(index=False))


if __name__ == "__main__":
    main()
