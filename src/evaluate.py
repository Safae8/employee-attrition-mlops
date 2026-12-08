"""Étape DVC `evaluate` : évaluation détaillée du modèle sélectionné + quality gate.

Sorties :
  reports/metrics.json                 -> métriques suivies par DVC (`dvc metrics show/diff`)
  reports/classification_report.txt
  reports/plots/roc.csv, precision_recall.csv, confusion.csv  -> `dvc plots show`
  reports/figures/evaluation/confusion_matrix.png, roc_curve.png, feature_importance.png

Usage : python -m src.evaluate [--gate]   (--gate : code retour 1 si les seuils ne sont pas atteints)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import classification_report, precision_recall_curve, roc_curve  # noqa: E402

from src.config import (  # noqa: E402
    FEATURES,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    load_params,
    resolve,
)
from src.metrics import compute_metrics, plot_confusion_matrix, plot_roc  # noqa: E402

EVAL_DIR = FIGURES_DIR / "evaluation"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("evaluate")


def quality_gate(metrics: dict, p_eval: dict) -> list[str]:
    failures = []
    if metrics["roc_auc"] < p_eval["min_roc_auc"]:
        failures.append(f"ROC-AUC {metrics['roc_auc']} < {p_eval['min_roc_auc']}")
    if metrics["recall"] < p_eval["min_recall"]:
        failures.append(f"Recall {metrics['recall']} < {p_eval['min_recall']}")
    return failures


def main(gate: bool = False) -> None:
    params = load_params()
    target = params["data"]["target"]
    threshold = params["train"]["threshold"]

    model = joblib.load(MODEL_PATH)
    meta = json.loads(MODEL_METADATA_PATH.read_text())
    test = pd.read_csv(resolve(params["data"]["test_path"]))
    X_test, y_test = test[FEATURES], test[target]

    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    metrics = compute_metrics(y_test, proba, threshold)
    failures = quality_gate(metrics, params["evaluate"])
    metrics["quality_gate_passed"] = not failures

    plots_dir = REPORTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    (REPORTS_DIR / "metrics.json").write_text(json.dumps({"model": meta["model_name"], **metrics}, indent=2))
    (REPORTS_DIR / "classification_report.txt").write_text(
        f"Modèle : {meta['model_name']} (seuil = {threshold})\n\n"
        + classification_report(y_test, y_pred, target_names=["No", "Yes"], digits=4)
    )

    fpr, tpr, _ = roc_curve(y_test, proba)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(plots_dir / "roc.csv", index=False)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    pd.DataFrame({"recall": rec, "precision": prec}).to_csv(plots_dir / "precision_recall.csv", index=False)
    pd.DataFrame({"actual": y_test, "predicted": y_pred}).to_csv(plots_dir / "confusion.csv", index=False)

    for fig, name in (
        (plot_confusion_matrix(y_test, proba, threshold, f"Matrice de confusion — {meta['model_name']}"),
         "confusion_matrix.png"),
        (plot_roc(y_test, proba, f"Courbe ROC — {meta['model_name']}"), "roc_curve.png"),
    ):
        fig.savefig(EVAL_DIR / name, dpi=120)
        plt.close(fig)

    # importance des variables par permutation (agnostique au modèle, sur les variables brutes)
    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                 random_state=params["split"]["random_state"], n_jobs=-1)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean, "std": imp.importances_std})
                  .sort_values("importance", ascending=False))
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#4C78A8")
    ax.set(title="Top 15 variables (permutation importance, ROC-AUC)", xlabel="Baisse moyenne du ROC-AUC")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)

    log.info("Métriques test : %s", metrics)
    log.info("Top 5 variables : %s", ", ".join(importance["feature"].head(5)))
    if failures:
        log.warning("Quality gate NON respecté : %s", "; ".join(failures))
        if gate:
            sys.exit(1)
    else:
        log.info("Quality gate respecté.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true", help="échoue (exit 1) si les seuils ne sont pas atteints")
    main(gate=parser.parse_args().gate)
