"""Surveillance de la dérive des données (Data Drift) avec Evidently AI.

Compare les données de référence (jeu d'entraînement) à des données « courantes » :
  * --current <csv>     : données de production (ex. log des requêtes de l'API,
                          monitoring/production_data.csv, alimenté via PREDICTION_LOG_PATH) ;
  * par défaut          : le jeu de test (aucune dérive attendue) ;
  * --simulate-drift    : jeu de test volontairement perturbé (démonstration d'une dérive).

Sorties : reports/drift/drift_report.html (rapport Evidently interactif)
          reports/drift/drift_summary.json (résumé lu par l'API -> Prometheus/Grafana)

Usage :
  python -m src.monitoring.drift
  python -m src.monitoring.drift --simulate-drift
  python -m src.monitoring.drift --current monitoring/production_data.csv --fail-on-drift
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, REPORTS_DIR, load_params, resolve

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("drift")

DRIFT_DIR = REPORTS_DIR / "drift"
# variables ordinales codées 1..5 : traitées comme catégorielles pour les tests de dérive
ORDINAL = ["Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel", "JobSatisfaction",
           "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "WorkLifeBalance"]
DISTANCE_METHODS = ("distance", "divergence", "psi", "hellinger")


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Perturbe des données pour imiter un changement de population (démonstration)."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["MonthlyIncome"] = (d["MonthlyIncome"] * rng.normal(0.75, 0.05, len(d))).round().astype(int)
    d["Age"] = (d["Age"] - rng.integers(3, 9, len(d))).clip(18, 60)
    d["DistanceFromHome"] = (d["DistanceFromHome"] + rng.integers(5, 15, len(d))).clip(1, 40)
    d.loc[rng.random(len(d)) < 0.45, "OverTime"] = "Yes"
    d.loc[rng.random(len(d)) < 0.4, "BusinessTravel"] = "Travel_Frequently"
    d["JobSatisfaction"] = rng.choice([1, 2, 3, 4], len(d), p=[0.4, 0.3, 0.2, 0.1])
    return d


def is_drifted(method: str, value: float, threshold: float) -> bool:
    # distances : dérive si score >= seuil ; tests statistiques (p-value) : dérive si p < seuil
    if any(k in method.lower() for k in DISTANCE_METHODS):
        return value >= threshold
    return value < threshold


def run_drift(reference: pd.DataFrame, current: pd.DataFrame, drift_share: float) -> tuple[dict, object]:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=[c for c in NUMERIC_FEATURES if c not in ORDINAL],
        categorical_columns=CATEGORICAL_FEATURES + ORDINAL,
    )
    ref = Dataset.from_pandas(reference[FEATURES], data_definition=definition)
    cur = Dataset.from_pandas(current[FEATURES], data_definition=definition)
    snapshot = Report([DataDriftPreset(drift_share=drift_share)]).run(current_data=cur, reference_data=ref)

    columns, n_drifted, share = {}, 0, 0.0
    for m in snapshot.dict()["metrics"]:
        cfg, value = m["config"], m["value"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            n_drifted, share = int(value["count"]), float(value["share"])
        elif cfg["type"].endswith("ValueDrift"):
            score = float(value)
            columns[cfg["column"]] = {
                "method": cfg["method"],
                "threshold": cfg["threshold"],
                "score": round(score, 4),
                "drift_detected": bool(is_drifted(cfg["method"], score, cfg["threshold"])),
            }
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_reference": len(reference),
        "n_current": len(current),
        "n_columns": len(columns),
        "n_drifted_columns": n_drifted,
        "drift_share": round(share, 4),
        "dataset_drift": share >= drift_share,
        "drifted_columns": sorted(c for c, v in columns.items() if v["drift_detected"]),
        "columns": columns,
    }
    return summary, snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapport de dérive Evidently")
    parser.add_argument("--current", type=Path, help="CSV des données courantes (production)")
    parser.add_argument("--simulate-drift", action="store_true", help="perturbe le jeu de test (démo)")
    parser.add_argument("--fail-on-drift", action="store_true", help="exit 1 si dérive détectée")
    parser.add_argument("--output-dir", type=Path, default=DRIFT_DIR)
    args = parser.parse_args()

    params = load_params()
    threshold = params["monitoring"]["drift_share_threshold"]
    reference = pd.read_csv(resolve(params["data"]["train_path"]))

    if args.current:
        current, source = pd.read_csv(args.current), str(args.current)
    else:
        current, source = pd.read_csv(resolve(params["data"]["test_path"])), "test_set"
    if args.simulate_drift:
        current, source = simulate_drift(current), f"{source}+simulated_drift"

    missing = set(FEATURES) - set(current.columns)
    if missing:
        sys.exit(f"Colonnes manquantes dans les données courantes : {sorted(missing)}")

    summary, snapshot = run_drift(reference, current, threshold)
    summary["current_source"] = source
    summary["drift_share_threshold"] = threshold

    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(args.output_dir / "drift_report.html"))
    (args.output_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2))

    log.info("Source courante : %s (%d lignes)", source, len(current))
    log.info("Colonnes en dérive : %d / %d (%.0f%%) -> %s", summary["n_drifted_columns"], summary["n_columns"],
             summary["drift_share"] * 100, summary["drifted_columns"] or "aucune")
    log.info("Rapport : %s", args.output_dir / "drift_report.html")
    if summary["dataset_drift"]:
        log.warning("DÉRIVE DU DATASET DÉTECTÉE (seuil %.0f%%) : un ré-entraînement est recommandé.", threshold * 100)
        if args.fail_on_drift:
            sys.exit(1)


if __name__ == "__main__":
    main()
