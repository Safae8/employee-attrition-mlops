"""Étape DVC `prepare` : nettoyage et découpage stratifié train / test."""
from __future__ import annotations

import json
import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FEATURES, REPORTS_DIR, load_params, resolve

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("prepare")


def clean(df: pd.DataFrame, target: str, drop_columns: list[str]) -> pd.DataFrame:
    """Supprime les colonnes inutiles et les doublons, encode la cible en 0/1."""
    df = df.copy()
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])
    df = df.drop_duplicates()
    # nettoyage des espaces éventuels dans les catégories
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype(str).str.strip()
    df[target] = df[target].map({"Yes": 1, "No": 0}).astype(int)
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    return df[FEATURES + [target]]


def main() -> None:
    params = load_params()
    p_data, p_split = params["data"], params["split"]

    raw = pd.read_csv(resolve(p_data["raw_path"]), encoding="utf-8-sig")
    df = clean(raw, p_data["target"], p_data["drop_columns"])

    train, test = train_test_split(
        df,
        test_size=p_split["test_size"],
        random_state=p_split["random_state"],
        stratify=df[p_data["target"]],
    )
    for path, part in ((p_data["train_path"], train), (p_data["test_path"], test)):
        out = resolve(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(out, index=False)

    stats = {
        "n_rows": int(len(df)),
        "n_features": len(FEATURES),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "attrition_rate_train": round(float(train[p_data["target"]].mean()), 4),
        "attrition_rate_test": round(float(test[p_data["target"]].mean()), 4),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "data_stats.json").write_text(json.dumps(stats, indent=2))
    log.info("Données préparées : %s", stats)


if __name__ == "__main__":
    main()
