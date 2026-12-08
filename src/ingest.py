"""Étape DVC `ingest` : récupération du dataset IBM HR Analytics Employee Attrition.

Source officielle : Kaggle (pavansubhasht/ibm-hr-analytics-attrition-dataset).
- Si le fichier existe déjà dans data/raw/, il est simplement validé.
- Sinon, si l'API Kaggle est configurée (~/.kaggle/kaggle.json), il est téléchargé depuis Kaggle.
- Sinon, il est téléchargé depuis le dépôt GitHub public d'IBM (même fichier, sans authentification),
  ce qui permet à la CI GitHub Actions de fonctionner sans secret.
"""
from __future__ import annotations

import io
import logging
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import load_params, resolve

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("ingest")

KAGGLE_DATASET = "pavansubhasht/ibm-hr-analytics-attrition-dataset"
EXPECTED_SHAPE = (1470, 35)


def _from_kaggle(dest: Path) -> bool:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
    except ImportError:
        return False
    try:
        api = KaggleApi()
        api.authenticate()
        with tempfile.TemporaryDirectory() as tmp:
            api.dataset_download_files(KAGGLE_DATASET, path=tmp, unzip=True)
            csv = next(Path(tmp).glob("*.csv"))
            shutil.copy(csv, dest)
        log.info("Dataset téléchargé depuis Kaggle.")
        return True
    except Exception as exc:  # pas de credentials, réseau…
        log.warning("Téléchargement Kaggle impossible (%s), bascule sur GitHub.", exc)
        return False


def _from_url(url: str, dest: Path) -> None:
    log.info("Téléchargement depuis %s", url)
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read().decode("utf-8-sig")
    df = pd.read_csv(io.StringIO(raw))
    df.to_csv(dest, index=False)


def validate(df: pd.DataFrame, target: str) -> None:
    assert df.shape == EXPECTED_SHAPE, f"Forme inattendue : {df.shape} (attendu {EXPECTED_SHAPE})"
    assert target in df.columns, f"Colonne cible '{target}' absente"
    assert set(df[target].unique()) == {"Yes", "No"}, "La cible doit valoir Yes / No"
    assert df.isna().sum().sum() == 0, "Valeurs manquantes détectées"


def main() -> None:
    params = load_params()["data"]
    dest = resolve(params["raw_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        log.info("Dataset déjà présent : %s", dest)
    elif not _from_kaggle(dest):
        _from_url(params["source_url"], dest)

    df = pd.read_csv(dest, encoding="utf-8-sig")
    validate(df, params["target"])
    rate = (df[params["target"]] == "Yes").mean()
    log.info("Dataset OK : %d lignes x %d colonnes, taux d'attrition = %.1f%%", *df.shape, rate * 100)


if __name__ == "__main__":
    main()
