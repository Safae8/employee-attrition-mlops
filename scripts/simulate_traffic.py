"""Envoie des requêtes réalistes à l'API (lignes du jeu de test) pour alimenter
Prometheus/Grafana et le journal de production utilisé par Evidently.

Usage :
  python scripts/simulate_traffic.py --n 300
  python scripts/simulate_traffic.py --n 300 --drift     # population « dérivée »
Puis : python -m src.monitoring.drift --current monitoring/production/production_data.csv
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FEATURES, load_params, resolve  # noqa: E402
from src.monitoring.drift import simulate_drift  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    df = pd.read_csv(resolve(load_params()["data"]["test_path"]))[FEATURES]
    if args.drift:
        df = simulate_drift(df, seed=random.randint(0, 10_000))
    df = df.sample(args.n, replace=True, random_state=random.randint(0, 10_000))

    counts = {"Yes": 0, "No": 0, "errors": 0}
    for _, row in df.iterrows():
        payload = json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}).encode()
        req = urllib.request.Request(f"{args.url}/predict", data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                counts[json.loads(r.read())["attrition"]] += 1
        except Exception:
            counts["errors"] += 1
        time.sleep(args.delay)
    print(f"{args.n} requêtes envoyées : {counts}")


if __name__ == "__main__":
    main()
