"""Étape DVC `eda` : exploration et visualisation (Pandas, NumPy, Matplotlib, Seaborn).

Produit des figures dans reports/figures/eda/ et un résumé dans reports/eda_summary.json.
Le notebook notebooks/01_eda.ipynb reprend la même analyse de manière interactive.
"""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.config import CATEGORICAL_FEATURES, FIGURES_DIR, REPORTS_DIR, load_params, resolve  # noqa: E402

EDA_DIR = FIGURES_DIR / "eda"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("eda")

PALETTE = {"No": "#4C78A8", "Yes": "#E45756"}
sns.set_theme(style="whitegrid", context="notebook")


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(EDA_DIR / name, dpi=120)
    plt.close(fig)


def main() -> None:
    params = load_params()["data"]
    target = params["target"]
    df = pd.read_csv(resolve(params["raw_path"]), encoding="utf-8-sig")
    df = df.drop(columns=[c for c in params["drop_columns"] if c in df.columns])
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Distribution de la cible (déséquilibre de classes)
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[target].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE, legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 15, f"{v} ({v / len(df):.1%})", ha="center")
    ax.set(title="Distribution de la variable cible Attrition", xlabel="Attrition", ylabel="Employés")
    save(fig, "01_target_distribution.png")

    # 2. Distributions des principales variables numériques selon l'attrition
    key_num = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "DistanceFromHome", "NumCompaniesWorked"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), key_num, strict=True):
        sns.kdeplot(data=df, x=col, hue=target, common_norm=False, fill=True, palette=PALETTE, ax=ax)
        ax.set_title(col)
    fig.suptitle("Variables numériques clés selon l'attrition", fontsize=14)
    save(fig, "02_numeric_distributions.png")

    # 3. Taux d'attrition par variable catégorielle
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    rates = {}
    for ax, col in zip(axes.ravel(), CATEGORICAL_FEATURES, strict=False):
        rate = df.groupby(col)[target].apply(lambda s: (s == "Yes").mean()).sort_values()
        rates[col] = rate.round(3).to_dict()
        sns.barplot(x=rate.values, y=rate.index, color="#E45756", ax=ax)
        ax.set(title=f"Taux d'attrition par {col}", xlabel="Taux", ylabel="")
    axes.ravel()[-1].axis("off")
    save(fig, "03_attrition_rate_by_category.png")

    # 4. Satisfaction / équilibre vie pro-perso
    sat_cols = ["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "JobInvolvement"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, col in zip(axes, sat_cols, strict=True):
        rate = df.groupby(col)[target].apply(lambda s: (s == "Yes").mean())
        sns.barplot(x=rate.index, y=rate.values, color="#F58518", ax=ax)
        ax.set(title=col, xlabel="Niveau (1 = faible)", ylabel="Taux d'attrition")
    save(fig, "04_satisfaction_vs_attrition.png")

    # 5. Matrice de corrélation (variables numériques + cible encodée)
    num = df.select_dtypes(include=np.number).copy()
    num[target] = (df[target] == "Yes").astype(int)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Matrice de corrélation")
    save(fig, "05_correlation_matrix.png")

    # 6. Heures supplémentaires x revenu
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df, x="OverTime", y="MonthlyIncome", hue=target, palette=PALETTE, ax=ax)
    ax.set_title("Revenu mensuel selon les heures sup. et l'attrition")
    save(fig, "06_overtime_income.png")

    target_corr = corr[target].drop(target).sort_values(key=np.abs, ascending=False)
    summary = {
        "shape": list(df.shape),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "attrition_rate": round(float((df[target] == "Yes").mean()), 4),
        "top_correlations_with_target": target_corr.head(8).round(3).to_dict(),
        "attrition_rate_by_category": rates,
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("EDA terminée : %d figures dans %s", len(list(EDA_DIR.glob('*.png'))), EDA_DIR)


if __name__ == "__main__":
    main()
