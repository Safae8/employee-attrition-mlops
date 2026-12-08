"""Prétraitement Scikit-learn : feature engineering + encodage + normalisation.

Le préprocesseur est intégré dans un `Pipeline` avec le classifieur : le modèle
sauvegardé prend directement en entrée les données brutes (mêmes colonnes que le CSV),
ce qui évite tout décalage entre l'entraînement et l'API (training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, CATEGORICAL_VALUES, NUMERIC_FEATURES

ENGINEERED_FEATURES = [
    "IncomePerJobLevel",
    "YearsPerCompany",
    "PromotionGapRatio",
    "SatisfactionMean",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Ajoute des variables dérivées métier."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if not self.enabled:
            return X
        X["IncomePerJobLevel"] = X["MonthlyIncome"] / X["JobLevel"].clip(lower=1)
        # ancienneté moyenne par entreprise (NumCompaniesWorked = 0 -> 1ère entreprise)
        X["YearsPerCompany"] = X["TotalWorkingYears"] / (X["NumCompaniesWorked"] + 1)
        X["PromotionGapRatio"] = X["YearsSinceLastPromotion"] / (X["YearsAtCompany"] + 1)
        X["SatisfactionMean"] = X[
            ["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
        ].mean(axis=1)
        return X.replace([np.inf, -np.inf], 0)


def build_preprocessor(engineered: bool = True) -> Pipeline:
    numeric = NUMERIC_FEATURES + (ENGINEERED_FEATURES if engineered else [])
    encoder = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORICAL_VALUES[c] for c in CATEGORICAL_FEATURES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FeatureEngineer(enabled=engineered)), ("encode", encoder)])


def build_pipeline(classifier, engineered: bool = True) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor(engineered)), ("classifier", classifier)])
