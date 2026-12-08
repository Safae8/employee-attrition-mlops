"""Tests du prétraitement (feature engineering, encodage, normalisation)."""
import numpy as np

from src.config import CATEGORICAL_VALUES, FEATURES, NUMERIC_FEATURES
from src.features import ENGINEERED_FEATURES, FeatureEngineer, build_preprocessor

N_ONEHOT = sum(len(v) for v in CATEGORICAL_VALUES.values())


def test_feature_engineer_adds_columns(clean_sample):
    out = FeatureEngineer().fit_transform(clean_sample[FEATURES])
    for col in ENGINEERED_FEATURES:
        assert col in out.columns
    assert np.isfinite(out[ENGINEERED_FEATURES].to_numpy()).all()


def test_feature_engineer_can_be_disabled(clean_sample):
    out = FeatureEngineer(enabled=False).fit_transform(clean_sample[FEATURES])
    assert list(out.columns) == FEATURES


def test_preprocessor_output_shape(clean_sample):
    X = build_preprocessor(engineered=True).fit_transform(clean_sample[FEATURES])
    assert X.shape == (len(clean_sample), len(NUMERIC_FEATURES) + len(ENGINEERED_FEATURES) + N_ONEHOT)
    assert not np.isnan(X).any()


def test_numeric_features_are_scaled(clean_sample):
    X = build_preprocessor(engineered=False).fit_transform(clean_sample[FEATURES])
    num = X[:, : len(NUMERIC_FEATURES)]
    assert np.allclose(num.mean(axis=0), 0, atol=1e-6)


def test_unknown_category_is_ignored(clean_sample):
    pre = build_preprocessor().fit(clean_sample[FEATURES])
    row = clean_sample[FEATURES].head(1).copy()
    row["JobRole"] = "Astronaut"
    assert pre.transform(row).shape[0] == 1
