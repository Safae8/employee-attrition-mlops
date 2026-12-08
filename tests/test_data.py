"""Tests de qualité et de préparation des données."""
import pandas as pd
import pytest

from src.config import CATEGORICAL_VALUES, FEATURES
from src.ingest import validate
from src.prepare import clean


def test_raw_sample_schema(raw_sample):
    assert raw_sample.shape[1] == 35
    assert set(raw_sample["Attrition"].unique()) == {"Yes", "No"}
    assert raw_sample.isna().sum().sum() == 0


def test_clean_drops_useless_columns_and_encodes_target(clean_sample):
    for col in ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]:
        assert col not in clean_sample.columns
    assert list(clean_sample.columns) == FEATURES + ["Attrition"]
    assert set(clean_sample["Attrition"].unique()) <= {0, 1}
    assert clean_sample["Attrition"].dtype.kind == "i"


def test_clean_removes_duplicates_and_strips_strings(raw_sample):
    dirty = pd.concat([raw_sample.head(5), raw_sample.head(5)])
    dirty["Department"] = " " + dirty["Department"] + " "
    out = clean(dirty, "Attrition", [])
    assert len(out) == 5
    assert not out["Department"].str.startswith(" ").any()


def test_categorical_values_are_known(clean_sample):
    for col, values in CATEGORICAL_VALUES.items():
        assert set(clean_sample[col].unique()) <= set(values), col


def test_clean_raises_on_missing_feature(raw_sample):
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        clean(raw_sample.drop(columns=["Age"]), "Attrition", [])


def test_validate_rejects_bad_dataset(raw_sample):
    with pytest.raises(AssertionError):
        validate(raw_sample, "Attrition")  # 300 lignes au lieu de 1470
