"""Tests du monitoring de dérive (Evidently AI)."""
from src.config import FEATURES
from src.monitoring.drift import is_drifted, run_drift, simulate_drift


def test_simulate_drift_changes_distributions(clean_sample):
    drifted = simulate_drift(clean_sample)
    assert drifted["MonthlyIncome"].mean() < clean_sample["MonthlyIncome"].mean()
    assert (drifted["OverTime"] == "Yes").mean() > (clean_sample["OverTime"] == "Yes").mean()
    assert list(drifted[FEATURES].columns) == FEATURES


def test_is_drifted_semantics():
    assert is_drifted("Wasserstein distance (normed)", 0.3, 0.1)
    assert not is_drifted("Jensen-Shannon distance", 0.05, 0.1)
    assert is_drifted("chi-square p_value", 0.01, 0.05)


def test_drift_detected_on_perturbed_data(clean_sample):
    ref, cur = clean_sample.iloc[:150], clean_sample.iloc[150:]
    no_drift, _ = run_drift(ref, cur, drift_share=0.25)
    drift, _ = run_drift(ref, simulate_drift(cur), drift_share=0.25)
    assert drift["n_drifted_columns"] > no_drift["n_drifted_columns"]
    assert "MonthlyIncome" in drift["drifted_columns"]
    assert drift["dataset_drift"] is True
