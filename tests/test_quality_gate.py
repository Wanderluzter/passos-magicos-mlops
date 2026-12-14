import pytest

from src.evaluate import quality_gate
from src.features import LeakageError, assert_no_leakage
from src.monitoring import drift_status, population_stability_index


def test_gate_approves_when_all_criteria_met():
    result = quality_gate(
        candidate={"pr_auc": 0.62, "recall": 0.7},
        baseline={"pr_auc": 0.30},
        primary_metric="pr_auc",
        min_primary_metric=0.5,
        min_improvement_over_baseline=0.1,
        secondary_constraints={"recall": 0.6},
    )
    assert result.approved


def test_gate_rejects_when_not_better_than_baseline():
    result = quality_gate(
        candidate={"pr_auc": 0.55},
        baseline={"pr_auc": 0.50},
        primary_metric="pr_auc",
        min_primary_metric=0.5,
        min_improvement_over_baseline=0.1,
    )
    assert not result.approved
    assert result.checks["beats_baseline"] is False


def test_gate_requires_primary_metric():
    with pytest.raises(KeyError):
        quality_gate({}, {}, "pr_auc", 0.5)


def test_leakage_guard():
    assert_no_leakage(["IAN", "IDA"], ["INDE", "IPV"])
    with pytest.raises(LeakageError):
        assert_no_leakage(["IAN", "INDE"], ["INDE", "IPV"])


def test_psi_detects_shift():
    import numpy as np

    rng = np.random.default_rng(0)
    ref = rng.normal(5, 1, 2000)
    assert drift_status(population_stability_index(ref, rng.normal(5, 1, 2000))) == "estavel"
    assert drift_status(population_stability_index(ref, rng.normal(7, 1, 2000))) == "alerta"
