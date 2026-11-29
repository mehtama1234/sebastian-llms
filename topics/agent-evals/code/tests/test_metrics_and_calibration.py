"""Tests for unbiased pass@k, pass^k reliability, and Cohen's kappa judge calibration."""

from __future__ import annotations

import math

import pytest

from agent_evals.calibration import calibrate_judge, calibration_gate
from agent_evals.metrics import (
    TaskTrialCounts,
    aggregate_reliability,
    pass_at_k,
    pass_hat_k,
    pass_hat_k_unbiased,
)


def test_pass_at_k_exact_and_edge_cases() -> None:
    # Hand-computed: n=10, c=3, k=2 -> 1 - C(7,2)/C(10,2) = 1 - 21/45 = 24/45
    assert math.isclose(pass_at_k(10, 3, 2), 24 / 45, rel_tol=1e-12)
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 3) == 1.0
    # n - c < k -> guaranteed at least one pass
    assert pass_at_k(5, 3, 3) == 1.0

    with pytest.raises(ValueError):
        pass_at_k(2, 1, 3)  # n < k
    with pytest.raises(ValueError):
        pass_at_k(5, -1, 1)
    with pytest.raises(ValueError):
        pass_at_k(5, 6, 1)
    with pytest.raises(ValueError):
        pass_at_k(5, 2, 0)


def test_pass_hat_k_and_reliability_gap() -> None:
    assert math.isclose(pass_hat_k(10, 5, 3), 0.125, rel_tol=1e-12)
    assert math.isclose(pass_hat_k_unbiased(10, 5, 3), math.comb(5, 3) / math.comb(10, 3), rel_tol=1e-12)
    assert pass_hat_k_unbiased(10, 2, 3) == 0.0
    assert pass_hat_k(5, 0, 2) == 0.0
    assert pass_hat_k(5, 5, 4) == 1.0

    report = aggregate_reliability(
        [
            TaskTrialCounts(task_id="t1", n=10, c=5),
            TaskTrialCounts(task_id="t2", n=10, c=8),
        ],
        ks=[1, 3, 5],
    )
    assert report.num_tasks == 2
    assert math.isclose(report.by_k[1].reliability_gap, 0.0, abs_tol=1e-12)
    assert report.by_k[3].reliability_gap > 0.0
    assert report.by_k[5].mean_pass_at_k > report.by_k[5].mean_pass_hat_k


def test_calibrate_judge_known_kappa_and_degenerate_cases() -> None:
    # Classic 2x2 example: TP=20, FN=5, FP=10, TN=15 (N=50)
    # p_o = 35/50 = 0.70
    # p_e = (25/50)*(30/50) + (25/50)*(20/50) = 0.30 + 0.20 = 0.50
    # kappa = (0.70 - 0.50) / (1.0 - 0.50) = 0.40
    human = ["pass"] * 25 + ["fail"] * 25
    judge = ["pass"] * 20 + ["fail"] * 5 + ["pass"] * 10 + ["fail"] * 15
    report = calibrate_judge(human, judge, positive_label="pass")

    assert report.total == 50
    assert report.confusion_matrix["pass"]["pass"] == 20
    assert report.confusion_matrix["pass"]["fail"] == 5
    assert report.confusion_matrix["fail"]["pass"] == 10
    assert report.confusion_matrix["fail"]["fail"] == 15
    assert math.isclose(report.observed_agreement, 0.70, rel_tol=1e-12)
    assert math.isclose(report.expected_agreement, 0.50, rel_tol=1e-12)
    assert math.isclose(report.cohens_kappa, 0.40, rel_tol=1e-12)
    assert report.binary_metrics is not None
    assert math.isclose(report.binary_metrics.precision, 20 / 30, rel_tol=1e-12)
    assert math.isclose(report.binary_metrics.recall, 20 / 25, rel_tol=1e-12)

    gate_fail = calibration_gate(report, min_kappa=0.6, min_observed_agreement=0.8)
    assert gate_fail.passed is False

    # Degenerate p_e == 1.0 (all single class)
    deg = calibrate_judge(["pass"] * 5, ["pass"] * 5)
    assert deg.expected_agreement == 1.0
    assert deg.observed_agreement == 1.0
    assert deg.cohens_kappa == 1.0
    assert calibration_gate(deg).passed is True

    # Length mismatch / empty errors
    with pytest.raises(ValueError):
        calibrate_judge(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        calibrate_judge([], [])
