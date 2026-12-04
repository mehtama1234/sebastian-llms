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


def test_human_consensus_and_repeat_flip_and_judge_calibration_reporter() -> None:
    import agent_evals
    from agent_evals.calibration import (
        JudgeCalibrationReport,
        RepeatFlipReport,
        compute_repeat_flip_rate,
        evaluate_judge_calibration,
        human_consensus_labels,
    )

    # 3 annotators on 6 items (majority vote + deterministic lexicographic tie-break)
    annotators = [
        ["pass", "pass", "fail", "fail", "pass", "fail"],
        ["pass", "fail", "fail", "fail", "pass", "pass"],
        ["pass", "pass", "fail", "pass", "pass", "fail"],
    ]
    consensus = human_consensus_labels(annotators)
    assert consensus == ("pass", "pass", "fail", "fail", "pass", "fail")

    # 2-annotator tie-break: "fail" < "pass" lexicographically
    tied = human_consensus_labels([["pass", "fail"], ["fail", "pass"]])
    assert tied == ("fail", "fail")

    # Repeat-flip rate: both multi-run and two-run call signatures
    run_1 = ["pass", "pass", "fail", "fail", "pass", "fail"]
    run_2 = ["pass", "pass", "fail", "fail", "pass", "fail"]
    run_3 = ["pass", "fail", "fail", "fail", "pass", "fail"]  # 1/6 flipped

    stable = compute_repeat_flip_rate(run_1, run_2)
    assert isinstance(stable, RepeatFlipReport)
    assert stable.num_runs == 2
    assert stable.flipped_items == 0
    assert stable.flip_rate == 0.0
    assert stable.pairwise_agreement == 1.0

    unstable = compute_repeat_flip_rate([run_1, run_2, run_3])
    assert unstable.num_runs == 3
    assert unstable.flipped_items == 1
    assert math.isclose(unstable.flip_rate, 1 / 6, rel_tol=1e-12)
    # 3 pairs: (r1,r2)=6/6, (r1,r3)=5/6, (r2,r3)=5/6 -> mean 16/18 = 8/9
    assert math.isclose(unstable.pairwise_agreement, 8 / 9, rel_tol=1e-12)

    # End-to-end JudgeCalibrationReport: passes when kappa & flip rate are good
    good_report = evaluate_judge_calibration(
        annotators,
        [run_1, run_2],
        positive_label="pass",
        min_kappa=0.6,
        min_observed_agreement=0.8,
        max_flip_rate=0.05,
    )
    assert isinstance(good_report, JudgeCalibrationReport)
    assert good_report.passed is True
    assert good_report.calibration.cohens_kappa == 1.0
    assert good_report.repeat_flip is not None
    assert good_report.repeat_flip.flip_rate == 0.0

    # Fails gate when repeat-flip rate exceeds max_flip_rate even if run_1 matches consensus perfectly
    flaky_report = evaluate_judge_calibration(
        annotators,
        [run_1, run_2, run_3],
        max_flip_rate=0.05,
    )
    assert flaky_report.passed is False
    assert any("flip_rate" in r for r in flaky_report.reasons)

    # Package re-exports
    assert agent_evals.human_consensus_labels is human_consensus_labels
    assert agent_evals.compute_repeat_flip_rate is compute_repeat_flip_rate
    assert agent_evals.evaluate_judge_calibration is evaluate_judge_calibration

