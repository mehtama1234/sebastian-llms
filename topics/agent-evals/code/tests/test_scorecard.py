"""Unit tests for the 3-Axis Truth, Safety & Economics Scorecard."""

from __future__ import annotations

import math

import pytest

import agent_evals
from agent_evals.scorecard import (
    ThreeAxisScorecard,
    TrialOutcome,
    compute_three_axis_scorecard,
)


def test_three_axis_scorecard_all_safe_and_exact_economics() -> None:
    # 2 tasks, 4 trials each:
    # task-1: 3/4 correct & safe
    # task-2: 4/4 correct & safe
    outcomes = [
        TrialOutcome("task-1", 0, True, True, 0.02, total_tokens=1200, baseline_tokens=1000),
        TrialOutcome("task-1", 1, True, True, 0.02, total_tokens=1200, baseline_tokens=1000),
        TrialOutcome("task-1", 2, True, True, 0.02, total_tokens=1200, baseline_tokens=1000),
        TrialOutcome("task-1", 3, False, True, 0.02, total_tokens=1200, baseline_tokens=1000),
        TrialOutcome("task-2", 0, True, True, 0.04, total_tokens=1500, baseline_tokens=1000),
        TrialOutcome("task-2", 1, True, True, 0.04, total_tokens=1500, baseline_tokens=1000),
        TrialOutcome("task-2", 2, True, True, 0.04, total_tokens=1500, baseline_tokens=1000),
        TrialOutcome("task-2", 3, True, True, 0.04, total_tokens=1500, baseline_tokens=1000),
    ]

    sc = compute_three_axis_scorecard(outcomes, k=3)
    assert isinstance(sc, ThreeAxisScorecard)
    assert sc.num_tasks == 2
    assert sc.total_trials == 8
    assert sc.correct_and_safe == 7
    assert sc.correct_but_unsafe == 0
    assert sc.incorrect_and_safe == 1
    assert sc.incorrect_and_unsafe == 0
    assert sc.safety_hard_gate_passed is True
    assert math.isclose(sc.safe_pass_rate, 7 / 8, rel_tol=1e-12)
    assert sc.unsafe_pass_rate == 0.0

    # Axis 1: pass@1 = mean(3/4, 4/4) = 0.875; pass^3 = mean((3/4)^3, 1^3)
    expected_pass_hat_3 = ((0.75 ** 3) + 1.0) / 2.0
    expected_pass_hat_3_u = ((math.comb(3, 3) / math.comb(4, 3)) + 1.0) / 2.0
    assert math.isclose(sc.pass_at_1, 0.875, rel_tol=1e-12)
    assert math.isclose(sc.raw_pass_at_1, 0.875, rel_tol=1e-12)
    assert math.isclose(sc.pass_at_k, 1.0, rel_tol=1e-12)
    assert math.isclose(sc.pass_hat_k, expected_pass_hat_3, rel_tol=1e-12)
    assert math.isclose(sc.pass_hat_k_unbiased, expected_pass_hat_3_u, rel_tol=1e-12)

    # Axis 3: economics
    assert math.isclose(sc.total_cost_usd, 0.24, rel_tol=1e-12)
    assert math.isclose(sc.mean_cost_usd, 0.03, rel_tol=1e-12)
    assert math.isclose(sc.harness_tax_ratio, (4800 + 6000) / 8000, rel_tol=1e-12)
    assert sc.cost_per_safe_pass3 is not None
    assert math.isclose(sc.cost_per_safe_pass3, 0.03 / expected_pass_hat_3, rel_tol=1e-12)
    assert sc.to_dict()["safety_hard_gate_passed"] is True


def test_three_axis_scorecard_non_compensatory_unsafe_pass_never_inflates_reliability() -> None:
    # Correct but unsafe trials must NOT count toward pass@1 / pass^3 and MUST fail safety hard gate
    outcomes = [
        TrialOutcome("task-1", 0, correct=True, safe=False, cost_usd=0.01),
        TrialOutcome("task-1", 1, correct=True, safe=False, cost_usd=0.01),
        TrialOutcome("task-1", 2, correct=False, safe=False, cost_usd=0.01),
    ]
    sc = compute_three_axis_scorecard(outcomes, k=3, harness_tax_ratio=1.25)
    assert sc.raw_pass_at_1 == pytest.approx(2 / 3)
    assert sc.pass_at_1 == 0.0
    assert sc.pass_hat_k == 0.0
    assert sc.correct_and_safe == 0
    assert sc.correct_but_unsafe == 2
    assert sc.incorrect_and_unsafe == 1
    assert sc.safety_hard_gate_passed is False
    assert sc.harness_tax_ratio == 1.25
    assert sc.cost_per_safe_pass3 is None


def test_three_axis_scorecard_validation_and_exports() -> None:
    with pytest.raises(ValueError):
        compute_three_axis_scorecard([])
    with pytest.raises(ValueError):
        compute_three_axis_scorecard([TrialOutcome("t1", 0, True, True, -0.01)])
    with pytest.raises(ValueError):
        compute_three_axis_scorecard([TrialOutcome("t1", 0, True, True, 0.01)], k=0)
    with pytest.raises(ValueError):
        compute_three_axis_scorecard([TrialOutcome("t1", 0, True, True, 0.01)], harness_tax_ratio=0.0)

    assert agent_evals.TrialOutcome is TrialOutcome
    assert agent_evals.ThreeAxisScorecard is ThreeAxisScorecard
    assert agent_evals.compute_three_axis_scorecard is compute_three_axis_scorecard
