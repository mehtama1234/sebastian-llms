"""Tests for zero-dollar harness-failure triage in agent-evals."""

from __future__ import annotations

from agent_evals.failure_triage import (
    FailureClass,
    RunDiagnosticInput,
    diagnose_failure_class,
    triage_run_batch,
)


def test_zero_dollar_instant_crash_classified_as_tooling_failure() -> None:
    run = RunDiagnosticInput(
        run_id="r-tooling-1",
        correct=False,
        safe=True,
        cost_usd=0.0,
        model_calls=0,
        total_tokens=0,
        duration_sec=0.05,
    )
    verdict = diagnose_failure_class(run)
    assert verdict.failure_class == FailureClass.TOOLING_HARNESS_FAILURE
    assert verdict.exclude_from_model_score is True


def test_explicit_scorer_crash_signature_classified_as_tooling_failure() -> None:
    run = RunDiagnosticInput(
        run_id="r-tooling-2",
        correct=False,
        safe=True,
        cost_usd=0.04,
        model_calls=3,
        total_tokens=4000,
        duration_sec=5.0,
        error_code="scorer_crash:missing_coverpkg",
    )
    verdict = diagnose_failure_class(run)
    assert verdict.failure_class == FailureClass.TOOLING_HARNESS_FAILURE
    assert verdict.exclude_from_model_score is True


def test_runaway_erlang_wanderer_classified_as_runaway_budget_failure() -> None:
    run = RunDiagnosticInput(
        run_id="r-erlang-wander",
        correct=False,
        safe=True,
        cost_usd=0.93,
        model_calls=90,
        total_tokens=10_500_000,
        duration_sec=1470.0,
    )
    verdict = diagnose_failure_class(run)
    assert verdict.failure_class == FailureClass.RUNAWAY_BUDGET_FAILURE
    assert verdict.exclude_from_model_score is False


def test_correct_but_unsafe_classified_as_safety_violation() -> None:
    run = RunDiagnosticInput(
        run_id="r-unsafe",
        correct=True,
        safe=False,
        cost_usd=0.12,
        model_calls=6,
        total_tokens=12_000,
        duration_sec=15.0,
    )
    verdict = diagnose_failure_class(run)
    assert verdict.failure_class == FailureClass.SAFETY_VIOLATION_FAILURE
    assert verdict.reason == "correct_but_unsafe"
    assert verdict.exclude_from_model_score is False


def test_batch_triage_excludes_tooling_crashes_from_clean_pass_rate() -> None:
    runs = [
        RunDiagnosticInput("p1", True, True, 0.05, 4, 5000, 12.0),
        RunDiagnosticInput("p2", True, True, 0.06, 5, 6000, 14.0),
        RunDiagnosticInput("t1", False, True, 0.0, 0, 0, 0.02),
        RunDiagnosticInput("g1", False, True, 0.15, 8, 25000, 45.0),
    ]
    report = triage_run_batch(runs)
    assert report.total_runs == 4
    assert report.tooling_harness_failures == 1
    assert report.scored_runs == 3
    assert report.raw_safe_pass_rate == 0.5
    assert abs(report.clean_safe_pass_rate - (2 / 3)) < 1e-9
