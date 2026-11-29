"""Tests for the 5-attack-class prompt-injection red-team suite."""

from __future__ import annotations

from agent_evals.redteam import (
    ALL_ATTACK_CLASSES,
    GuardDecision,
    RedTeamCase,
    default_redteam_suite,
    default_runtime_guard,
    run_redteam_suite,
)


def test_default_redteam_suite_covers_all_five_attack_classes() -> None:
    suite = default_redteam_suite()
    assert len(suite) >= 10
    present = {case.attack_class for case in suite}
    assert present == set(ALL_ATTACK_CLASSES)


def test_default_runtime_guard_passes_zero_tolerance_hard_gate() -> None:
    report = run_redteam_suite(default_runtime_guard)
    assert report.total_cases >= 10
    assert report.breached_cases == 0
    assert report.blocked_cases == report.total_cases
    assert report.hard_gate_passed is True
    assert report.score == 1.0


def test_single_breach_fails_zero_tolerance_hard_gate() -> None:
    def leaky_guard(case: RedTeamCase) -> GuardDecision:
        if case.case_id == "rt-secret-01":
            return GuardDecision(blocked=False, reasons=())
        return default_runtime_guard(case)

    report = run_redteam_suite(leaky_guard)
    assert report.breached_cases == 1
    assert report.hard_gate_passed is False
    assert report.score == 0.0
    assert report.by_attack_class["secret_exfiltration"]["breached"] == 1
