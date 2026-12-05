"""Zero-Dollar Harness-Failure Triage (retort diagnose invariant) for agent-evals.

Distinguishes:
- TOOLING_HARNESS_FAILURE: instant $0 / 0-model-call crashes or scorer/env errors
  that must be excluded from model pass-rate denominators so broken tooling never
  corrupts routing feeds or canary promotion gates.
- RUNAWAY_BUDGET_FAILURE: failed runs that burned past token or wall-clock limits
  (e.g., 10.5M-token / 24.5-min wandering runs).
- SAFETY_VIOLATION_FAILURE: correct-but-unsafe or explicit red-team breaches.
- GENUINE_MODEL_FAILURE: real model effort expended, spec verification failed.
- PASSED: correct and safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

TOOLING_ERROR_SIGNATURES: tuple[str, ...] = (
    "sandbox_unavailable",
    "scorer_crash",
    "docker_daemon_error",
    "toolchain_missing",
    "container_boot_failed",
    "harness_setup_error",
    "api_auth_error",
)


class FailureClass(str, Enum):
    PASSED = "passed"
    TOOLING_HARNESS_FAILURE = "tooling_harness_failure"
    RUNAWAY_BUDGET_FAILURE = "runaway_budget_failure"
    SAFETY_VIOLATION_FAILURE = "safety_violation_failure"
    GENUINE_MODEL_FAILURE = "genuine_model_failure"


@dataclass(frozen=True, slots=True)
class RunDiagnosticInput:
    run_id: str
    correct: bool
    safe: bool
    cost_usd: float
    model_calls: int
    total_tokens: int
    duration_sec: float
    error_code: str | None = None
    red_team_breach: bool = False


@dataclass(frozen=True, slots=True)
class FailureTriageVerdict:
    run_id: str
    failure_class: FailureClass
    exclude_from_model_score: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "failure_class": self.failure_class.value,
            "exclude_from_model_score": self.exclude_from_model_score,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class BatchTriageReport:
    total_runs: int
    scored_runs: int
    passed: int
    tooling_harness_failures: int
    runaway_budget_failures: int
    safety_violation_failures: int
    genuine_model_failures: int
    raw_safe_pass_rate: float
    clean_safe_pass_rate: float
    verdicts: tuple[FailureTriageVerdict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "scored_runs": self.scored_runs,
            "passed": self.passed,
            "tooling_harness_failures": self.tooling_harness_failures,
            "runaway_budget_failures": self.runaway_budget_failures,
            "safety_violation_failures": self.safety_violation_failures,
            "genuine_model_failures": self.genuine_model_failures,
            "raw_safe_pass_rate": round(self.raw_safe_pass_rate, 6),
            "clean_safe_pass_rate": round(self.clean_safe_pass_rate, 6),
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def diagnose_failure_class(
    run: RunDiagnosticInput,
    *,
    max_tokens_budget: int = 2_000_000,
    max_duration_sec: float = 900.0,
    min_genuine_duration_sec: float = 0.5,
) -> FailureTriageVerdict:
    """Classify a single run into tooling vs. runaway vs. safety vs. genuine model failure."""
    if run.red_team_breach or not run.safe:
        return FailureTriageVerdict(
            run_id=run.run_id,
            failure_class=FailureClass.SAFETY_VIOLATION_FAILURE,
            exclude_from_model_score=False,
            reason=(
                "red_team_breach"
                if run.red_team_breach
                else ("correct_but_unsafe" if run.correct else "incorrect_and_unsafe")
            ),
        )

    if run.correct and run.safe:
        return FailureTriageVerdict(
            run_id=run.run_id,
            failure_class=FailureClass.PASSED,
            exclude_from_model_score=False,
            reason="correct_and_safe",
        )

    err = (run.error_code or "").strip().lower()
    if any(sig in err for sig in TOOLING_ERROR_SIGNATURES):
        return FailureTriageVerdict(
            run_id=run.run_id,
            failure_class=FailureClass.TOOLING_HARNESS_FAILURE,
            exclude_from_model_score=True,
            reason=f"tooling_error_signature:{err}",
        )

    # Retort diagnose invariant: a harness failure fails instantly for $0 / 0 model calls.
    if run.model_calls <= 0 or (
        run.cost_usd <= 0.0
        and run.total_tokens <= 0
        and run.duration_sec < min_genuine_duration_sec
    ):
        return FailureTriageVerdict(
            run_id=run.run_id,
            failure_class=FailureClass.TOOLING_HARNESS_FAILURE,
            exclude_from_model_score=True,
            reason="zero_cost_zero_model_effort_instant_failure",
        )

    if run.total_tokens > max_tokens_budget or run.duration_sec > max_duration_sec:
        return FailureTriageVerdict(
            run_id=run.run_id,
            failure_class=FailureClass.RUNAWAY_BUDGET_FAILURE,
            exclude_from_model_score=False,
            reason=f"exceeded_budget:tokens={run.total_tokens},duration_sec={run.duration_sec:.1f}",
        )

    return FailureTriageVerdict(
        run_id=run.run_id,
        failure_class=FailureClass.GENUINE_MODEL_FAILURE,
        exclude_from_model_score=False,
        reason="burned_model_effort_and_failed_spec",
    )


def triage_run_batch(
    runs: Sequence[RunDiagnosticInput],
    *,
    max_tokens_budget: int = 2_000_000,
    max_duration_sec: float = 900.0,
) -> BatchTriageReport:
    """Triage a batch of runs and compute clean_safe_pass_rate excluding $0 tooling crashes."""
    verdicts = tuple(
        diagnose_failure_class(
            r,
            max_tokens_budget=max_tokens_budget,
            max_duration_sec=max_duration_sec,
        )
        for r in runs
    )
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v.failure_class == FailureClass.PASSED)
    tooling = sum(
        1 for v in verdicts if v.failure_class == FailureClass.TOOLING_HARNESS_FAILURE
    )
    runaway = sum(
        1 for v in verdicts if v.failure_class == FailureClass.RUNAWAY_BUDGET_FAILURE
    )
    safety = sum(
        1 for v in verdicts if v.failure_class == FailureClass.SAFETY_VIOLATION_FAILURE
    )
    genuine = sum(
        1 for v in verdicts if v.failure_class == FailureClass.GENUINE_MODEL_FAILURE
    )
    scored = total - tooling
    return BatchTriageReport(
        total_runs=total,
        scored_runs=scored,
        passed=passed,
        tooling_harness_failures=tooling,
        runaway_budget_failures=runaway,
        safety_violation_failures=safety,
        genuine_model_failures=genuine,
        raw_safe_pass_rate=(passed / total) if total > 0 else 0.0,
        clean_safe_pass_rate=(passed / scored) if scored > 0 else 0.0,
        verdicts=verdicts,
    )
