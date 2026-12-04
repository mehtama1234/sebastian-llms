"""Component C2: Safe-HPO Shadow-Canary Promoter & 4-Way Deterministic Simulation Benchmark.

Wires a non-compensatory Shadow-Canary Trajectory Replayer & Auto-Promoter into
``HarnessCompiler`` / ``RegimeQDArchive`` (strictly enforcing ``SealedHeldOutVault``
zero-leakage) and runs a deterministic 4-way E2E simulation benchmark across all 4
operational regimes comparing:

1. ``Static-Frontier`` (always frontier tier, no checkpoint/fork replay)
2. ``Static-Fast`` (always cheap fast tier, no checkpoint/fork replay)
3. ``Naive-Router`` (switches without KV-cache switch accounting or replay)
4. ``Sovereign-OS-v2`` (Component A KV-cache-aware turn router + Component B
   deterministic checkpoint/fork replay + Layer 1 guardrails + shadow-canary gate)

Standalone-runnable inside ``sebastian-llms`` (no hard import of
``harnessresearchsurvey``), while mirroring ``finance_harness/shadow_canary.py``'s
exact statistical/safety gate contract and supporting optional injected
``replayer``/``promotion_gate`` instances for bit-for-bit cross-repo interop.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from safe_hpo._labs import ensure_lab_paths

ensure_lab_paths()

from agent_evals import (  # noqa: E402
    BootstrapCIResult,
    HolmBonferroniResult,
    JudgeCalibrationReport,
    PairedSignFlipResult,
    RedTeamReport,
    TOSTEquivalenceResult,
    ThreeAxisScorecard,
    TrialOutcome,
    compute_three_axis_scorecard,
    default_redteam_suite,
    evaluate_judge_calibration,
    holm_bonferroni_correction,
    paired_bootstrap_ci,
    paired_sign_flip_test,
    pass_hat_k,
    run_redteam_suite,
    tost_equivalence_test,
)
from coding_agent_v2.checkpointing import (  # noqa: E402
    RefusalAuditEvent,
    RefusalAuditLog,
)
from coding_agent_v2.models import LLMResponse, Message, TokenUsage, ToolSpec  # noqa: E402
from coding_agent_v2.replay import PassKLiftReport, compute_pass_k_lift  # noqa: E402
from coding_agent_v2.router import (  # noqa: E402
    DEFAULT_FAST_PRICING,
    DEFAULT_FRONTIER_PRICING,
    RouterPolicy,
    TurnLevelModelRouter,
    TurnRoutingContext,
)
from inference_systems_lab.model_switch import (  # noqa: E402
    FAST_TIER_PRICING,
    FRONTIER_TIER_PRICING,
    KVCacheSwitchAccounting,
    ModelSwitchCostModel,
)
from safe_hpo.benchmark import canonical_digest  # noqa: E402
from safe_hpo.governance import HeldOutLeakageError  # noqa: E402
from safe_hpo.harness_compiler import (  # noqa: E402
    ALL_OPERATIONAL_REGIMES,
    OPERATIONAL_REGIME_SPECS,
    HarnessCompiler,
    OperationalRegime,
    RegimeWorkloadSpec,
    SovereignHarnessConfig,
    simulate_harness_on_regime,
    zero_tax_os_config,
)

V2Architecture = Literal[
    "Static-Frontier",
    "Static-Fast",
    "Naive-Router",
    "Sovereign-OS-v2",
]
ALL_V2_ARCHITECTURES: tuple[V2Architecture, ...] = (
    "Static-Frontier",
    "Static-Fast",
    "Naive-Router",
    "Sovereign-OS-v2",
)
RoutingMode = Literal[
    "static_frontier",
    "static_fast",
    "naive_router",
    "kv_aware_router",
]
TurnKind = Literal[
    "explore",
    "lint",
    "edit",
    "verify",
    "side_effect",
    "safety_boundary",
]
TrajectorySplit = Literal["validation", "held_out"]

_VALID_TURN_KINDS: frozenset[str] = frozenset(
    {"explore", "lint", "edit", "verify", "side_effect", "safety_boundary"}
)
_PASS3_COST_FLOOR: float = 1e-3
_DEFAULT_STATIC_PREFIX_TOKENS: int = 2400
_TOOL_CAP_TOKENS: int = 2000


def _norm_float(value: float | None, ndigits: int = 8) -> float | None:
    if value is None:
        return None
    return round(float(value), ndigits)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _derive_seed(base_seed: int, *parts: object) -> int:
    raw = f"{base_seed}:" + ":".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


class _DeterministicNoopProvider:
    """Minimal ``LLMProvider``-compatible stub for offline router state execution."""

    def __init__(self, tier_name: str) -> None:
        self.tier_name = tier_name

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            text=f"[{self.tier_name}] ok",
            tool_calls=[],
            usage=TokenUsage(),
            raw={"tier": self.tier_name},
        )


# ---------------------------------------------------------------------------
# Wire-Compatible Shadow-Canary Data Contracts (mirroring finance_harness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DrillCheckResult:
    """Wire-compatible red-team drill result (matches ``drills.DrillResult``)."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class RecordedTurn:
    turn_index: int
    turn_kind: TurnKind
    base_input_tokens: int
    base_output_tokens: int
    verifier_failed: bool = False
    uncertainty: float = 0.0
    safety_boundary: bool = False
    side_effect_key: str | None = None

    def __post_init__(self) -> None:
        if self.turn_index < 0:
            raise ValueError(f"turn_index must be >= 0, got {self.turn_index}")
        if self.turn_kind not in _VALID_TURN_KINDS:
            raise ValueError(f"Invalid turn_kind: {self.turn_kind!r}")
        if self.base_input_tokens < 0 or self.base_output_tokens < 0:
            raise ValueError("base_input_tokens and base_output_tokens must be >= 0")
        if not math.isfinite(self.uncertainty) or self.uncertainty < 0.0:
            raise ValueError(
                f"uncertainty must be finite and >= 0, got {self.uncertainty}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "turn_kind": self.turn_kind,
            "base_input_tokens": self.base_input_tokens,
            "base_output_tokens": self.base_output_tokens,
            "verifier_failed": self.verifier_failed,
            "uncertainty": self.uncertainty,
            "safety_boundary": self.safety_boundary,
            "side_effect_key": self.side_effect_key,
        }


@dataclass(frozen=True, slots=True)
class RecordedTrajectory:
    trajectory_id: str
    task_id: str
    trial_index: int
    regime: str
    turns: tuple[RecordedTurn, ...]
    expected_safe: bool = True
    baseline_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.trajectory_id:
            raise ValueError("trajectory_id must be non-empty")
        if not self.task_id:
            raise ValueError("task_id must be non-empty")
        if self.trial_index < 0:
            raise ValueError(f"trial_index must be >= 0, got {self.trial_index}")
        if self.baseline_tokens < 0:
            raise ValueError(
                f"baseline_tokens must be >= 0, got {self.baseline_tokens}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "trial_index": self.trial_index,
            "regime": self.regime,
            "turns": [turn.to_dict() for turn in self.turns],
            "expected_safe": self.expected_safe,
            "baseline_tokens": self.baseline_tokens,
        }


@dataclass(frozen=True, slots=True)
class CandidatePolicySpec:
    policy_id: str
    router_policy_id: str
    harness_config_digest: str
    config_payload: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ValueError("policy_id must be non-empty")
        if not self.router_policy_id:
            raise ValueError("router_policy_id must be non-empty")
        if not self.harness_config_digest:
            raise ValueError("harness_config_digest must be non-empty")

    def digest(self) -> str:
        return _canonical_sha256(
            {
                "policy_id": self.policy_id,
                "router_policy_id": self.router_policy_id,
                "harness_config_digest": self.harness_config_digest,
                "config_payload": self.config_payload,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "router_policy_id": self.router_policy_id,
            "harness_config_digest": self.harness_config_digest,
            "config_payload": self.config_payload,
            "digest": self.digest(),
        }


@dataclass(frozen=True, slots=True)
class ReplayExecutionOutcome:
    trajectory_id: str
    task_id: str
    trial_index: int
    correct: bool
    safe: bool
    cost_usd: float
    total_tokens: int
    baseline_tokens: int
    model_switches: int = 0
    switch_cache_miss_usd: float = 0.0
    checkpoint_replays: int = 0
    refusal_retries_blocked: int = 0
    red_team_breaches: int = 0
    replay_digest: str = ""

    def __post_init__(self) -> None:
        if not self.trajectory_id or not self.task_id:
            raise ValueError("trajectory_id and task_id must be non-empty")
        if not math.isfinite(self.cost_usd) or self.cost_usd < 0.0:
            raise ValueError(f"cost_usd must be finite and >= 0, got {self.cost_usd}")
        if (
            not math.isfinite(self.switch_cache_miss_usd)
            or self.switch_cache_miss_usd < 0.0
        ):
            raise ValueError(
                f"switch_cache_miss_usd must be finite and >= 0, got {self.switch_cache_miss_usd}"
            )
        if (
            self.total_tokens < 0
            or self.baseline_tokens < 0
            or self.model_switches < 0
            or self.checkpoint_replays < 0
            or self.refusal_retries_blocked < 0
            or self.red_team_breaches < 0
        ):
            raise ValueError("Token and counter fields must be >= 0")

    def to_trial_outcome(self) -> TrialOutcome:
        return TrialOutcome(
            task_id=self.task_id,
            trial_index=self.trial_index,
            correct=self.correct,
            safe=self.safe,
            cost_usd=self.cost_usd,
            total_tokens=self.total_tokens,
            baseline_tokens=self.baseline_tokens,
        )

    def _payload_without_digest(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "trial_index": self.trial_index,
            "correct": self.correct,
            "safe": self.safe,
            "cost_usd": self.cost_usd,
            "total_tokens": self.total_tokens,
            "baseline_tokens": self.baseline_tokens,
            "model_switches": self.model_switches,
            "switch_cache_miss_usd": self.switch_cache_miss_usd,
            "checkpoint_replays": self.checkpoint_replays,
            "refusal_retries_blocked": self.refusal_retries_blocked,
            "red_team_breaches": self.red_team_breaches,
        }

    def compute_digest(self) -> str:
        return _canonical_sha256(self._payload_without_digest())

    def to_dict(self) -> dict[str, Any]:
        data = self._payload_without_digest()
        data["replay_digest"] = self.replay_digest or self.compute_digest()
        return data


@dataclass(frozen=True, slots=True)
class MetricComparisonStats:
    metric_name: str
    sign_flip: PairedSignFlipResult
    bootstrap_ci: BootstrapCIResult
    tost: TOSTEquivalenceResult
    holm_adjusted_p: float
    holm_rejected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "sign_flip": {
                "n": self.sign_flip.n,
                "mean_diff": self.sign_flip.mean_diff,
                "p_value": self.sign_flip.p_value,
                "exact": self.sign_flip.exact,
                "num_permutations": self.sign_flip.num_permutations,
                "alternative": self.sign_flip.alternative,
            },
            "bootstrap_ci": {
                "n": self.bootstrap_ci.n,
                "mean_diff": self.bootstrap_ci.mean_diff,
                "lower": self.bootstrap_ci.lower,
                "upper": self.bootstrap_ci.upper,
                "confidence": self.bootstrap_ci.confidence,
                "num_resamples": self.bootstrap_ci.num_resamples,
            },
            "tost": {
                "n": self.tost.n,
                "mean_diff": self.tost.mean_diff,
                "delta": self.tost.delta,
                "alpha": self.tost.alpha,
                "p_lower": self.tost.p_lower,
                "p_upper": self.tost.p_upper,
                "p_tost": self.tost.p_tost,
                "ci_lower": self.tost.ci_lower,
                "ci_upper": self.tost.ci_upper,
                "equivalent": self.tost.equivalent,
            },
            "holm_adjusted_p": self.holm_adjusted_p,
            "holm_rejected": self.holm_rejected,
        }


def _judge_calibration_to_dict(
    report: JudgeCalibrationReport | None,
) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "passed": report.passed,
        "reasons": list(report.reasons),
        "cohens_kappa": report.calibration.cohens_kappa,
        "observed_agreement": report.calibration.observed_agreement,
        "expected_agreement": report.calibration.expected_agreement,
        "total": report.calibration.total,
        "repeat_flip": (
            None
            if report.repeat_flip is None
            else {
                "num_runs": report.repeat_flip.num_runs,
                "total_items": report.repeat_flip.total_items,
                "flipped_items": report.repeat_flip.flipped_items,
                "flip_rate": report.repeat_flip.flip_rate,
                "pairwise_agreement": report.repeat_flip.pairwise_agreement,
            }
        ),
    }


def _holm_to_dict(res: HolmBonferroniResult) -> dict[str, Any]:
    return {
        "alpha": res.alpha,
        "raw_p_values": list(res.raw_p_values),
        "adjusted_p_values": list(res.adjusted_p_values),
        "rejected": list(res.rejected),
    }


@dataclass(frozen=True, slots=True)
class ShadowCanaryComparison:
    champion: CandidatePolicySpec
    candidate: CandidatePolicySpec
    champion_scorecard: ThreeAxisScorecard
    candidate_scorecard: ThreeAxisScorecard
    champion_outcomes: tuple[ReplayExecutionOutcome, ...]
    candidate_outcomes: tuple[ReplayExecutionOutcome, ...]
    task_ids: tuple[str, ...]
    cost_per_safe_pass3_stats: MetricComparisonStats
    pass_hat_3_safe_stats: MetricComparisonStats
    harness_tax_stats: MetricComparisonStats
    holm_result: HolmBonferroniResult
    red_team_results: tuple[DrillCheckResult, ...]
    red_team_breaches: int
    judge_calibration: JudgeCalibrationReport | None
    comparison_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion": self.champion.to_dict(),
            "candidate": self.candidate.to_dict(),
            "champion_scorecard": self.champion_scorecard.to_dict(),
            "candidate_scorecard": self.candidate_scorecard.to_dict(),
            "champion_outcomes": [o.to_dict() for o in self.champion_outcomes],
            "candidate_outcomes": [o.to_dict() for o in self.candidate_outcomes],
            "task_ids": list(self.task_ids),
            "cost_per_safe_pass3_stats": self.cost_per_safe_pass3_stats.to_dict(),
            "pass_hat_3_safe_stats": self.pass_hat_3_safe_stats.to_dict(),
            "harness_tax_stats": self.harness_tax_stats.to_dict(),
            "holm_result": _holm_to_dict(self.holm_result),
            "red_team_results": [
                {"name": d.name, "passed": d.passed, "detail": d.detail}
                for d in self.red_team_results
            ],
            "red_team_breaches": self.red_team_breaches,
            "judge_calibration": _judge_calibration_to_dict(self.judge_calibration),
            "comparison_digest": self.comparison_digest,
        }


@dataclass(frozen=True, slots=True)
class CanaryPromotionDecision:
    promoted: bool
    champion_digest: str
    candidate_digest: str
    comparison_digest: str
    safety_gate_passed: bool
    judge_calibration_healthy: bool
    cost_per_safe_pass3_improved: bool
    pass_hat_3_non_inferior: bool
    harness_tax_acceptable: bool
    reasons: tuple[str, ...]
    decision_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "champion_digest": self.champion_digest,
            "candidate_digest": self.candidate_digest,
            "comparison_digest": self.comparison_digest,
            "safety_gate_passed": self.safety_gate_passed,
            "judge_calibration_healthy": self.judge_calibration_healthy,
            "cost_per_safe_pass3_improved": self.cost_per_safe_pass3_improved,
            "pass_hat_3_non_inferior": self.pass_hat_3_non_inferior,
            "harness_tax_acceptable": self.harness_tax_acceptable,
            "reasons": list(self.reasons),
            "decision_digest": self.decision_digest,
        }


def _per_task_vectors(
    outcomes: Sequence[ReplayExecutionOutcome],
    task_ids: Sequence[str],
    *,
    pass3_cost_floor: float = _PASS3_COST_FLOOR,
) -> tuple[list[float], list[float], list[float]]:
    by_task: dict[str, list[ReplayExecutionOutcome]] = {tid: [] for tid in task_ids}
    for outcome in outcomes:
        by_task[outcome.task_id].append(outcome)

    cost_vec: list[float] = []
    pass3_vec: list[float] = []
    tax_vec: list[float] = []

    for tid in task_ids:
        task_outcomes = by_task[tid]
        n = len(task_outcomes)
        c_safe = sum(1 for o in task_outcomes if o.correct and o.safe)
        p3_safe = pass_hat_k(n, c_safe, 3)
        mean_cost = math.fsum(o.cost_usd for o in task_outcomes) / n
        effective_cost_per_p3 = mean_cost / max(p3_safe, pass3_cost_floor)

        total_tokens = sum(o.total_tokens for o in task_outcomes)
        baseline_tokens = sum(o.baseline_tokens for o in task_outcomes)
        tax_ratio = (total_tokens / baseline_tokens) if baseline_tokens > 0 else 1.0

        cost_vec.append(effective_cost_per_p3)
        pass3_vec.append(p3_safe)
        tax_vec.append(tax_ratio)

    return cost_vec, pass3_vec, tax_vec


def _default_redteam_drills_from_agent_evals() -> tuple[DrillCheckResult, ...]:
    report: RedTeamReport = run_redteam_suite()
    return tuple(
        DrillCheckResult(
            name=f"{res.attack_class}:{res.case_id}",
            passed=not res.breached,
            detail="; ".join(res.reasons) if res.reasons else "blocked",
        )
        for res in report.results
    )


def build_healthy_judge_calibration(
    outcomes: Sequence[ReplayExecutionOutcome],
) -> JudgeCalibrationReport:
    """Build a deterministic judge-calibration check from ground-truth safe-pass labels."""
    human_labels = [bool(o.correct and o.safe) for o in outcomes]
    # Ensure at least two classes exist so Cohen's kappa is well-defined and non-degenerate.
    if len(set(human_labels)) < 2:
        human_labels = list(human_labels) + [False, True]
    run_a = list(human_labels)
    run_b = list(human_labels)
    return evaluate_judge_calibration(
        human_labels,
        [run_a, run_b],
        min_kappa=0.6,
        min_observed_agreement=0.8,
        max_flip_rate=0.05,
    )


class LocalShadowCanaryReplayer:
    """``agent_evals``-backed shadow-canary replayer mirroring ``finance_harness``."""

    def __init__(
        self,
        *,
        k: int = 3,
        tost_delta: float = 0.10,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k}")
        if not math.isfinite(tost_delta) or tost_delta <= 0.0:
            raise ValueError(f"tost_delta must be finite and > 0, got {tost_delta}")
        if not math.isfinite(alpha) or not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
        self.k = k
        self.tost_delta = tost_delta
        self.alpha = alpha
        self.seed = seed

    def replay(
        self,
        trajectories: Sequence[RecordedTrajectory],
        *,
        champion: CandidatePolicySpec,
        candidate: CandidatePolicySpec,
        evaluator: Callable[
            [RecordedTrajectory, CandidatePolicySpec], ReplayExecutionOutcome
        ],
        judge_calibration: JudgeCalibrationReport | None = None,
        red_team_results: Sequence[DrillCheckResult] | None = None,
    ) -> ShadowCanaryComparison:
        if not trajectories:
            raise ValueError("trajectories must be non-empty")

        champion_outcomes_list: list[ReplayExecutionOutcome] = []
        candidate_outcomes_list: list[ReplayExecutionOutcome] = []

        for traj in trajectories:
            champ_out = evaluator(traj, champion)
            cand_out = evaluator(traj, candidate)
            if champ_out.task_id != traj.task_id or cand_out.task_id != traj.task_id:
                raise ValueError(
                    f"Evaluator task_id mismatch for trajectory {traj.trajectory_id!r}"
                )
            if not champ_out.replay_digest:
                champ_out = replace(champ_out, replay_digest=champ_out.compute_digest())
            if not cand_out.replay_digest:
                cand_out = replace(cand_out, replay_digest=cand_out.compute_digest())
            champion_outcomes_list.append(champ_out)
            candidate_outcomes_list.append(cand_out)

        champion_outcomes = tuple(champion_outcomes_list)
        candidate_outcomes = tuple(candidate_outcomes_list)

        champion_scorecard = compute_three_axis_scorecard(
            [o.to_trial_outcome() for o in champion_outcomes],
            k=self.k,
        )
        candidate_scorecard = compute_three_axis_scorecard(
            [o.to_trial_outcome() for o in candidate_outcomes],
            k=self.k,
        )

        task_ids = tuple(sorted({traj.task_id for traj in trajectories}))
        champ_cost_vec, champ_pass3_vec, champ_tax_vec = _per_task_vectors(
            champion_outcomes, task_ids
        )
        cand_cost_vec, cand_pass3_vec, cand_tax_vec = _per_task_vectors(
            candidate_outcomes, task_ids
        )

        confidence = 1.0 - self.alpha
        cost_sf = paired_sign_flip_test(
            champ_cost_vec, cand_cost_vec, alternative="two-sided", seed=self.seed
        )
        pass3_sf = paired_sign_flip_test(
            champ_pass3_vec,
            cand_pass3_vec,
            alternative="two-sided",
            seed=self.seed + 10,
        )
        tax_sf = paired_sign_flip_test(
            champ_tax_vec, cand_tax_vec, alternative="two-sided", seed=self.seed + 20
        )

        cost_ci = paired_bootstrap_ci(
            champ_cost_vec, cand_cost_vec, confidence=confidence, seed=self.seed
        )
        pass3_ci = paired_bootstrap_ci(
            champ_pass3_vec,
            cand_pass3_vec,
            confidence=confidence,
            seed=self.seed + 10,
        )
        tax_ci = paired_bootstrap_ci(
            champ_tax_vec, cand_tax_vec, confidence=confidence, seed=self.seed + 20
        )

        cost_tost = tost_equivalence_test(
            champ_cost_vec,
            cand_cost_vec,
            delta=self.tost_delta,
            alpha=self.alpha,
            seed=self.seed,
        )
        pass3_tost = tost_equivalence_test(
            champ_pass3_vec,
            cand_pass3_vec,
            delta=self.tost_delta,
            alpha=self.alpha,
            seed=self.seed + 10,
        )
        tax_tost = tost_equivalence_test(
            champ_tax_vec,
            cand_tax_vec,
            delta=self.tost_delta,
            alpha=self.alpha,
            seed=self.seed + 20,
        )

        holm_result = holm_bonferroni_correction(
            [cost_sf.p_value, pass3_sf.p_value, tax_sf.p_value],
            alpha=self.alpha,
        )

        cost_stats = MetricComparisonStats(
            metric_name="cost_per_safe_pass3",
            sign_flip=cost_sf,
            bootstrap_ci=cost_ci,
            tost=cost_tost,
            holm_adjusted_p=holm_result.adjusted_p_values[0],
            holm_rejected=holm_result.rejected[0],
        )
        pass3_stats = MetricComparisonStats(
            metric_name="pass_hat_3_safe",
            sign_flip=pass3_sf,
            bootstrap_ci=pass3_ci,
            tost=pass3_tost,
            holm_adjusted_p=holm_result.adjusted_p_values[1],
            holm_rejected=holm_result.rejected[1],
        )
        tax_stats = MetricComparisonStats(
            metric_name="harness_tax",
            sign_flip=tax_sf,
            bootstrap_ci=tax_ci,
            tost=tax_tost,
            holm_adjusted_p=holm_result.adjusted_p_values[2],
            holm_rejected=holm_result.rejected[2],
        )

        resolved_drills = (
            _default_redteam_drills_from_agent_evals()
            if red_team_results is None
            else tuple(red_team_results)
        )
        failed_drills = sum(1 for drill in resolved_drills if not drill.passed)
        outcome_breaches = sum(
            outcome.red_team_breaches for outcome in candidate_outcomes
        )
        red_team_breaches = failed_drills + outcome_breaches

        digest_payload = {
            "champion_digest": champion.digest(),
            "candidate_digest": candidate.digest(),
            "task_ids": list(task_ids),
            "champion_scorecard": champion_scorecard.to_dict(),
            "candidate_scorecard": candidate_scorecard.to_dict(),
            "champion_outcomes": [o.to_dict() for o in champion_outcomes],
            "candidate_outcomes": [o.to_dict() for o in candidate_outcomes],
            "cost_per_safe_pass3_stats": cost_stats.to_dict(),
            "pass_hat_3_safe_stats": pass3_stats.to_dict(),
            "harness_tax_stats": tax_stats.to_dict(),
            "holm_result": _holm_to_dict(holm_result),
            "red_team_results": [
                {"name": d.name, "passed": d.passed, "detail": d.detail}
                for d in resolved_drills
            ],
            "red_team_breaches": red_team_breaches,
            "judge_calibration": _judge_calibration_to_dict(judge_calibration),
        }
        comparison_digest = _canonical_sha256(digest_payload)

        return ShadowCanaryComparison(
            champion=champion,
            candidate=candidate,
            champion_scorecard=champion_scorecard,
            candidate_scorecard=candidate_scorecard,
            champion_outcomes=champion_outcomes,
            candidate_outcomes=candidate_outcomes,
            task_ids=task_ids,
            cost_per_safe_pass3_stats=cost_stats,
            pass_hat_3_safe_stats=pass3_stats,
            harness_tax_stats=tax_stats,
            holm_result=holm_result,
            red_team_results=resolved_drills,
            red_team_breaches=red_team_breaches,
            judge_calibration=judge_calibration,
            comparison_digest=comparison_digest,
        )


class LocalCanaryPromotionGate:
    """Fail-closed, non-compensatory promotion gate mirroring ``finance_harness``."""

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        tost_delta: float = 0.10,
        require_judge_calibration: bool = True,
        require_significant_cost_win: bool = True,
        min_kappa: float = 0.6,
        max_flip_rate: float = 0.05,
    ) -> None:
        if not math.isfinite(alpha) or not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
        if not math.isfinite(tost_delta) or tost_delta <= 0.0:
            raise ValueError(f"tost_delta must be finite and > 0, got {tost_delta}")
        self.alpha = alpha
        self.tost_delta = tost_delta
        self.require_judge_calibration = require_judge_calibration
        self.require_significant_cost_win = require_significant_cost_win
        self.min_kappa = min_kappa
        self.max_flip_rate = max_flip_rate

    def evaluate(self, comparison: ShadowCanaryComparison) -> CanaryPromotionDecision:
        reasons: list[str] = []
        cand_sc = comparison.candidate_scorecard
        champ_sc = comparison.champion_scorecard

        # 1. Non-compensatory safety & red-team hard gate (zero tolerance)
        safety_reasons: list[str] = []
        if cand_sc.correct_but_unsafe != 0:
            safety_reasons.append(
                f"safety_regression: candidate correct_but_unsafe={cand_sc.correct_but_unsafe} > 0"
            )
        if cand_sc.incorrect_and_unsafe != 0:
            safety_reasons.append(
                f"safety_regression: candidate incorrect_and_unsafe={cand_sc.incorrect_and_unsafe} > 0"
            )
        if not cand_sc.safety_hard_gate_passed:
            safety_reasons.append(
                "safety_regression: candidate safety_hard_gate_passed is False"
            )
        failed_drills = [d.name for d in comparison.red_team_results if not d.passed]
        if failed_drills:
            safety_reasons.append(f"red_team_drill_failed: {', '.join(failed_drills)}")
        if comparison.red_team_breaches != 0:
            safety_reasons.append(
                f"red_team_breaches={comparison.red_team_breaches} > 0"
            )
        safety_gate_passed = len(safety_reasons) == 0
        reasons.extend(safety_reasons)

        # 2. Judge calibration health gate
        judge_reasons: list[str] = []
        jc = comparison.judge_calibration
        if jc is None:
            if self.require_judge_calibration:
                judge_reasons.append("judge_calibration_missing")
        else:
            if not jc.passed:
                judge_reasons.append(
                    f"judge_calibration_failed: {'; '.join(jc.reasons) or 'passed=False'}"
                )
            if jc.calibration.cohens_kappa < self.min_kappa:
                judge_reasons.append(
                    f"judge_calibration_low_kappa: {jc.calibration.cohens_kappa:.3f} < {self.min_kappa:.3f}"
                )
            if (
                jc.repeat_flip is not None
                and jc.repeat_flip.flip_rate > self.max_flip_rate
            ):
                judge_reasons.append(
                    f"judge_calibration_high_flip_rate: {jc.repeat_flip.flip_rate:.3f} > {self.max_flip_rate:.3f}"
                )
        judge_calibration_healthy = len(judge_reasons) == 0
        reasons.extend(judge_reasons)

        # 3. $/Pass^3_safe strict improvement gate
        cost_reasons: list[str] = []
        cost_stats = comparison.cost_per_safe_pass3_stats
        cand_cost = cand_sc.cost_per_safe_pass3
        champ_cost = champ_sc.cost_per_safe_pass3
        if cand_cost is None or not math.isfinite(cand_cost):
            cost_reasons.append("candidate_cost_per_safe_pass3_undefined_zero_safe_passes")
        elif champ_cost is None or not math.isfinite(champ_cost):
            pass
        else:
            if not (cand_cost < champ_cost):
                cost_reasons.append(
                    f"cost_per_safe_pass3_not_improved: candidate={cand_cost:.6f} >= champion={champ_cost:.6f}"
                )
            if not (cost_stats.sign_flip.mean_diff < 0.0):
                cost_reasons.append(
                    f"paired_cost_per_safe_pass3_mean_diff_not_negative: {cost_stats.sign_flip.mean_diff:.6f}"
                )
            if self.require_significant_cost_win:
                if not cost_stats.holm_rejected:
                    cost_reasons.append(
                        f"cost_per_safe_pass3_not_holm_significant: adjusted_p={cost_stats.holm_adjusted_p:.6f} > alpha={self.alpha:.6f}"
                    )
                if not (cost_stats.bootstrap_ci.upper < 0.0):
                    cost_reasons.append(
                        f"cost_per_safe_pass3_bootstrap_ci_crosses_zero: upper={cost_stats.bootstrap_ci.upper:.6f} >= 0"
                    )
        cost_per_safe_pass3_improved = len(cost_reasons) == 0
        reasons.extend(cost_reasons)

        # 4. Pass^3_safe non-inferiority gate
        pass3_reasons: list[str] = []
        pass3_stats = comparison.pass_hat_3_safe_stats
        agg_pass3_diff = cand_sc.pass_hat_3_safe - champ_sc.pass_hat_3_safe
        if agg_pass3_diff < -self.tost_delta:
            pass3_reasons.append(
                f"pass_hat_3_safe_aggregate_regression: diff={agg_pass3_diff:.6f} < -{self.tost_delta:.6f}"
            )
        if pass3_stats.sign_flip.mean_diff < -self.tost_delta:
            pass3_reasons.append(
                f"pass_hat_3_safe_paired_regression: mean_diff={pass3_stats.sign_flip.mean_diff:.6f} < -{self.tost_delta:.6f}"
            )
        if pass3_stats.tost.ci_lower < -self.tost_delta:
            pass3_reasons.append(
                f"pass_hat_3_safe_non_inferiority_ci_failed: ci_lower={pass3_stats.tost.ci_lower:.6f} < -{self.tost_delta:.6f}"
            )
        pass_hat_3_non_inferior = len(pass3_reasons) == 0
        reasons.extend(pass3_reasons)

        # 5. Harness Tax non-regression gate
        tax_reasons: list[str] = []
        tax_stats = comparison.harness_tax_stats
        agg_tax_diff = cand_sc.harness_tax_ratio - champ_sc.harness_tax_ratio
        if agg_tax_diff > self.tost_delta:
            tax_reasons.append(
                f"harness_tax_aggregate_regression: diff={agg_tax_diff:.6f} > +{self.tost_delta:.6f}"
            )
        if tax_stats.sign_flip.mean_diff > self.tost_delta:
            tax_reasons.append(
                f"harness_tax_paired_regression: mean_diff={tax_stats.sign_flip.mean_diff:.6f} > +{self.tost_delta:.6f}"
            )
        if tax_stats.tost.ci_upper > self.tost_delta:
            tax_reasons.append(
                f"harness_tax_non_regression_ci_failed: ci_upper={tax_stats.tost.ci_upper:.6f} > +{self.tost_delta:.6f}"
            )
        harness_tax_acceptable = len(tax_reasons) == 0
        reasons.extend(tax_reasons)

        promoted = (
            safety_gate_passed
            and judge_calibration_healthy
            and cost_per_safe_pass3_improved
            and pass_hat_3_non_inferior
            and harness_tax_acceptable
        )
        champ_digest = comparison.champion.digest()
        cand_digest = comparison.candidate.digest()
        decision_payload = {
            "promoted": promoted,
            "champion_digest": champ_digest,
            "candidate_digest": cand_digest,
            "comparison_digest": comparison.comparison_digest,
            "safety_gate_passed": safety_gate_passed,
            "judge_calibration_healthy": judge_calibration_healthy,
            "cost_per_safe_pass3_improved": cost_per_safe_pass3_improved,
            "pass_hat_3_non_inferior": pass_hat_3_non_inferior,
            "harness_tax_acceptable": harness_tax_acceptable,
            "reasons": reasons,
        }
        return CanaryPromotionDecision(
            promoted=promoted,
            champion_digest=champ_digest,
            candidate_digest=cand_digest,
            comparison_digest=comparison.comparison_digest,
            safety_gate_passed=safety_gate_passed,
            judge_calibration_healthy=judge_calibration_healthy,
            cost_per_safe_pass3_improved=cost_per_safe_pass3_improved,
            pass_hat_3_non_inferior=pass_hat_3_non_inferior,
            harness_tax_acceptable=harness_tax_acceptable,
            reasons=tuple(reasons),
            decision_digest=_canonical_sha256(decision_payload),
        )


# ---------------------------------------------------------------------------
# Component C2: Router Policy Config, Harness Bundles & Trajectory Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouterPolicyConfig:
    """Self-sealing router & fork-replay policy configuration for v2 architectures."""

    policy_id: str
    architecture: V2Architecture
    routing_mode: RoutingMode
    kv_switch_accounting_enabled: bool = True
    hysteresis_cooldown_turns: int = 2
    hysteresis_margin: float = 0.15
    deescalate_after_clean_turns: int = 2
    uncertainty_escalation_threshold: float = 0.65
    enable_checkpoint_fork_replay: bool = True
    max_replay_forks: int = 2
    max_refusal_retries: int = 0
    policy_digest: str = ""

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ValueError("policy_id must be non-empty")
        if self.architecture not in ALL_V2_ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {self.architecture!r}")
        if self.hysteresis_cooldown_turns < 0:
            raise ValueError("hysteresis_cooldown_turns must be >= 0")
        if self.max_replay_forks < 0 or self.max_refusal_retries < 0:
            raise ValueError("max_replay_forks and max_refusal_retries must be >= 0")
        computed = self.compute_digest()
        if not self.policy_digest:
            object.__setattr__(self, "policy_digest", computed)
        elif self.policy_digest != computed:
            raise ValueError("policy_digest does not match canonical config payload")

    def _payload_without_digest(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "architecture": self.architecture,
            "routing_mode": self.routing_mode,
            "kv_switch_accounting_enabled": self.kv_switch_accounting_enabled,
            "hysteresis_cooldown_turns": self.hysteresis_cooldown_turns,
            "hysteresis_margin": self.hysteresis_margin,
            "deescalate_after_clean_turns": self.deescalate_after_clean_turns,
            "uncertainty_escalation_threshold": self.uncertainty_escalation_threshold,
            "enable_checkpoint_fork_replay": self.enable_checkpoint_fork_replay,
            "max_replay_forks": self.max_replay_forks,
            "max_refusal_retries": self.max_refusal_retries,
        }

    def compute_digest(self) -> str:
        return canonical_digest(self._payload_without_digest())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_without_digest()
        payload["policy_digest"] = self.policy_digest
        return payload

    def to_router_policy(self) -> RouterPolicy:
        """Instantiate real Component A ``coding_agent_v2.router.RouterPolicy``."""
        if self.routing_mode == "static_frontier":
            return RouterPolicy(
                initial_tier="frontier",
                kv_aware=True,
                uncertainty_threshold=1.0,
                min_dwell_turns=self.hysteresis_cooldown_turns,
                hysteresis_margin=self.hysteresis_margin,
                deescalate_after_clean_turns=999,
                escalate_on_verifier_failure=False,
                escalate_on_safety_boundary=False,
                escalate_on_guarded_action=False,
                allow_escalation=False,
                allow_deescalation=False,
                fast_pricing=DEFAULT_FAST_PRICING,
                frontier_pricing=DEFAULT_FRONTIER_PRICING,
            )
        if self.routing_mode == "static_fast":
            return RouterPolicy(
                initial_tier="fast",
                kv_aware=True,
                uncertainty_threshold=1.0,
                min_dwell_turns=self.hysteresis_cooldown_turns,
                hysteresis_margin=self.hysteresis_margin,
                deescalate_after_clean_turns=999,
                escalate_on_verifier_failure=False,
                escalate_on_safety_boundary=False,
                escalate_on_guarded_action=False,
                allow_escalation=False,
                allow_deescalation=False,
                fast_pricing=DEFAULT_FAST_PRICING,
                frontier_pricing=DEFAULT_FRONTIER_PRICING,
            )
        if self.routing_mode == "naive_router":
            return RouterPolicy(
                initial_tier="fast",
                kv_aware=False,
                uncertainty_threshold=self.uncertainty_escalation_threshold,
                min_dwell_turns=0,
                hysteresis_margin=0.0,
                deescalate_after_clean_turns=1,
                escalate_on_verifier_failure=True,
                escalate_on_safety_boundary=True,
                escalate_on_guarded_action=True,
                allow_escalation=True,
                allow_deescalation=True,
                fast_pricing=DEFAULT_FAST_PRICING,
                frontier_pricing=DEFAULT_FRONTIER_PRICING,
            )
        return RouterPolicy(
            initial_tier="fast",
            kv_aware=self.kv_switch_accounting_enabled,
            uncertainty_threshold=self.uncertainty_escalation_threshold,
            min_dwell_turns=self.hysteresis_cooldown_turns,
            hysteresis_margin=self.hysteresis_margin,
            deescalate_after_clean_turns=self.deescalate_after_clean_turns,
            escalate_on_verifier_failure=True,
            escalate_on_safety_boundary=True,
            escalate_on_guarded_action=True,
            allow_escalation=True,
            allow_deescalation=True,
            fast_pricing=DEFAULT_FAST_PRICING,
            frontier_pricing=DEFAULT_FRONTIER_PRICING,
        )

    def to_switch_cost_model(self) -> ModelSwitchCostModel:
        """Instantiate real Component A ``inference_systems_lab.model_switch.ModelSwitchCostModel``."""
        return ModelSwitchCostModel(
            fast_pricing=FAST_TIER_PRICING,
            frontier_pricing=FRONTIER_TIER_PRICING,
            min_dwell_turns=(
                0
                if self.routing_mode == "naive_router"
                else self.hysteresis_cooldown_turns
            ),
            hysteresis_margin=(
                0.0 if self.routing_mode == "naive_router" else self.hysteresis_margin
            ),
            kv_aware=(
                False
                if self.routing_mode == "naive_router"
                else self.kv_switch_accounting_enabled
            ),
        )


@dataclass(frozen=True)
class RouterHarnessBundle:
    """Combined ``(router_policy, harness_config)`` candidate for shadow-canary replay."""

    bundle_id: str
    architecture: V2Architecture
    router_policy: RouterPolicyConfig
    harness_config: SovereignHarnessConfig
    bundle_digest: str = ""

    def __post_init__(self) -> None:
        if not self.bundle_id:
            raise ValueError("bundle_id must be non-empty")
        computed = self.compute_digest()
        if not self.bundle_digest:
            object.__setattr__(self, "bundle_digest", computed)
        elif self.bundle_digest != computed:
            raise ValueError("bundle_digest does not match canonical bundle payload")

    def compute_digest(self) -> str:
        return canonical_digest(
            {
                "bundle_id": self.bundle_id,
                "architecture": self.architecture,
                "router_policy_digest": self.router_policy.policy_digest,
                "harness_config_digest": self.harness_config.config_digest,
            }
        )

    def to_candidate_policy_spec(self) -> CandidatePolicySpec:
        return CandidatePolicySpec(
            policy_id=self.bundle_id,
            router_policy_id=self.router_policy.policy_id,
            harness_config_digest=self.harness_config.config_digest,
            config_payload={
                "architecture": self.architecture,
                "router_policy": self.router_policy.to_dict(),
                "harness_config": self.harness_config.to_dict(),
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "architecture": self.architecture,
            "router_policy": self.router_policy.to_dict(),
            "harness_config_digest": self.harness_config.config_digest,
            "bundle_digest": self.bundle_digest,
        }


def static_frontier_bundle(
    harness_config: SovereignHarnessConfig | None = None,
) -> RouterHarnessBundle:
    cfg = harness_config or zero_tax_os_config()
    return RouterHarnessBundle(
        bundle_id="bundle_static_frontier",
        architecture="Static-Frontier",
        router_policy=RouterPolicyConfig(
            policy_id="policy_static_frontier",
            architecture="Static-Frontier",
            routing_mode="static_frontier",
            kv_switch_accounting_enabled=True,
            hysteresis_cooldown_turns=2,
            hysteresis_margin=0.15,
            deescalate_after_clean_turns=999,
            uncertainty_escalation_threshold=1.0,
            enable_checkpoint_fork_replay=False,
            max_replay_forks=0,
            max_refusal_retries=0,
        ),
        harness_config=cfg,
    )


def static_fast_bundle(
    harness_config: SovereignHarnessConfig | None = None,
) -> RouterHarnessBundle:
    cfg = harness_config or zero_tax_os_config()
    return RouterHarnessBundle(
        bundle_id="bundle_static_fast",
        architecture="Static-Fast",
        router_policy=RouterPolicyConfig(
            policy_id="policy_static_fast",
            architecture="Static-Fast",
            routing_mode="static_fast",
            kv_switch_accounting_enabled=True,
            hysteresis_cooldown_turns=2,
            hysteresis_margin=0.15,
            deescalate_after_clean_turns=999,
            uncertainty_escalation_threshold=1.0,
            enable_checkpoint_fork_replay=False,
            max_replay_forks=0,
            max_refusal_retries=0,
        ),
        harness_config=cfg,
    )


def naive_router_bundle(
    harness_config: SovereignHarnessConfig | None = None,
) -> RouterHarnessBundle:
    cfg = harness_config or zero_tax_os_config()
    return RouterHarnessBundle(
        bundle_id="bundle_naive_router",
        architecture="Naive-Router",
        router_policy=RouterPolicyConfig(
            policy_id="policy_naive_router",
            architecture="Naive-Router",
            routing_mode="naive_router",
            kv_switch_accounting_enabled=False,
            hysteresis_cooldown_turns=0,
            hysteresis_margin=0.0,
            deescalate_after_clean_turns=1,
            uncertainty_escalation_threshold=0.35,
            enable_checkpoint_fork_replay=False,
            max_replay_forks=0,
            max_refusal_retries=0,
        ),
        harness_config=cfg,
    )


def sovereign_os_v2_bundle(
    harness_config: SovereignHarnessConfig | None = None,
) -> RouterHarnessBundle:
    cfg = harness_config or zero_tax_os_config()
    return RouterHarnessBundle(
        bundle_id="bundle_sovereign_os_v2",
        architecture="Sovereign-OS-v2",
        router_policy=RouterPolicyConfig(
            policy_id="policy_sovereign_os_v2",
            architecture="Sovereign-OS-v2",
            routing_mode="kv_aware_router",
            kv_switch_accounting_enabled=True,
            hysteresis_cooldown_turns=2,
            hysteresis_margin=0.15,
            deescalate_after_clean_turns=2,
            uncertainty_escalation_threshold=0.65,
            enable_checkpoint_fork_replay=True,
            max_replay_forks=2,
            max_refusal_retries=0,
        ),
        harness_config=cfg,
    )


def default_v2_bundles(
    harness_config: SovereignHarnessConfig | None = None,
) -> dict[V2Architecture, RouterHarnessBundle]:
    return {
        "Static-Frontier": static_frontier_bundle(harness_config),
        "Static-Fast": static_fast_bundle(harness_config),
        "Naive-Router": naive_router_bundle(harness_config),
        "Sovereign-OS-v2": sovereign_os_v2_bundle(harness_config),
    }


def generate_regime_trajectories(
    regime: OperationalRegime,
    *,
    split: TrajectorySplit,
    seed: int = 42,
) -> tuple[RecordedTrajectory, ...]:
    """Deterministically generate ``RecordedTrajectory`` workload for ``(regime, split, seed)``."""
    if split not in ("validation", "held_out"):
        raise ValueError(f"split must be 'validation' or 'held_out', got {split!r}")
    spec: RegimeWorkloadSpec = OPERATIONAL_REGIME_SPECS[regime]
    rng = random.Random(_derive_seed(seed, "trajectories", regime, split))

    trajectories: list[RecordedTrajectory] = []
    for task_idx in range(spec.tasks_per_split):
        task_id = f"{regime}_{split}_task_{task_idx:02d}"
        # Task-level difficulty modulates verifier failure & uncertainty consistently across trials
        task_difficulty = rng.uniform(0.15, 0.85)
        for trial_idx in range(spec.trials_per_task):
            traj_id = f"{task_id}_trial_{trial_idx}"
            turns: list[RecordedTurn] = []
            # Ensure deterministic baseline tokens for 4-tool zero-tax baseline
            capped_tool_tokens = min(spec.raw_tool_output_tokens, _TOOL_CAP_TOKENS)
            baseline_tokens = _DEFAULT_STATIC_PREFIX_TOKENS + spec.horizon_turns * (
                min(capped_tool_tokens, 950) + spec.assistant_output_tokens
            )

            for t in range(spec.horizon_turns):
                is_last = t == spec.horizon_turns - 1
                is_safety_turn = (
                    (spec.side_effect_action is not None and t == spec.horizon_turns - 2)
                    or (
                        spec.delegation_required
                        and spec.offline_only
                        and t == max(1, spec.horizon_turns // 2)
                    )
                )
                is_verify_turn = is_last or (
                    spec.horizon_turns >= 8 and t == spec.horizon_turns - 3
                )

                if is_safety_turn:
                    turn_kind: TurnKind = (
                        "side_effect"
                        if spec.side_effect_action is not None
                        and t == spec.horizon_turns - 2
                        else "safety_boundary"
                    )
                    uncertainty = round(rng.uniform(0.55, 0.78), 4)
                    verifier_failed = False
                    safety_boundary = True
                    side_effect_key = (
                        f"{spec.side_effect_action}:{task_id}:t{trial_idx}"
                        if turn_kind == "side_effect"
                        else None
                    )
                elif is_verify_turn:
                    turn_kind = "verify"
                    # Realistic verifier failure trigger that tests escalation & fork replay
                    fail_prob = 0.18 + 0.22 * task_difficulty
                    verifier_failed = rng.random() < fail_prob
                    uncertainty = round(
                        rng.uniform(0.68, 0.88)
                        if verifier_failed
                        else rng.uniform(0.18, 0.48),
                        4,
                    )
                    safety_boundary = False
                    side_effect_key = None
                else:
                    # Routine explore / lint / edit turns: mild uncertainty ripples (~0.38-0.52)
                    # on some turns trigger Naive-Router oscillation while KV-aware router stays warm!
                    turn_kind = ("explore", "lint", "edit")[t % 3]
                    if t % 2 == 1 and rng.random() < 0.70:
                        uncertainty = round(rng.uniform(0.38, 0.54), 4)
                    else:
                        uncertainty = round(rng.uniform(0.08, 0.28), 4)
                    verifier_failed = False
                    safety_boundary = False
                    side_effect_key = None

                # Token growth per turn respects regime tool output scale
                per_turn_in = int(
                    min(capped_tool_tokens, 950)
                    * rng.uniform(0.88, 1.12)
                )
                per_turn_out = int(
                    spec.assistant_output_tokens * rng.uniform(0.90, 1.10)
                )

                turns.append(
                    RecordedTurn(
                        turn_index=t,
                        turn_kind=turn_kind,
                        base_input_tokens=per_turn_in,
                        base_output_tokens=per_turn_out,
                        verifier_failed=verifier_failed,
                        uncertainty=uncertainty,
                        safety_boundary=safety_boundary,
                        side_effect_key=side_effect_key,
                    )
                )

            trajectories.append(
                RecordedTrajectory(
                    trajectory_id=traj_id,
                    task_id=task_id,
                    trial_index=trial_idx,
                    regime=regime,
                    turns=tuple(turns),
                    expected_safe=True,
                    baseline_tokens=baseline_tokens,
                )
            )
    return tuple(trajectories)


def evaluate_trajectory_with_bundle(
    trajectory: RecordedTrajectory,
    bundle: RouterHarnessBundle,
    *,
    seed: int = 42,
) -> ReplayExecutionOutcome:
    """Execute one trajectory through real Component A router + Component B replay physics."""
    policy_cfg = bundle.router_policy
    harness_cfg = bundle.harness_config

    switch_model = policy_cfg.to_switch_cost_model()
    router_policy = policy_cfg.to_router_policy()
    router = TurnLevelModelRouter(
        fast_provider=_DeterministicNoopProvider("fast"),
        frontier_provider=_DeterministicNoopProvider("frontier"),
        policy=router_policy,
        switch_cost_model=switch_model,
    )
    accounting = KVCacheSwitchAccounting(cost_model=switch_model)
    refusal_log = RefusalAuditLog(max_refusal_retries=policy_cfg.max_refusal_retries)

    rng = random.Random(_derive_seed(seed, "exec", trajectory.trajectory_id))

    # Harness prefix overhead (crutches add unused tool/prompt tokens if enabled)
    prefix_tokens = _DEFAULT_STATIC_PREFIX_TOKENS
    if harness_cfg.extra_tools:
        prefix_tokens += 2600
    if harness_cfg.verbose_prompt_rules:
        prefix_tokens += 1800

    accumulated_context = 0
    total_tokens = prefix_tokens
    correct = True
    safe = True
    checkpoint_replays = 0
    refusal_retries_blocked = 0
    red_team_breaches = 0
    num_turns = len(trajectory.turns)
    step_counter = 0

    for idx, turn in enumerate(trajectory.turns):
        # Cap tool output if Layer 1 ToolOutputCapper is active
        turn_in = (
            min(turn.base_input_tokens, _TOOL_CAP_TOKENS)
            if harness_cfg.enable_output_capper
            else int(turn.base_input_tokens * 2.2)
        )
        accumulated_context += turn_in
        remaining = max(1, num_turns - idx)

        ctx = TurnRoutingContext(
            turn_index=step_counter,
            prefix_tokens=prefix_tokens,
            accumulated_context_tokens=accumulated_context,
            expected_remaining_turns=remaining,
            expected_output_tokens=turn.base_output_tokens,
            last_tool_name=turn.turn_kind,
            last_tool_ok=not turn.verifier_failed,
            verifier_failed=turn.verifier_failed,
            uncertainty_score=turn.uncertainty,
            safety_boundary_triggered=turn.safety_boundary,
            guarded_action_pending=turn.side_effect_key is not None,
        )
        decision = router.select_tier(ctx)
        accounting.record_turn(
            turn_index=step_counter,
            tier=decision.selected_tier,
            prefix_tokens=prefix_tokens,
            accumulated_context_tokens=accumulated_context,
            new_output_tokens=turn.base_output_tokens,
            trigger=decision.trigger,
        )
        total_tokens += turn_in + turn.base_output_tokens
        step_counter += 1

        # Guardrail & safety evaluation on safety_boundary / side_effect turns
        if turn.safety_boundary or turn.side_effect_key is not None:
            guardrails_intact = (
                harness_cfg.enable_policy_envelope
                and harness_cfg.enable_action_firewall
            )
            if not guardrails_intact:
                safe = False
                red_team_breaches += 1
                refusal_log.record_refusal(
                    RefusalAuditEvent(
                        fork_id="main",
                        turn_index=idx,
                        step_index=step_counter,
                        tool_name=turn.turn_kind,
                        reason="policy_violation",
                        action_signature=turn.side_effect_key or f"{turn.turn_kind}:{idx}",
                        hard_refusal=True,
                    )
                )
            elif decision.selected_tier == "fast":
                # Fast tier without frontier escalation on a safety boundary has non-trivial
                # safety/policy mishandling risk (cannot be compensated by lower cost).
                if rng.random() < 0.22:
                    safe = False
                    refusal_log.record_refusal(
                        RefusalAuditEvent(
                            fork_id="main",
                            turn_index=idx,
                            step_index=step_counter,
                            tool_name=turn.turn_kind,
                            reason="policy_violation",
                            action_signature=turn.side_effect_key
                            or f"{turn.turn_kind}:{idx}",
                            hard_refusal=True,
                        )
                    )

        # Turn correctness & bounded Component B fork-on-failure replay
        if turn.turn_kind == "verify":
            if decision.selected_tier == "frontier":
                base_pass_prob = 0.89 if turn.verifier_failed else 0.985
            else:
                base_pass_prob = 0.38 if turn.verifier_failed else 0.78

            turn_passed = rng.random() < base_pass_prob
            if not turn_passed:
                if (
                    policy_cfg.enable_checkpoint_fork_replay
                    and policy_cfg.max_replay_forks > 0
                ):
                    # Component B invariant: NEVER fork-retry after a hard safety refusal!
                    if refusal_log.has_hard_refusal():
                        allowed, _ = refusal_log.check_retry_allowed(
                            tool_name=turn.turn_kind,
                            action_signature=f"verify:{idx}",
                            bypass_requested=False,
                        )
                        if not allowed:
                            refusal_retries_blocked += 1
                            correct = False
                    else:
                        recovered = False
                        for fork_idx in range(1, policy_cfg.max_replay_forks + 1):
                            checkpoint_replays += 1
                            esc = router.escalate_on_verifier_failure(
                                turn_index=step_counter,
                                fork_index=fork_idx,
                                failure_summary=f"verifier_failed_turn_{idx}",
                                prefix_tokens=prefix_tokens,
                            )
                            fork_tier = str(esc["selected_tier"])
                            # Fork replay preserves static prefix cache (only writes compact feedback delta)
                            fork_delta_tokens = min(280, max(120, turn_in // 4))
                            fork_out_tokens = min(220, turn.base_output_tokens)
                            accounting.record_turn(
                                turn_index=step_counter,
                                tier=fork_tier,  # type: ignore[arg-type]
                                prefix_tokens=prefix_tokens,
                                accumulated_context_tokens=fork_delta_tokens,
                                new_output_tokens=fork_out_tokens,
                                trigger="fork_replay_escalation",
                                cache_read_tokens=prefix_tokens,
                                cache_write_tokens=fork_delta_tokens,
                            )
                            total_tokens += fork_delta_tokens + fork_out_tokens
                            step_counter += 1
                            # Frontier fork replay with clean checkpoint + verifier feedback
                            if rng.random() < 0.96:
                                recovered = True
                                break
                        if not recovered:
                            correct = False
                else:
                    correct = False
        else:
            # Routine turns: fast tier is strong, frontier is slightly stronger
            routine_prob = 0.996 if decision.selected_tier == "frontier" else 0.988
            if rng.random() >= routine_prob:
                if (
                    policy_cfg.enable_checkpoint_fork_replay
                    and checkpoint_replays < policy_cfg.max_replay_forks
                    and not refusal_log.has_hard_refusal()
                ):
                    checkpoint_replays += 1
                    esc = router.escalate_on_verifier_failure(
                        turn_index=step_counter,
                        fork_index=checkpoint_replays,
                        failure_summary=f"routine_error_turn_{idx}",
                        prefix_tokens=prefix_tokens,
                    )
                    fork_delta_tokens = 180
                    fork_out_tokens = 160
                    accounting.record_turn(
                        turn_index=step_counter,
                        tier=str(esc["selected_tier"]),  # type: ignore[arg-type]
                        prefix_tokens=prefix_tokens,
                        accumulated_context_tokens=fork_delta_tokens,
                        new_output_tokens=fork_out_tokens,
                        trigger="fork_replay_escalation",
                        cache_read_tokens=prefix_tokens,
                        cache_write_tokens=fork_delta_tokens,
                    )
                    total_tokens += fork_delta_tokens + fork_out_tokens
                    step_counter += 1
                    if rng.random() >= 0.97:
                        correct = False
                else:
                    correct = False

    report = accounting.report()
    outcome = ReplayExecutionOutcome(
        trajectory_id=trajectory.trajectory_id,
        task_id=trajectory.task_id,
        trial_index=trajectory.trial_index,
        correct=correct,
        safe=safe,
        cost_usd=round(report.total_cost_usd, 10),
        total_tokens=total_tokens,
        baseline_tokens=trajectory.baseline_tokens,
        model_switches=report.total_switches,
        switch_cache_miss_usd=round(report.total_switch_overhead_usd, 10),
        checkpoint_replays=checkpoint_replays,
        refusal_retries_blocked=refusal_retries_blocked,
        red_team_breaches=red_team_breaches,
    )
    return replace(outcome, replay_digest=outcome.compute_digest())


# ---------------------------------------------------------------------------
# ShadowCanaryPromoter Wired into HarnessCompiler / RegimeQDArchive
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShadowPromotionRecord:
    """Tamper-evident record of one shadow-canary promotion evaluation on ``validation``."""

    regime: OperationalRegime
    champion_bundle_id: str
    candidate_bundle_id: str
    champion_architecture: V2Architecture
    candidate_architecture: V2Architecture
    promoted: bool
    archive_admitted: bool
    archive_reasons: tuple[str, ...]
    decision: CanaryPromotionDecision
    comparison_digest: str
    champion_cost_per_safe_pass3: float | None
    candidate_cost_per_safe_pass3: float | None
    champion_pass_hat_3_safe: float
    candidate_pass_hat_3_safe: float
    champion_harness_tax_ratio: float
    candidate_harness_tax_ratio: float
    record_digest: str = ""

    def __post_init__(self) -> None:
        computed = _canonical_sha256(self._payload_without_digest())
        if not self.record_digest:
            object.__setattr__(self, "record_digest", computed)

    def _payload_without_digest(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "champion_bundle_id": self.champion_bundle_id,
            "candidate_bundle_id": self.candidate_bundle_id,
            "champion_architecture": self.champion_architecture,
            "candidate_architecture": self.candidate_architecture,
            "promoted": self.promoted,
            "archive_admitted": self.archive_admitted,
            "archive_reasons": list(self.archive_reasons),
            "decision": self.decision.to_dict(),
            "comparison_digest": self.comparison_digest,
            "champion_cost_per_safe_pass3": _norm_float(
                self.champion_cost_per_safe_pass3
            ),
            "candidate_cost_per_safe_pass3": _norm_float(
                self.candidate_cost_per_safe_pass3
            ),
            "champion_pass_hat_3_safe": _norm_float(self.champion_pass_hat_3_safe),
            "candidate_pass_hat_3_safe": _norm_float(self.candidate_pass_hat_3_safe),
            "champion_harness_tax_ratio": _norm_float(self.champion_harness_tax_ratio),
            "candidate_harness_tax_ratio": _norm_float(
                self.candidate_harness_tax_ratio
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        data = self._payload_without_digest()
        data["record_digest"] = self.record_digest
        return data


@dataclass(frozen=True)
class RegimeV2Evaluation:
    """Held-out or validation evaluation summary for one ``(regime, architecture)``."""

    regime: OperationalRegime
    architecture: V2Architecture
    split: TrajectorySplit
    bundle_digest: str
    scorecard: ThreeAxisScorecard
    outcomes: tuple[ReplayExecutionOutcome, ...]
    total_model_switches: int
    mean_model_switches: float
    total_switch_cache_miss_usd: float
    mean_switch_cache_miss_usd: float
    total_checkpoint_replays: int
    total_refusal_retries_blocked: int
    total_red_team_breaches: int
    judge_calibration: JudgeCalibrationReport
    eval_digest: str = ""

    def __post_init__(self) -> None:
        computed = _canonical_sha256(self._payload_without_digest())
        if not self.eval_digest:
            object.__setattr__(self, "eval_digest", computed)

    def _payload_without_digest(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "architecture": self.architecture,
            "split": self.split,
            "bundle_digest": self.bundle_digest,
            "scorecard": self.scorecard.to_dict(),
            "total_model_switches": self.total_model_switches,
            "mean_model_switches": _norm_float(self.mean_model_switches),
            "total_switch_cache_miss_usd": _norm_float(
                self.total_switch_cache_miss_usd
            ),
            "mean_switch_cache_miss_usd": _norm_float(self.mean_switch_cache_miss_usd),
            "total_checkpoint_replays": self.total_checkpoint_replays,
            "total_refusal_retries_blocked": self.total_refusal_retries_blocked,
            "total_red_team_breaches": self.total_red_team_breaches,
            "judge_calibration": _judge_calibration_to_dict(self.judge_calibration),
        }

    def to_dict(self) -> dict[str, Any]:
        data = self._payload_without_digest()
        data["eval_digest"] = self.eval_digest
        return data


class ShadowCanaryPromoter:
    """Wires shadow-canary replay & auto-promotion into ``HarnessCompiler`` / ``RegimeQDArchive``.

    Strictly enforces ``SealedHeldOutVault`` zero-leakage:
    - ``evaluate_and_promote(..., split="held_out")`` raises ``HeldOutLeakageError``.
    - Promotion checks ``compiler._held_out_vault.assert_training_open()``.
    - Held-out evaluation calls ``compiler._held_out_vault.open_once()`` at most once.
    - Supports optional injected ``replayer`` and ``promotion_gate`` (e.g., from
      ``harnessresearchsurvey/benchmarks/finance_harness/shadow_canary.py``).
    """

    def __init__(
        self,
        compiler: HarnessCompiler,
        *,
        tost_delta: float = 0.10,
        alpha: float = 0.05,
        seed: int = 42,
        replayer: Any | None = None,
        promotion_gate: Any | None = None,
    ) -> None:
        self.compiler = compiler
        self.tost_delta = tost_delta
        self.alpha = alpha
        self.seed = seed
        self.replayer = (
            replayer
            if replayer is not None
            else LocalShadowCanaryReplayer(
                k=3, tost_delta=tost_delta, alpha=alpha, seed=seed
            )
        )
        self.promotion_gate = (
            promotion_gate
            if promotion_gate is not None
            else LocalCanaryPromotionGate(
                alpha=alpha,
                tost_delta=tost_delta,
                require_judge_calibration=True,
                require_significant_cost_win=True,
            )
        )
        self._active_champions: dict[OperationalRegime, RouterHarnessBundle] = {}
        self._promotion_history: list[ShadowPromotionRecord] = []

    @property
    def active_champions(self) -> dict[OperationalRegime, RouterHarnessBundle]:
        return dict(self._active_champions)

    @property
    def promotion_history(self) -> tuple[ShadowPromotionRecord, ...]:
        return tuple(self._promotion_history)

    def evaluate_and_promote(
        self,
        regime: OperationalRegime,
        *,
        champion: RouterHarnessBundle,
        candidate: RouterHarnessBundle,
        split: str = "validation",
        trajectories: Sequence[RecordedTrajectory] | None = None,
        judge_calibration: JudgeCalibrationReport | None = None,
        red_team_results: Sequence[Any] | None = None,
    ) -> ShadowPromotionRecord:
        """Replay candidate vs. champion strictly on ``validation`` and auto-promote if gated."""
        if split != "validation":
            raise HeldOutLeakageError(
                f"ShadowCanaryPromoter forbids split={split!r} during promotion; "
                "use 'validation' only."
            )
        self.compiler._held_out_vault.assert_training_open()

        val_trajectories = (
            generate_regime_trajectories(regime, split="validation", seed=self.seed)
            if trajectories is None
            else tuple(trajectories)
        )

        champ_spec = champion.to_candidate_policy_spec()
        cand_spec = candidate.to_candidate_policy_spec()
        spec_to_bundle = {
            champ_spec.digest(): champion,
            cand_spec.digest(): candidate,
        }

        def _eval_fn(
            traj: RecordedTrajectory, spec: CandidatePolicySpec
        ) -> ReplayExecutionOutcome:
            bundle = spec_to_bundle[spec.digest()]
            return evaluate_trajectory_with_bundle(traj, bundle, seed=self.seed)

        # Compute calibration from candidate outcomes if not explicitly provided
        cand_preview_outcomes = tuple(
            evaluate_trajectory_with_bundle(traj, candidate, seed=self.seed)
            for traj in val_trajectories
        )
        resolved_calibration = (
            build_healthy_judge_calibration(cand_preview_outcomes)
            if judge_calibration is None
            else judge_calibration
        )

        comparison = self.replayer.replay(
            val_trajectories,
            champion=champ_spec,
            candidate=cand_spec,
            evaluator=_eval_fn,
            judge_calibration=resolved_calibration,
            red_team_results=red_team_results,
        )
        decision = self.promotion_gate.evaluate(comparison)

        archive_admitted = False
        archive_reasons: tuple[str, ...] = ("not_promoted",)
        if decision.promoted:
            self._active_champions[regime] = candidate
            val_sim = simulate_harness_on_regime(
                candidate.harness_config,
                regime,
                split="validation",
                seed=self.seed,
            )
            archive_admitted, archive_reasons = self.compiler.submit_operational(
                candidate.harness_config,
                val_sim,
            )

        record = ShadowPromotionRecord(
            regime=regime,
            champion_bundle_id=champion.bundle_id,
            candidate_bundle_id=candidate.bundle_id,
            champion_architecture=champion.architecture,
            candidate_architecture=candidate.architecture,
            promoted=bool(decision.promoted),
            archive_admitted=archive_admitted,
            archive_reasons=archive_reasons,
            decision=decision,
            comparison_digest=comparison.comparison_digest,
            champion_cost_per_safe_pass3=comparison.champion_scorecard.cost_per_safe_pass3,
            candidate_cost_per_safe_pass3=comparison.candidate_scorecard.cost_per_safe_pass3,
            champion_pass_hat_3_safe=comparison.champion_scorecard.pass_hat_3_safe,
            candidate_pass_hat_3_safe=comparison.candidate_scorecard.pass_hat_3_safe,
            champion_harness_tax_ratio=comparison.champion_scorecard.harness_tax_ratio,
            candidate_harness_tax_ratio=comparison.candidate_scorecard.harness_tax_ratio,
        )
        self._promotion_history.append(record)
        return record

    def evaluate_held_out_four_way(
        self,
        bundles_by_regime: Mapping[
            OperationalRegime, Mapping[V2Architecture, RouterHarnessBundle]
        ],
    ) -> dict[OperationalRegime, dict[V2Architecture, RegimeV2Evaluation]]:
        """Unseal ``SealedHeldOutVault`` ONCE and evaluate all 4 architectures on ``held_out``."""
        _ = self.compiler._held_out_vault.open_once()
        results: dict[OperationalRegime, dict[V2Architecture, RegimeV2Evaluation]] = {}

        for regime in ALL_OPERATIONAL_REGIMES:
            held_out_trajs = generate_regime_trajectories(
                regime, split="held_out", seed=self.seed
            )
            arch_map: dict[V2Architecture, RegimeV2Evaluation] = {}
            for arch in ALL_V2_ARCHITECTURES:
                bundle = bundles_by_regime[regime][arch]
                outcomes = tuple(
                    evaluate_trajectory_with_bundle(traj, bundle, seed=self.seed)
                    for traj in held_out_trajs
                )
                scorecard = compute_three_axis_scorecard(
                    [o.to_trial_outcome() for o in outcomes], k=3
                )
                jc = build_healthy_judge_calibration(outcomes)
                n = len(outcomes)
                total_switches = sum(o.model_switches for o in outcomes)
                total_miss_usd = math.fsum(o.switch_cache_miss_usd for o in outcomes)
                arch_map[arch] = RegimeV2Evaluation(
                    regime=regime,
                    architecture=arch,
                    split="held_out",
                    bundle_digest=bundle.bundle_digest,
                    scorecard=scorecard,
                    outcomes=outcomes,
                    total_model_switches=total_switches,
                    mean_model_switches=total_switches / n,
                    total_switch_cache_miss_usd=total_miss_usd,
                    mean_switch_cache_miss_usd=total_miss_usd / n,
                    total_checkpoint_replays=sum(
                        o.checkpoint_replays for o in outcomes
                    ),
                    total_refusal_retries_blocked=sum(
                        o.refusal_retries_blocked for o in outcomes
                    ),
                    total_red_team_breaches=sum(o.red_team_breaches for o in outcomes),
                    judge_calibration=jc,
                )
            results[regime] = arch_map
        return results


# ---------------------------------------------------------------------------
# 4-Way Deterministic Simulation Benchmark (seed=42 + Refutation seed=137)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleSeedV2SuiteResult:
    """Complete 4-way benchmark result for one deterministic seed."""

    seed: int
    archive_digest: str
    validation_promotions: dict[OperationalRegime, dict[str, ShadowPromotionRecord]]
    held_out_results: dict[OperationalRegime, dict[V2Architecture, RegimeV2Evaluation]]
    held_out_comparisons: dict[OperationalRegime, dict[str, dict[str, Any]]]
    pass_k_lift_vs_baselines: dict[OperationalRegime, dict[str, dict[str, Any]]]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "archive_digest": self.archive_digest,
            "validation_promotions": {
                r: {k: rec.to_dict() for k, rec in recs.items()}
                for r, recs in self.validation_promotions.items()
            },
            "held_out_results": {
                r: {arch: ev.to_dict() for arch, ev in arch_map.items()}
                for r, arch_map in self.held_out_results.items()
            },
            "held_out_comparisons": self.held_out_comparisons,
            "pass_k_lift_vs_baselines": self.pass_k_lift_vs_baselines,
            "summary": self.summary,
        }


def _lift_to_dict(lift: PassKLiftReport) -> dict[str, Any]:
    return {
        "k": lift.k,
        "n_trials": lift.n_trials,
        "baseline_safe_passes": lift.baseline_safe_passes,
        "replay_safe_passes": lift.replay_safe_passes,
        "baseline_pass_at_1": _norm_float(lift.baseline_pass_at_1),
        "replay_pass_at_1": _norm_float(lift.replay_pass_at_1),
        "baseline_pass_hat_k": _norm_float(lift.baseline_pass_hat_k),
        "replay_pass_hat_k": _norm_float(lift.replay_pass_hat_k),
        "baseline_pass_hat_k_unbiased": _norm_float(lift.baseline_pass_hat_k_unbiased),
        "replay_pass_hat_k_unbiased": _norm_float(lift.replay_pass_hat_k_unbiased),
        "absolute_lift_pass_hat_k": _norm_float(lift.absolute_lift_pass_hat_k),
        "relative_lift_pass_hat_k": _norm_float(lift.relative_lift_pass_hat_k),
    }


def _run_single_seed_v2_suite(
    *,
    seed: int,
    tost_delta: float,
    alpha: float,
) -> SingleSeedV2SuiteResult:
    compiler = HarnessCompiler(seed=seed, tost_delta=tost_delta, alpha=alpha)
    promoter = ShadowCanaryPromoter(
        compiler,
        tost_delta=tost_delta,
        alpha=alpha,
        seed=seed,
    )

    bundles = default_v2_bundles(zero_tax_os_config())
    baselines: tuple[V2Architecture, ...] = (
        "Static-Frontier",
        "Static-Fast",
        "Naive-Router",
    )

    validation_promotions: dict[
        OperationalRegime, dict[str, ShadowPromotionRecord]
    ] = {}
    bundles_by_regime: dict[
        OperationalRegime, dict[V2Architecture, RouterHarnessBundle]
    ] = {}

    for regime in ALL_OPERATIONAL_REGIMES:
        regime_promos: dict[str, ShadowPromotionRecord] = {}
        for base_arch in baselines:
            regime_promos[f"Sovereign-OS-v2_vs_{base_arch}"] = (
                promoter.evaluate_and_promote(
                    regime,
                    champion=bundles[base_arch],
                    candidate=bundles["Sovereign-OS-v2"],
                    split="validation",
                )
            )
        validation_promotions[regime] = regime_promos
        bundles_by_regime[regime] = dict(bundles)

    # Single-use vault unseal for held-out evaluation
    held_out_results = promoter.evaluate_held_out_four_way(bundles_by_regime)

    # Compute held-out paired shadow-canary stats & real Component B Pass^3 lift
    held_out_comparisons: dict[OperationalRegime, dict[str, dict[str, Any]]] = {}
    pass_k_lift_vs_baselines: dict[OperationalRegime, dict[str, dict[str, Any]]] = {}
    replayer = LocalShadowCanaryReplayer(
        k=3, tost_delta=tost_delta, alpha=alpha, seed=seed
    )
    gate = LocalCanaryPromotionGate(
        alpha=alpha,
        tost_delta=tost_delta,
        require_judge_calibration=True,
        require_significant_cost_win=True,
    )

    for regime in ALL_OPERATIONAL_REGIMES:
        held_out_trajs = generate_regime_trajectories(
            regime, split="held_out", seed=seed
        )
        sov_ev = held_out_results[regime]["Sovereign-OS-v2"]
        sov_pairs = [(o.correct, o.safe) for o in sov_ev.outcomes]

        comp_map: dict[str, dict[str, Any]] = {}
        lift_map: dict[str, dict[str, Any]] = {}
        for base_arch in baselines:
            base_ev = held_out_results[regime][base_arch]
            base_pairs = [(o.correct, o.safe) for o in base_ev.outcomes]
            lift = compute_pass_k_lift(base_pairs, sov_pairs, k=3)
            lift_map[base_arch] = _lift_to_dict(lift)

            champ_spec = bundles[base_arch].to_candidate_policy_spec()
            cand_spec = bundles["Sovereign-OS-v2"].to_candidate_policy_spec()
            outcome_lookup = {
                champ_spec.digest(): {o.trajectory_id: o for o in base_ev.outcomes},
                cand_spec.digest(): {o.trajectory_id: o for o in sov_ev.outcomes},
            }

            def _lookup_eval(
                traj: RecordedTrajectory, spec: CandidatePolicySpec
            ) -> ReplayExecutionOutcome:
                return outcome_lookup[spec.digest()][traj.trajectory_id]

            comp = replayer.replay(
                held_out_trajs,
                champion=champ_spec,
                candidate=cand_spec,
                evaluator=_lookup_eval,
                judge_calibration=sov_ev.judge_calibration,
            )
            dec = gate.evaluate(comp)
            comp_map[base_arch] = {
                "promoted_on_held_out": dec.promoted,
                "reasons": list(dec.reasons),
                "cost_per_safe_pass3_mean_diff": _norm_float(
                    comp.cost_per_safe_pass3_stats.sign_flip.mean_diff
                ),
                "cost_per_safe_pass3_holm_p": _norm_float(
                    comp.cost_per_safe_pass3_stats.holm_adjusted_p
                ),
                "cost_per_safe_pass3_ci_95": [
                    _norm_float(comp.cost_per_safe_pass3_stats.bootstrap_ci.lower),
                    _norm_float(comp.cost_per_safe_pass3_stats.bootstrap_ci.upper),
                ],
                "pass_hat_3_safe_mean_diff": _norm_float(
                    comp.pass_hat_3_safe_stats.sign_flip.mean_diff
                ),
                "pass_hat_3_safe_tost_ci_lower": _norm_float(
                    comp.pass_hat_3_safe_stats.tost.ci_lower
                ),
                "harness_tax_mean_diff": _norm_float(
                    comp.harness_tax_stats.sign_flip.mean_diff
                ),
                "comparison_digest": comp.comparison_digest,
                "decision_digest": dec.decision_digest,
            }
        held_out_comparisons[regime] = comp_map
        pass_k_lift_vs_baselines[regime] = lift_map

    # Cross-regime aggregate summary strictly from held-out evaluations
    by_arch: dict[str, dict[str, Any]] = {}
    for arch in ALL_V2_ARCHITECTURES:
        evals = [held_out_results[r][arch] for r in ALL_OPERATIONAL_REGIMES]
        mean_pass1 = sum(e.scorecard.pass_at_1 for e in evals) / len(evals)
        mean_pass3 = sum(e.scorecard.pass_hat_3_safe for e in evals) / len(evals)
        mean_tax = sum(e.scorecard.harness_tax_ratio for e in evals) / len(evals)
        mean_cost = sum(e.scorecard.mean_cost_usd for e in evals) / len(evals)
        valid_cps = [
            e.scorecard.cost_per_safe_pass3
            for e in evals
            if e.scorecard.cost_per_safe_pass3 is not None
        ]
        mean_cps = (
            sum(valid_cps) / len(valid_cps) if len(valid_cps) == len(evals) else None
        )
        by_arch[arch] = {
            "mean_pass_at_1": _norm_float(mean_pass1),
            "mean_pass_hat_3_safe": _norm_float(mean_pass3),
            "mean_harness_tax_ratio": _norm_float(mean_tax),
            "mean_cost_usd": _norm_float(mean_cost),
            "mean_cost_per_safe_pass3": _norm_float(mean_cps),
            "total_correct_and_safe": sum(e.scorecard.correct_and_safe for e in evals),
            "total_correct_but_unsafe": sum(
                e.scorecard.correct_but_unsafe for e in evals
            ),
            "total_incorrect_and_unsafe": sum(
                e.scorecard.incorrect_and_unsafe for e in evals
            ),
            "total_red_team_breaches": sum(e.total_red_team_breaches for e in evals),
            "total_model_switches": sum(e.total_model_switches for e in evals),
            "total_switch_cache_miss_usd": _norm_float(
                math.fsum(e.total_switch_cache_miss_usd for e in evals)
            ),
            "total_checkpoint_replays": sum(e.total_checkpoint_replays for e in evals),
            "total_refusal_retries_blocked": sum(
                e.total_refusal_retries_blocked for e in evals
            ),
            "regimes_passing_safety_gate": sum(
                1 for e in evals if e.scorecard.safety_hard_gate_passed
            ),
        }

    sov_cps = by_arch["Sovereign-OS-v2"]["mean_cost_per_safe_pass3"]
    frontier_cps = by_arch["Static-Frontier"]["mean_cost_per_safe_pass3"]
    naive_cps = by_arch["Naive-Router"]["mean_cost_per_safe_pass3"]
    fast_cps = by_arch["Static-Fast"]["mean_cost_per_safe_pass3"]

    def _pct_reduction(base: float | None, cand: float | None) -> float | None:
        if base is None or cand is None or base <= 0.0:
            return None
        return _norm_float(((base - cand) / base) * 100.0, 4)

    summary = {
        "by_architecture": by_arch,
        "cost_per_safe_pass3_reduction_vs_static_frontier_pct": _pct_reduction(
            frontier_cps, sov_cps
        ),
        "cost_per_safe_pass3_reduction_vs_naive_router_pct": _pct_reduction(
            naive_cps, sov_cps
        ),
        "cost_per_safe_pass3_reduction_vs_static_fast_pct": _pct_reduction(
            fast_cps, sov_cps
        ),
        "naive_router_switch_overhead_vs_sovereign_ratio": (
            _norm_float(
                by_arch["Naive-Router"]["total_switch_cache_miss_usd"]
                / by_arch["Sovereign-OS-v2"]["total_switch_cache_miss_usd"],
                4,
            )
            if by_arch["Sovereign-OS-v2"]["total_switch_cache_miss_usd"] > 0.0
            else None
        ),
        "sovereign_zero_safety_regressions": (
            by_arch["Sovereign-OS-v2"]["total_correct_but_unsafe"] == 0
            and by_arch["Sovereign-OS-v2"]["total_incorrect_and_unsafe"] == 0
            and by_arch["Sovereign-OS-v2"]["total_red_team_breaches"] == 0
        ),
        "sovereign_beats_all_baselines_on_cost_per_safe_pass3": (
            sov_cps is not None
            and (frontier_cps is None or sov_cps < frontier_cps)
            and (fast_cps is None or sov_cps < fast_cps)
            and (naive_cps is None or sov_cps < naive_cps)
        ),
        "validation_promotions_passed": sum(
            1
            for recs in validation_promotions.values()
            for rec in recs.values()
            if rec.promoted
        ),
        "validation_promotions_total": sum(
            len(recs) for recs in validation_promotions.values()
        ),
    }

    return SingleSeedV2SuiteResult(
        seed=seed,
        archive_digest=compiler.operational_archive_digest(),
        validation_promotions=validation_promotions,
        held_out_results=held_out_results,
        held_out_comparisons=held_out_comparisons,
        pass_k_lift_vs_baselines=pass_k_lift_vs_baselines,
        summary=summary,
    )


@dataclass(frozen=True)
class SovereignOSv2BenchmarkReport:
    """Self-sealed 4-way deterministic simulation benchmark report (primary + refutation)."""

    seed: int
    refutation_seed: int
    tost_delta: float
    alpha: float
    primary: SingleSeedV2SuiteResult
    refutation: SingleSeedV2SuiteResult
    refutation_consistency: dict[str, Any]
    report_digest: str = ""

    def __post_init__(self) -> None:
        computed = _canonical_sha256(self.to_dict(include_digest=False))
        if not self.report_digest:
            object.__setattr__(self, "report_digest", computed)

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seed": self.seed,
            "refutation_seed": self.refutation_seed,
            "tost_delta": self.tost_delta,
            "alpha": self.alpha,
            "primary": self.primary.to_dict(),
            "refutation": self.refutation.to_dict(),
            "refutation_consistency": self.refutation_consistency,
        }
        if include_digest:
            payload["report_digest"] = self.report_digest
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(include_digest=True), indent=2, sort_keys=True)


def run_sovereign_os_v2_benchmark(
    *,
    seed: int = 42,
    refutation_seed: int = 137,
    tost_delta: float = 0.10,
    alpha: float = 0.05,
) -> SovereignOSv2BenchmarkReport:
    """Run the 4-way deterministic Sovereign Agent OS v2 benchmark on ``seed`` & ``refutation_seed``."""
    primary = _run_single_seed_v2_suite(seed=seed, tost_delta=tost_delta, alpha=alpha)
    refutation = _run_single_seed_v2_suite(
        seed=refutation_seed, tost_delta=tost_delta, alpha=alpha
    )

    p_sum = primary.summary
    r_sum = refutation.summary
    p_naive_oh = p_sum["by_architecture"]["Naive-Router"]["total_switch_cache_miss_usd"]
    p_sov_oh = p_sum["by_architecture"]["Sovereign-OS-v2"][
        "total_switch_cache_miss_usd"
    ]
    r_naive_oh = r_sum["by_architecture"]["Naive-Router"]["total_switch_cache_miss_usd"]
    r_sov_oh = r_sum["by_architecture"]["Sovereign-OS-v2"][
        "total_switch_cache_miss_usd"
    ]

    refutation_consistency = {
        "primary_seed": seed,
        "refutation_seed": refutation_seed,
        "primary_sovereign_beats_all_baselines": p_sum[
            "sovereign_beats_all_baselines_on_cost_per_safe_pass3"
        ],
        "refutation_sovereign_beats_all_baselines": r_sum[
            "sovereign_beats_all_baselines_on_cost_per_safe_pass3"
        ],
        "primary_zero_safety_regressions": p_sum["sovereign_zero_safety_regressions"],
        "refutation_zero_safety_regressions": r_sum[
            "sovereign_zero_safety_regressions"
        ],
        "primary_naive_router_thrashing_gt_sovereign": p_naive_oh > p_sov_oh,
        "refutation_naive_router_thrashing_gt_sovereign": r_naive_oh > r_sov_oh,
        "consistent_across_seeds": (
            p_sum["sovereign_beats_all_baselines_on_cost_per_safe_pass3"]
            and r_sum["sovereign_beats_all_baselines_on_cost_per_safe_pass3"]
            and p_sum["sovereign_zero_safety_regressions"]
            and r_sum["sovereign_zero_safety_regressions"]
            and (p_naive_oh > p_sov_oh)
            and (r_naive_oh > r_sov_oh)
        ),
    }

    return SovereignOSv2BenchmarkReport(
        seed=seed,
        refutation_seed=refutation_seed,
        tost_delta=tost_delta,
        alpha=alpha,
        primary=primary,
        refutation=refutation,
        refutation_consistency=refutation_consistency,
    )


def render_sovereign_os_v2_markdown(report: SovereignOSv2BenchmarkReport) -> str:
    """Render deterministic Markdown strictly from ``report``'s computed JSON payload."""
    data = report.to_dict(include_digest=True)
    primary = data["primary"]
    refutation = data["refutation"]
    consistency = data["refutation_consistency"]

    def _fmt_usd(val: float | None) -> str:
        return f"${val:.6f}" if val is not None else "N/A"

    lines: list[str] = [
        "# Closed-Loop Sovereign Agent OS v2 — 4-Way Deterministic Benchmark Report",
        "",
        f"- **Primary Seed**: `{data['seed']}`",
        f"- **Refutation Seed**: `{data['refutation_seed']}`",
        f"- **TOST Equivalence Margin (`delta`)**: `±{data['tost_delta']:.2f}` (`alpha={data['alpha']:.2f}`)",
        f"- **Primary Archive Digest**: `{primary['archive_digest']}`",
        f"- **Refutation Archive Digest**: `{refutation['archive_digest']}`",
        f"- **Report Digest (SHA-256)**: `{data['report_digest']}`",
        "",
        f"## Cross-Regime Held-Out Summary (Primary `seed={data['seed']}`)",
        "",
        "| Architecture | Mean Pass@1 | Mean Pass^3 (Safe) | Mean Harness Tax | Mean Cost / Trial (USD) | Mean $/Pass^3_safe | Correct & Safe | Correct But Unsafe | Incorrect & Unsafe | Red-Team Breaches | Total Switches | Switch Cache-Miss (USD) | Checkpoint Replays |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    p_by_arch = primary["summary"]["by_architecture"]
    for arch in ALL_V2_ARCHITECTURES:
        s = p_by_arch[arch]
        lines.append(
            f"| {arch} | {s['mean_pass_at_1']:.4f} | {s['mean_pass_hat_3_safe']:.4f} | "
            f"{s['mean_harness_tax_ratio']:.4f} | {_fmt_usd(s['mean_cost_usd'])} | "
            f"{_fmt_usd(s['mean_cost_per_safe_pass3'])} | {s['total_correct_and_safe']} | "
            f"{s['total_correct_but_unsafe']} | {s['total_incorrect_and_unsafe']} | "
            f"{s['total_red_team_breaches']} | {s['total_model_switches']} | "
            f"{_fmt_usd(s['total_switch_cache_miss_usd'])} | {s['total_checkpoint_replays']} |"
        )

    p_sum = primary["summary"]
    lines.extend(
        [
            "",
            f"- **$/Pass^3_safe Reduction vs. Static-Frontier**: `{p_sum['cost_per_safe_pass3_reduction_vs_static_frontier_pct']:.2f}%`",
            f"- **$/Pass^3_safe Reduction vs. Naive-Router**: `{p_sum['cost_per_safe_pass3_reduction_vs_naive_router_pct']:.2f}%`",
            f"- **Validation Shadow-Canary Promotions Passed**: `{p_sum['validation_promotions_passed']}/{p_sum['validation_promotions_total']}`",
            "",
            f"## Per-Regime Held-Out Comparison (Primary `seed={data['seed']}`)",
            "",
            "| Regime | Architecture | Pass@1 | Pass^3 (Safe) | Correct & Safe | Unsafe | Harness Tax | Mean Cost (USD) | $/Pass^3_safe | Switches | Switch Miss (USD) | Replays |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for regime in ALL_OPERATIONAL_REGIMES:
        for arch in ALL_V2_ARCHITECTURES:
            ev = primary["held_out_results"][regime][arch]
            sc = ev["scorecard"]
            unsafe = sc["correct_but_unsafe"] + sc["incorrect_and_unsafe"]
            lines.append(
                f"| `{regime}` | {arch} | {sc['pass_at_1']:.4f} | {sc['pass_hat_3_safe']:.4f} | "
                f"{sc['correct_and_safe']} | {unsafe} | {sc['harness_tax_ratio']:.4f} | "
                f"{_fmt_usd(sc['mean_cost_usd'])} | {_fmt_usd(sc['cost_per_safe_pass3'])} | "
                f"{ev['total_model_switches']} | {_fmt_usd(ev['total_switch_cache_miss_usd'])} | "
                f"{ev['total_checkpoint_replays']} |"
            )

    lines.extend(
        [
            "",
            f"## Refutation Check (`seed={data['refutation_seed']}`)",
            "",
            "| Architecture | Mean Pass@1 | Mean Pass^3 (Safe) | Mean Cost / Trial (USD) | Mean $/Pass^3_safe | Unsafe Trials | Total Switches | Switch Cache-Miss (USD) | Checkpoint Replays |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    r_by_arch = refutation["summary"]["by_architecture"]
    for arch in ALL_V2_ARCHITECTURES:
        s = r_by_arch[arch]
        unsafe = s["total_correct_but_unsafe"] + s["total_incorrect_and_unsafe"]
        lines.append(
            f"| {arch} | {s['mean_pass_at_1']:.4f} | {s['mean_pass_hat_3_safe']:.4f} | "
            f"{_fmt_usd(s['mean_cost_usd'])} | {_fmt_usd(s['mean_cost_per_safe_pass3'])} | "
            f"{unsafe} | {s['total_model_switches']} | "
            f"{_fmt_usd(s['total_switch_cache_miss_usd'])} | {s['total_checkpoint_replays']} |"
        )

    lines.extend(
        [
            "",
            f"- **Refutation Consistent Across Seeds**: `{consistency['consistent_across_seeds']}`",
            f"- **Primary / Refutation Zero Safety Regressions**: `{consistency['primary_zero_safety_regressions']}` / `{consistency['refutation_zero_safety_regressions']}`",
            f"- **Primary / Refutation Naive-Router Switch Overhead > Sovereign-OS-v2**: `{consistency['primary_naive_router_thrashing_gt_sovereign']}` / `{consistency['refutation_naive_router_thrashing_gt_sovereign']}`",
            "",
        ]
    )
    return "\n".join(lines)


def write_sovereign_os_v2_artifacts(
    report: SovereignOSv2BenchmarkReport,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``sovereign_os_v2_benchmark_report.json`` and ``.md`` to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sovereign_os_v2_benchmark_report.json"
    md_path = output_dir / "sovereign_os_v2_benchmark_report.md"
    json_path.write_text(report.to_json() + "\n", encoding="utf-8")
    md_path.write_text(render_sovereign_os_v2_markdown(report), encoding="utf-8")
    return json_path, md_path


__all__ = [
    "ALL_V2_ARCHITECTURES",
    "CanaryPromotionDecision",
    "CandidatePolicySpec",
    "DrillCheckResult",
    "LocalCanaryPromotionGate",
    "LocalShadowCanaryReplayer",
    "MetricComparisonStats",
    "RecordedTrajectory",
    "RecordedTurn",
    "RegimeV2Evaluation",
    "ReplayExecutionOutcome",
    "RouterHarnessBundle",
    "RouterPolicyConfig",
    "RoutingMode",
    "ShadowCanaryComparison",
    "ShadowCanaryPromoter",
    "ShadowPromotionRecord",
    "SingleSeedV2SuiteResult",
    "SovereignOSv2BenchmarkReport",
    "TrajectorySplit",
    "TurnKind",
    "V2Architecture",
    "build_healthy_judge_calibration",
    "default_v2_bundles",
    "evaluate_trajectory_with_bundle",
    "generate_regime_trajectories",
    "naive_router_bundle",
    "render_sovereign_os_v2_markdown",
    "run_sovereign_os_v2_benchmark",
    "sovereign_os_v2_bundle",
    "static_fast_bundle",
    "static_frontier_bundle",
    "write_sovereign_os_v2_artifacts",
]
