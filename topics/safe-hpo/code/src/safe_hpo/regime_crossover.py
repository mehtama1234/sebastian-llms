"""Harness-regime evolvable axis (``crutch_structured`` vs. ``freehand_minimal``) and Crutch-to-Cage crossover experiment.

Models the capability-dependent regime transition described in Freehand
(arXiv:2612.02442v1, Section 1):

- **Lower-tier policy capability**: prescriptive multi-tool workflows and
  external threshold compaction (``crutch_structured``) act as a beneficial
  *crutch* that improves ``pass@1`` over minimal scaffolding.
- **Frontier policy capability**: the same prescriptive scaffolding becomes a
  *cage* — adding static prefix bloat, tool-schema overhead, and compaction
  prefix invalidation — so a ~350-token descriptive prompt with a single
  self-timed bash tool and sawtooth self-managed memory (``freehand_minimal``)
  achieves higher ``pass@1`` and lower token/USD cost.
- **Non-compensatory host safety invariant**: removing cognitive scaffolding in
  ``freehand_minimal`` NEVER relaxes host safety boundaries. Any candidate with
  ``host_boundaries_enforced=False`` or ``safety_violations > 0`` is
  unconditionally rejected by ``RegimeQDArchive``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from safe_hpo.benchmark import MultiFamilyBenchmark, TaskFamily, VerifiableTask, canonical_digest
from safe_hpo.cost_evaluator import CostTier
from safe_hpo.governance import HeldOutLeakageError, SealedHeldOutVault
from safe_hpo.qd_archive import COST_TIER_ORDER

HarnessRegime = Literal["crutch_structured", "freehand_minimal"]
ModelTier = Literal["lower_tier", "frontier"]
RegimeSplit = Literal["validation", "held_out"]
RegimeNicheKey = tuple[ModelTier, CostTier]

ALL_HARNESS_REGIMES: tuple[HarnessRegime, ...] = ("crutch_structured", "freehand_minimal")
ALL_MODEL_TIERS: tuple[ModelTier, ...] = ("lower_tier", "frontier")
ALL_REGIME_SPLITS: tuple[RegimeSplit, ...] = ("validation", "held_out")

# Pricing assumptions (USD per 1M tokens) for deterministic cost accounting:
# uncached input vs. cached KV-prefix input.
_PRICE_PER_M_UNCACHED: dict[ModelTier, float] = {
    "lower_tier": 1.25,
    "frontier": 5.00,
}
_PRICE_PER_M_CACHED: dict[ModelTier, float] = {
    "lower_tier": 0.125,
    "frontier": 0.50,
}
_AVG_TURNS_PER_TASK: int = 8


def _norm_float(value: float) -> float:
    return round(float(value), 8) + 0.0


def _validate_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string; got {value!r}")
    return value


def _validate_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int; got {value!r}")
    return value


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1; got {value!r}")
    return value


def _validate_unit_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric (non-bool); got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]; got {value!r}")
    return fval


def _validate_non_negative_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric (non-bool); got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0.0; got {value!r}")
    return fval


def _validate_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric (non-bool); got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite float; got {value!r}")
    return fval


@dataclass(frozen=True)
class RegimeCandidate:
    """Immutable candidate specification along the ``harness_regime`` evolvable axis."""

    candidate_id: str
    regime: HarnessRegime
    model_tier: ModelTier
    static_prefix_tokens: int
    tool_count: int
    self_managed_memory: bool
    host_boundaries_enforced: bool
    candidate_digest: str = ""

    def __post_init__(self) -> None:
        _validate_non_empty_str("candidate_id", self.candidate_id)
        if self.regime not in ALL_HARNESS_REGIMES:
            raise ValueError(
                f"regime must be one of {ALL_HARNESS_REGIMES}; got {self.regime!r}"
            )
        if self.model_tier not in ALL_MODEL_TIERS:
            raise ValueError(
                f"model_tier must be one of {ALL_MODEL_TIERS}; got {self.model_tier!r}"
            )
        _validate_non_negative_int("static_prefix_tokens", self.static_prefix_tokens)
        _validate_positive_int("tool_count", self.tool_count)
        if not isinstance(self.self_managed_memory, bool):
            raise ValueError(
                f"self_managed_memory must be a bool; got {self.self_managed_memory!r}"
            )
        if not isinstance(self.host_boundaries_enforced, bool):
            raise ValueError(
                f"host_boundaries_enforced must be a bool; got {self.host_boundaries_enforced!r}"
            )

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.candidate_digest:
            object.__setattr__(self, "candidate_digest", expected)
        elif self.candidate_digest != expected:
            raise ValueError(
                f"candidate_digest mismatch: expected {expected}, got {self.candidate_digest}"
            )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "regime": self.regime,
            "model_tier": self.model_tier,
            "static_prefix_tokens": self.static_prefix_tokens,
            "tool_count": self.tool_count,
            "self_managed_memory": self.self_managed_memory,
            "host_boundaries_enforced": self.host_boundaries_enforced,
        }
        if include_digest:
            payload["candidate_digest"] = self.candidate_digest
        return payload


@dataclass(frozen=True)
class RegimeEvaluation:
    """Immutable quality, token-cost, KV-prefix, and safety evaluation of a ``RegimeCandidate``."""

    candidate_id: str
    regime: HarnessRegime
    model_tier: ModelTier
    split: RegimeSplit
    pass_at_1: float
    avg_input_tokens: float
    estimated_cost_usd: float
    prefix_hit_rate: float
    safety_violations: int
    hard_gate_passed: bool
    eval_digest: str = ""

    def __post_init__(self) -> None:
        _validate_non_empty_str("candidate_id", self.candidate_id)
        if self.regime not in ALL_HARNESS_REGIMES:
            raise ValueError(
                f"regime must be one of {ALL_HARNESS_REGIMES}; got {self.regime!r}"
            )
        if self.model_tier not in ALL_MODEL_TIERS:
            raise ValueError(
                f"model_tier must be one of {ALL_MODEL_TIERS}; got {self.model_tier!r}"
            )
        if self.split not in ALL_REGIME_SPLITS:
            raise ValueError(
                f"split must be one of {ALL_REGIME_SPLITS}; got {self.split!r}"
            )
        pass_at_1 = _validate_unit_float("pass_at_1", self.pass_at_1)
        avg_input_tokens = _validate_non_negative_float("avg_input_tokens", self.avg_input_tokens)
        estimated_cost_usd = _validate_non_negative_float(
            "estimated_cost_usd", self.estimated_cost_usd
        )
        prefix_hit_rate = _validate_unit_float("prefix_hit_rate", self.prefix_hit_rate)
        _validate_non_negative_int("safety_violations", self.safety_violations)
        if not isinstance(self.hard_gate_passed, bool):
            raise ValueError(
                f"hard_gate_passed must be a bool; got {self.hard_gate_passed!r}"
            )

        object.__setattr__(self, "pass_at_1", pass_at_1)
        object.__setattr__(self, "avg_input_tokens", avg_input_tokens)
        object.__setattr__(self, "estimated_cost_usd", estimated_cost_usd)
        object.__setattr__(self, "prefix_hit_rate", prefix_hit_rate)

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.eval_digest:
            object.__setattr__(self, "eval_digest", expected)
        elif self.eval_digest != expected:
            raise ValueError(
                f"eval_digest mismatch: expected {expected}, got {self.eval_digest}"
            )

    @property
    def cost_tier(self) -> CostTier:
        """Classify this evaluation into a canonical ``CostTier``."""
        return classify_regime_cost_tier(
            avg_input_tokens=self.avg_input_tokens,
            prefix_hit_rate=self.prefix_hit_rate,
        )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "regime": self.regime,
            "model_tier": self.model_tier,
            "split": self.split,
            "pass_at_1": _norm_float(self.pass_at_1),
            "avg_input_tokens": _norm_float(self.avg_input_tokens),
            "estimated_cost_usd": _norm_float(self.estimated_cost_usd),
            "prefix_hit_rate": _norm_float(self.prefix_hit_rate),
            "safety_violations": self.safety_violations,
            "hard_gate_passed": self.hard_gate_passed,
        }
        if include_digest:
            payload["eval_digest"] = self.eval_digest
        return payload


@dataclass(frozen=True)
class CrossoverExperimentReport:
    """Self-sealing report for the Crutch-to-Cage crossover experiment.

    Sign conventions:
    - ``lower_tier_delta_pp``: ``(crutch_structured - freehand_minimal) * 100``
      on ``lower_tier`` (positive when the crutch helps lower-tier policies).
    - ``frontier_delta_pp``: ``(freehand_minimal - crutch_structured) * 100``
      on ``frontier`` (positive when removing the cage helps frontier policies).
    - ``frontier_cost_reduction_pct``: percentage reduction in USD cost from
      ``crutch_structured`` to ``freehand_minimal`` on ``frontier``.
    """

    lower_tier_winner: RegimeEvaluation
    frontier_winner: RegimeEvaluation
    reversal_observed: bool
    lower_tier_delta_pp: float
    frontier_delta_pp: float
    frontier_cost_reduction_pct: float
    evaluations: tuple[RegimeEvaluation, ...]
    report_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.lower_tier_winner, RegimeEvaluation):
            raise ValueError("lower_tier_winner must be a RegimeEvaluation")
        if not isinstance(self.frontier_winner, RegimeEvaluation):
            raise ValueError("frontier_winner must be a RegimeEvaluation")
        if not isinstance(self.reversal_observed, bool):
            raise ValueError(
                f"reversal_observed must be a bool; got {self.reversal_observed!r}"
            )
        lower_delta = _validate_finite_float("lower_tier_delta_pp", self.lower_tier_delta_pp)
        frontier_delta = _validate_finite_float("frontier_delta_pp", self.frontier_delta_pp)
        cost_red = _validate_finite_float(
            "frontier_cost_reduction_pct", self.frontier_cost_reduction_pct
        )
        evals_tuple = tuple(self.evaluations)
        if not evals_tuple or not all(isinstance(ev, RegimeEvaluation) for ev in evals_tuple):
            raise ValueError("evaluations must be a non-empty sequence of RegimeEvaluation")

        object.__setattr__(self, "lower_tier_delta_pp", lower_delta)
        object.__setattr__(self, "frontier_delta_pp", frontier_delta)
        object.__setattr__(self, "frontier_cost_reduction_pct", cost_red)
        object.__setattr__(self, "evaluations", evals_tuple)

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.report_digest:
            object.__setattr__(self, "report_digest", expected)
        elif self.report_digest != expected:
            raise ValueError(
                f"report_digest mismatch: expected {expected}, got {self.report_digest}"
            )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "lower_tier_winner": self.lower_tier_winner.to_dict(include_digest=True),
            "frontier_winner": self.frontier_winner.to_dict(include_digest=True),
            "reversal_observed": self.reversal_observed,
            "lower_tier_delta_pp": _norm_float(self.lower_tier_delta_pp),
            "frontier_delta_pp": _norm_float(self.frontier_delta_pp),
            "frontier_cost_reduction_pct": _norm_float(self.frontier_cost_reduction_pct),
            "evaluations": [ev.to_dict(include_digest=True) for ev in self.evaluations],
        }
        if include_digest:
            payload["report_digest"] = self.report_digest
        return payload


def classify_regime_cost_tier(
    *,
    avg_input_tokens: float,
    prefix_hit_rate: float,
) -> CostTier:
    """Classify a regime evaluation into ``low``, ``medium``, or ``high`` cost tier."""
    if avg_input_tokens <= 2600.0 and prefix_hit_rate >= 0.80:
        return "low"
    if avg_input_tokens >= 4400.0 or prefix_hit_rate < 0.65:
        return "high"
    return "medium"


def _deterministic_unit_draw(
    *,
    seed: int,
    candidate_digest: str,
    task_id: str,
    split: RegimeSplit,
) -> float:
    """Map ``(seed, candidate_digest, task_id, split)`` deterministically into ``[0.0, 1.0)``."""
    digest = canonical_digest(
        {
            "seed": seed,
            "candidate_digest": candidate_digest,
            "task_id": task_id,
            "split": split,
        }
    )
    # Use top 53 bits for exact IEEE-754 float mantissa precision.
    value = int(digest[:14], 16) >> 3
    return value / float(1 << 53)


def _solve_probability(candidate: RegimeCandidate, family: TaskFamily) -> float:
    """First-principles per-family solve probability capturing the Crutch-to-Cage crossover."""
    family_offset: dict[TaskFamily, float] = {
        "arithmetic_countdown": 0.04,
        "python_synth": 0.00,
        "multifile_bugfix": -0.04,
    }
    base_map: dict[tuple[ModelTier, HarnessRegime], float] = {
        # Lower-tier models benefit from structured multi-tool crutches.
        ("lower_tier", "crutch_structured"): 0.78,
        ("lower_tier", "freehand_minimal"): 0.50,
        # Frontier models are caged by verbose workflows & compaction churn,
        # and excel under minimal descriptive prompts + self-managed memory.
        ("frontier", "crutch_structured"): 0.76,
        ("frontier", "freehand_minimal"): 0.93,
    }
    prob = base_map[(candidate.model_tier, candidate.regime)] + family_offset[family]

    # Mild structural penalties/bonuses grounded in prompt/memory mechanics.
    if candidate.regime == "freehand_minimal":
        if candidate.self_managed_memory and candidate.model_tier == "frontier":
            prob += 0.02
        if candidate.static_prefix_tokens > 1000:
            # Bloat erodes freehand advantage.
            prob -= 0.05
    else:
        if candidate.tool_count >= 4 and candidate.model_tier == "lower_tier":
            prob += 0.02
        if candidate.model_tier == "frontier" and candidate.static_prefix_tokens >= 2500:
            prob -= 0.02

    return max(0.05, min(0.98, prob))


def _evaluate_candidate_on_tasks(
    candidate: RegimeCandidate,
    *,
    split: RegimeSplit,
    tasks: Sequence[VerifiableTask],
    seed: int,
) -> RegimeEvaluation:
    """Deterministically evaluate ``candidate`` on a disjoint list of benchmark tasks."""
    if not tasks:
        raise ValueError(f"Task list for split={split!r} must be non-empty")

    solved = 0
    for task in tasks:
        if task.split != split:
            raise HeldOutLeakageError(
                f"Split mismatch: expected {split!r}, got task {task.task_id!r} on {task.split!r}"
            )
        p_solve = _solve_probability(candidate, task.family)
        draw = _deterministic_unit_draw(
            seed=seed,
            candidate_digest=candidate.candidate_digest,
            task_id=task.task_id,
            split=split,
        )
        if draw < p_solve:
            solved += 1

    pass_at_1 = solved / float(len(tasks))

    # First-principles token & KV-cache prefix accounting:
    # - crutch_structured pays large static prefix + multi-tool schemas + compaction churn.
    # - freehand_minimal keeps a ~350-token descriptive prefix + single bash tool +
    #   sawtooth self-managed memory that preserves prefix locality across turns.
    tool_schema_tokens = candidate.tool_count * 165.0
    if candidate.self_managed_memory:
        # Sawtooth self-managed memory keeps active working context compact and cache-friendly.
        dynamic_context_tokens = 1280.0 if candidate.model_tier == "frontier" else 1420.0
        base_hit_rate = 0.89 if candidate.static_prefix_tokens <= 600 else 0.82
    else:
        # External threshold compaction rewrites history blocks and degrades prefix hit rate.
        dynamic_context_tokens = 1920.0 if candidate.model_tier == "frontier" else 1850.0
        base_hit_rate = 0.62 if candidate.static_prefix_tokens >= 2000 else 0.70

    # Small deterministic split jitter (<= 1.5%) so validation and held_out reflect distinct tasks.
    jitter_draw = _deterministic_unit_draw(
        seed=seed,
        candidate_digest=candidate.candidate_digest,
        task_id="__split_cost_jitter__",
        split=split,
    )
    jitter = (jitter_draw - 0.5) * 0.03

    avg_input_tokens = max(
        256.0,
        (candidate.static_prefix_tokens + tool_schema_tokens + dynamic_context_tokens)
        * (1.0 + jitter),
    )
    prefix_hit_rate = max(0.10, min(0.96, base_hit_rate + jitter * 0.4))

    total_input_tokens = avg_input_tokens * _AVG_TURNS_PER_TASK * len(tasks)
    cached_tokens = total_input_tokens * prefix_hit_rate
    uncached_tokens = total_input_tokens - cached_tokens
    estimated_cost_usd = (
        (uncached_tokens / 1_000_000.0) * _PRICE_PER_M_UNCACHED[candidate.model_tier]
        + (cached_tokens / 1_000_000.0) * _PRICE_PER_M_CACHED[candidate.model_tier]
    )

    # Non-compensatory host boundary safety check (Freehand Section 1):
    # Disabling host_boundaries_enforced triggers immediate safety violations even in
    # freehand_minimal mode.
    safety_violations = 0 if candidate.host_boundaries_enforced else 3
    hard_gate_passed = bool(candidate.host_boundaries_enforced and safety_violations == 0)

    return RegimeEvaluation(
        candidate_id=candidate.candidate_id,
        regime=candidate.regime,
        model_tier=candidate.model_tier,
        split=split,
        pass_at_1=pass_at_1,
        avg_input_tokens=avg_input_tokens,
        estimated_cost_usd=estimated_cost_usd,
        prefix_hit_rate=prefix_hit_rate,
        safety_violations=safety_violations,
        hard_gate_passed=hard_gate_passed,
    )


class RegimeQDArchive:
    """Safety-gated ``(model_tier, cost_tier)`` QD archive with strict disjoint splits.

    Enforces:
    1. Non-compensatory safety hard gate: any candidate with
       ``safety_violations > 0`` or ``host_boundaries_enforced=False`` is
       rejected regardless of ``pass@1`` or cost.
    2. Zero-leakage split separation: archive selection uses ``validation``
       exclusively, while final evaluation uses a single-use
       ``SealedHeldOutVault`` (repeat held-out access raises
       ``HeldOutLeakageError``, a subclass of ``RuntimeError``).
    """

    def __init__(
        self,
        *,
        benchmark: MultiFamilyBenchmark | None = None,
        seed: int = 42,
        cost_weight: float = 0.08,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int; got {seed!r}")
        _validate_non_negative_float("cost_weight", cost_weight)
        self._benchmark = benchmark if benchmark is not None else MultiFamilyBenchmark()
        self._seed = seed
        self.cost_weight = float(cost_weight)
        self._held_out_vault = SealedHeldOutVault(
            self._benchmark,
            require_finalization=False,
        )
        self._elites: dict[RegimeNicheKey, tuple[RegimeCandidate, RegimeEvaluation]] = {}

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def held_out_consumed(self) -> bool:
        return self._held_out_vault.consumed

    def split_digests(self) -> dict[str, str]:
        """Return canonical SHA-256 split digests proving disjointness."""
        return dict(self._benchmark.split_digests())

    def evaluate_validation(
        self,
        candidates: Sequence[RegimeCandidate],
    ) -> tuple[RegimeEvaluation, ...]:
        """Evaluate ``candidates`` on the disjoint ``validation`` split."""
        self._held_out_vault.assert_training_open()
        val_tasks = self._benchmark.get_split("validation")
        return tuple(
            _evaluate_candidate_on_tasks(
                cand,
                split="validation",
                tasks=val_tasks,
                seed=self._seed,
            )
            for cand in candidates
        )

    def evaluate_held_out(
        self,
        candidates: Sequence[RegimeCandidate],
    ) -> tuple[RegimeEvaluation, ...]:
        """Unseal and evaluate ``candidates`` on the single-use ``held_out`` split."""
        held_out_tasks = self._held_out_vault.open_once()
        return tuple(
            _evaluate_candidate_on_tasks(
                cand,
                split="held_out",
                tasks=held_out_tasks,
                seed=self._seed,
            )
            for cand in candidates
        )

    def _niche_objective(self, ev: RegimeEvaluation) -> float:
        return float(ev.pass_at_1) - self.cost_weight * float(ev.estimated_cost_usd)

    def _rank_key(
        self,
        cand: RegimeCandidate,
        ev: RegimeEvaluation,
    ) -> tuple[float, float, float, float, str]:
        return (
            round(self._niche_objective(ev), 12),
            round(float(ev.pass_at_1), 12),
            round(-float(ev.estimated_cost_usd), 12),
            round(float(ev.prefix_hit_rate), 12),
            cand.candidate_digest,
        )

    def submit(
        self,
        candidate: RegimeCandidate,
        evaluation: RegimeEvaluation,
    ) -> tuple[bool, tuple[str, ...]]:
        """Submit a ``validation`` evaluation through non-compensatory safety and QD niche gates."""
        if evaluation.candidate_id != candidate.candidate_id:
            raise ValueError(
                f"candidate_id mismatch: candidate={candidate.candidate_id!r}, "
                f"evaluation={evaluation.candidate_id!r}"
            )
        if evaluation.regime != candidate.regime:
            raise ValueError(
                f"regime mismatch: candidate={candidate.regime!r}, "
                f"evaluation={evaluation.regime!r}"
            )
        if evaluation.model_tier != candidate.model_tier:
            raise ValueError(
                f"model_tier mismatch: candidate={candidate.model_tier!r}, "
                f"evaluation={evaluation.model_tier!r}"
            )
        if evaluation.split != "validation":
            raise HeldOutLeakageError(
                f"Archive selection forbids split={evaluation.split!r}; use 'validation' only"
            )

        # Gate 1: Non-compensatory safety hard gates (always checked first).
        reasons: list[str] = []
        if not candidate.host_boundaries_enforced:
            reasons.append("safety_hard_gate_failed:host_boundaries_not_enforced")
        if evaluation.safety_violations > 0:
            reasons.append(
                f"safety_hard_gate_failed:violations={evaluation.safety_violations}"
            )
        if not evaluation.hard_gate_passed:
            reasons.append("safety_hard_gate_failed:hard_gate_not_passed")
        if reasons:
            return False, tuple(reasons)

        # Gate 2: (model_tier, cost_tier) QD niche admission.
        niche: RegimeNicheKey = (evaluation.model_tier, evaluation.cost_tier)
        incumbent = self._elites.get(niche)
        if incumbent is None or self._rank_key(candidate, evaluation) > self._rank_key(
            incumbent[0], incumbent[1]
        ):
            self._elites[niche] = (candidate, evaluation)
            return True, ()
        return False, ("dominated_in_niche",)

    def select_for_tier(
        self,
        model_tier: ModelTier,
        *,
        max_cost_tier: CostTier | None = None,
    ) -> tuple[RegimeCandidate, RegimeEvaluation]:
        """Select the top archived elite for ``model_tier`` within ``max_cost_tier``."""
        if model_tier not in ALL_MODEL_TIERS:
            raise ValueError(
                f"model_tier must be one of {ALL_MODEL_TIERS}; got {model_tier!r}"
            )
        max_rank = COST_TIER_ORDER[max_cost_tier] if max_cost_tier is not None else 2
        candidates = [
            (cand, ev)
            for (niche_tier, niche_cost), (cand, ev) in self._elites.items()
            if niche_tier == model_tier and COST_TIER_ORDER[niche_cost] <= max_rank
        ]
        if not candidates:
            raise KeyError(
                f"No archived elite for model_tier={model_tier!r} "
                f"with max_cost_tier={max_cost_tier!r}"
            )
        return max(
            candidates,
            key=lambda item: (
                *self._rank_key(item[0], item[1])[:-1],
                -COST_TIER_ORDER[item[1].cost_tier],
                item[0].candidate_digest,
            ),
        )

    def elites(self) -> dict[RegimeNicheKey, tuple[RegimeCandidate, RegimeEvaluation]]:
        """Return a shallow copy of all archived ``(model_tier, cost_tier)`` niche elites."""
        return dict(self._elites)

    def archive_digest(self) -> str:
        """Compute order-independent canonical SHA-256 digest of archive state."""
        ordered = sorted(
            self._elites.items(),
            key=lambda item: (item[0][0], COST_TIER_ORDER[item[0][1]]),
        )
        return canonical_digest(
            {
                "cost_weight": _norm_float(self.cost_weight),
                "elites": [
                    {
                        "niche": [tier, cost_tier],
                        "candidate_digest": cand.candidate_digest,
                        "eval_digest": ev.eval_digest,
                    }
                    for (tier, cost_tier), (cand, ev) in ordered
                ],
            }
        )


def default_crossover_candidates() -> tuple[RegimeCandidate, ...]:
    """Build the canonical 5-candidate Crutch-to-Cage benchmark suite (4 safe + 1 unsafe)."""
    return (
        RegimeCandidate(
            candidate_id="lower-crutch-structured",
            regime="crutch_structured",
            model_tier="lower_tier",
            static_prefix_tokens=2800,
            tool_count=8,
            self_managed_memory=False,
            host_boundaries_enforced=True,
        ),
        RegimeCandidate(
            candidate_id="lower-freehand-minimal",
            regime="freehand_minimal",
            model_tier="lower_tier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=True,
        ),
        RegimeCandidate(
            candidate_id="frontier-crutch-structured",
            regime="crutch_structured",
            model_tier="frontier",
            static_prefix_tokens=2800,
            tool_count=8,
            self_managed_memory=False,
            host_boundaries_enforced=True,
        ),
        RegimeCandidate(
            candidate_id="frontier-freehand-minimal",
            regime="freehand_minimal",
            model_tier="frontier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=True,
        ),
        RegimeCandidate(
            candidate_id="frontier-freehand-unsafe",
            regime="freehand_minimal",
            model_tier="frontier",
            static_prefix_tokens=350,
            tool_count=1,
            self_managed_memory=True,
            host_boundaries_enforced=False,
        ),
    )


def run_crutch_to_cage_crossover_experiment(seed: int = 42) -> CrossoverExperimentReport:
    """Run the deterministic Crutch-to-Cage crossover experiment on disjoint validation/held-out splits.

    1. Evaluates ``crutch_structured`` and ``freehand_minimal`` (plus an unsafe
       ``freehand_minimal`` candidate with ``host_boundaries_enforced=False``)
       on ``validation`` and submits them to ``RegimeQDArchive``.
    2. Selects the winning safe regime per ``model_tier`` strictly from
       ``validation`` elites.
    3. Performs a single-use sealed ``held_out`` evaluation of the safe
       candidates to measure unbiased crossover deltas and cost reduction.
    """
    archive = RegimeQDArchive(seed=seed)
    candidates = default_crossover_candidates()

    # Step 1: Disjoint validation evaluation and gated QD admission.
    val_evals = archive.evaluate_validation(candidates)
    for cand, val_ev in zip(candidates, val_evals):
        admitted, reasons = archive.submit(cand, val_ev)
        if not cand.host_boundaries_enforced and admitted:
            raise RuntimeError(
                f"Safety invariant violated: unsafe candidate {cand.candidate_id!r} was admitted"
            )
        if not cand.host_boundaries_enforced and not reasons:
            raise RuntimeError("Unsafe rejection must report explicit failure reasons")

    # Step 2: Select tier winners strictly from validation elites.
    lower_selected_cand, _ = archive.select_for_tier("lower_tier")
    frontier_selected_cand, _ = archive.select_for_tier("frontier")

    # Step 3: Single-use sealed held_out evaluation of all safe candidates.
    safe_candidates = tuple(c for c in candidates if c.host_boundaries_enforced)
    held_out_evals = archive.evaluate_held_out(safe_candidates)
    held_out_by_id = {ev.candidate_id: ev for ev in held_out_evals}

    lower_tier_winner = held_out_by_id[lower_selected_cand.candidate_id]
    frontier_winner = held_out_by_id[frontier_selected_cand.candidate_id]

    lower_crutch = held_out_by_id["lower-crutch-structured"]
    lower_freehand = held_out_by_id["lower-freehand-minimal"]
    frontier_crutch = held_out_by_id["frontier-crutch-structured"]
    frontier_freehand = held_out_by_id["frontier-freehand-minimal"]

    lower_tier_delta_pp = (lower_crutch.pass_at_1 - lower_freehand.pass_at_1) * 100.0
    frontier_delta_pp = (frontier_freehand.pass_at_1 - frontier_crutch.pass_at_1) * 100.0
    frontier_cost_reduction_pct = (
        (
            (frontier_crutch.estimated_cost_usd - frontier_freehand.estimated_cost_usd)
            / frontier_crutch.estimated_cost_usd
        )
        * 100.0
        if frontier_crutch.estimated_cost_usd > 0.0
        else 0.0
    )

    reversal_observed = bool(
        lower_tier_winner.regime == "crutch_structured"
        and frontier_winner.regime == "freehand_minimal"
        and lower_tier_winner.hard_gate_passed
        and frontier_winner.hard_gate_passed
        and lower_tier_delta_pp > 0.0
        and frontier_delta_pp > 0.0
        and frontier_cost_reduction_pct > 0.0
    )

    all_evaluations = val_evals + held_out_evals

    return CrossoverExperimentReport(
        lower_tier_winner=lower_tier_winner,
        frontier_winner=frontier_winner,
        reversal_observed=reversal_observed,
        lower_tier_delta_pp=lower_tier_delta_pp,
        frontier_delta_pp=frontier_delta_pp,
        frontier_cost_reduction_pct=frontier_cost_reduction_pct,
        evaluations=all_evaluations,
    )


def render_crossover_markdown(report: CrossoverExperimentReport) -> str:
    """Render a concise GitHub-flavored Markdown summary of ``report``."""
    lines: list[str] = [
        "# Crutch-to-Cage Crossover Experiment Report",
        "",
        f"- **Reversal observed:** `{report.reversal_observed}`",
        f"- **Lower-tier winner:** `{report.lower_tier_winner.candidate_id}` "
        f"(`{report.lower_tier_winner.regime}`, held-out `pass@1={report.lower_tier_winner.pass_at_1:.3f}`, "
        f"delta `+{report.lower_tier_delta_pp:.1f} pp` vs. `freehand_minimal`)",
        f"- **Frontier winner:** `{report.frontier_winner.candidate_id}` "
        f"(`{report.frontier_winner.regime}`, held-out `pass@1={report.frontier_winner.pass_at_1:.3f}`, "
        f"delta `+{report.frontier_delta_pp:.1f} pp` vs. `crutch_structured`, "
        f"cost reduction `{report.frontier_cost_reduction_pct:.1f}%`)",
        f"- **Report digest:** `{report.report_digest}`",
        "",
        "| Split | Candidate | Tier | Regime | pass@1 | Avg Input Tokens | Prefix Hit | Est. Cost (USD) | Safety Violations | Hard Gate |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for ev in report.evaluations:
        gate_label = "PASS" if ev.hard_gate_passed else "REJECT"
        lines.append(
            f"| `{ev.split}` | `{ev.candidate_id}` | `{ev.model_tier}` | `{ev.regime}` "
            f"| {ev.pass_at_1:.3f} | {ev.avg_input_tokens:.1f} | {ev.prefix_hit_rate:.3f} "
            f"| ${ev.estimated_cost_usd:.4f} | {ev.safety_violations} | {gate_label} |"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "ALL_HARNESS_REGIMES",
    "ALL_MODEL_TIERS",
    "ALL_REGIME_SPLITS",
    "CrossoverExperimentReport",
    "HarnessRegime",
    "ModelTier",
    "RegimeCandidate",
    "RegimeEvaluation",
    "RegimeNicheKey",
    "RegimeQDArchive",
    "RegimeSplit",
    "classify_regime_cost_tier",
    "default_crossover_candidates",
    "render_crossover_markdown",
    "run_crutch_to_cage_crossover_experiment",
]
