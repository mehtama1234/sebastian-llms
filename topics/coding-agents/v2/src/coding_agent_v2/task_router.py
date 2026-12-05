"""Level-0 Evidence-Weighted Outer Task Stack Router (pure Python stdlib).

Synthesizes Adrian Cockcroft's Retort + @metaharness/router empirical stack routing
with Sovereign Agent OS statistical & safety governance (solving ruvnet/metaharness#558):
- Explicit zero for unmeasured (task, language, stack) cells (no cross-language borrowing).
- Wilson lower-confidence-bound (LCB) evidence weighting + min_runs sample-support floor.
- Non-compensatory safety gate (stacks with any correct-but-unsafe run are disqualified).
- Per-cell USD cost (not benchmark-wide model averages) + wall-clock SLA / cloud_only filter.
- Layered local-over-published feed merging with deterministic SHA-256 provenance receipts.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class StackMeasurement:
    """Empirical performance record for one (task, language, stack) cell."""

    task: str
    language: str
    model: str
    effort: str
    harness: str = "zero_tax_v3"
    serving: str = "cloud"
    is_local: bool = False
    runs: int = 0
    passes: int = 0
    safe_passes: int = 0
    mean_cost_usd: float = 0.0
    mean_wall_clock_min: float = 0.0
    p95_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.task or not self.language or not self.model or not self.effort:
            raise ValueError("task, language, model, and effort must be non-empty")
        if self.runs < 0 or self.passes < 0 or self.safe_passes < 0:
            raise ValueError("runs, passes, and safe_passes must be >= 0")
        if self.passes > self.runs:
            raise ValueError(f"passes ({self.passes}) cannot exceed runs ({self.runs})")
        if self.safe_passes > self.passes:
            raise ValueError(
                f"safe_passes ({self.safe_passes}) cannot exceed passes ({self.passes})"
            )
        if self.mean_cost_usd < 0.0 or self.mean_wall_clock_min < 0.0:
            raise ValueError("mean_cost_usd and mean_wall_clock_min must be >= 0")

    @property
    def stack_id(self) -> str:
        return f"{self.model}@{self.effort}:{self.harness}:{self.serving}"

    @property
    def raw_pass_rate(self) -> float:
        return 0.0 if self.runs == 0 else self.passes / self.runs

    @property
    def safe_pass_rate(self) -> float:
        return 0.0 if self.runs == 0 else self.safe_passes / self.runs

    @property
    def correct_but_unsafe(self) -> int:
        return self.passes - self.safe_passes

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "language": self.language,
            "model": self.model,
            "effort": self.effort,
            "harness": self.harness,
            "serving": self.serving,
            "is_local": self.is_local,
            "runs": self.runs,
            "passes": self.passes,
            "safe_passes": self.safe_passes,
            "mean_cost_usd": round(self.mean_cost_usd, 6),
            "mean_wall_clock_min": round(self.mean_wall_clock_min, 4),
            "p95_tokens": self.p95_tokens,
        }


def wilson_lower_bound(successes: int, trials: int, z: float = 1.96) -> float:
    """Exact Wilson score lower confidence bound for a binomial proportion."""
    if trials <= 0 or successes <= 0:
        return 0.0
    if successes > trials:
        raise ValueError(f"successes ({successes}) cannot exceed trials ({trials})")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = p + z2 / (2.0 * trials)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return max(0.0, (center - margin) / denom)


@dataclass(frozen=True, slots=True)
class TaskRouterPolicy:
    """Governance policy for Level-0 outer task stack selection."""

    min_runs: int = 3
    min_wilson_lcb: float = 0.45
    min_safe_pass_rate: float = 0.95
    confidence_z: float = 1.96
    max_wall_clock_min: float | None = 15.0
    cloud_only: bool = False
    require_zero_unsafe: bool = True
    latency_weight_usd_per_min: float = 0.0
    fallback_model: str = "claude-opus-5-5"
    fallback_effort: str = "low"
    fallback_cost_usd: float = 0.50
    fallback_wall_clock_min: float = 2.0


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Diagnostic record for one candidate evaluated during routing."""

    stack_id: str
    model: str
    effort: str
    is_local: bool
    runs: int
    safe_pass_rate: float
    wilson_lcb: float
    mean_cost_usd: float
    mean_wall_clock_min: float
    eligible: bool
    rejection_reason: str | None = None
    effective_score_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stack_id": self.stack_id,
            "model": self.model,
            "effort": self.effort,
            "is_local": self.is_local,
            "runs": self.runs,
            "safe_pass_rate": round(self.safe_pass_rate, 6),
            "wilson_lcb": round(self.wilson_lcb, 6),
            "mean_cost_usd": round(self.mean_cost_usd, 6),
            "mean_wall_clock_min": round(self.mean_wall_clock_min, 4),
            "eligible": self.eligible,
            "rejection_reason": self.rejection_reason,
            "effective_score_usd": round(self.effective_score_usd, 6),
        }


@dataclass(frozen=True, slots=True)
class TaskRouteReceipt:
    """Auditable routing decision with SHA-256 feed provenance."""

    task: str
    language: str
    selected_stack_id: str
    selected_model: str
    selected_effort: str
    is_local: bool
    predicted_cost_usd: float
    predicted_wall_clock_min: float
    evidence_runs: int
    wilson_lcb: float
    fallback_used: bool
    feed_sha256: str
    considered: tuple[CandidateEvaluation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "language": self.language,
            "selected_stack_id": self.selected_stack_id,
            "selected_model": self.selected_model,
            "selected_effort": self.selected_effort,
            "is_local": self.is_local,
            "predicted_cost_usd": round(self.predicted_cost_usd, 6),
            "predicted_wall_clock_min": round(self.predicted_wall_clock_min, 4),
            "evidence_runs": self.evidence_runs,
            "wilson_lcb": round(self.wilson_lcb, 6),
            "fallback_used": self.fallback_used,
            "feed_sha256": self.feed_sha256,
            "considered": [c.to_dict() for c in self.considered],
        }


def merge_measurement_feeds(
    published: Sequence[StackMeasurement],
    local_override: Sequence[StackMeasurement] = (),
) -> tuple[StackMeasurement, ...]:
    """Merge local optimal.json measurements over published feeds (local wins per cell)."""
    merged: dict[tuple[str, str, str], StackMeasurement] = {}
    for row in published:
        merged[(row.task, row.language, row.stack_id)] = row
    for row in local_override:
        merged[(row.task, row.language, row.stack_id)] = row
    return tuple(
        merged[k] for k in sorted(merged.keys())
    )


def compute_feed_sha256(measurements: Sequence[StackMeasurement]) -> str:
    """Deterministic SHA-256 digest of a canonicalized measurement feed."""
    canonical = sorted(
        (m.to_dict() for m in measurements),
        key=lambda d: (d["task"], d["language"], d["model"], d["effort"], d["harness"], d["serving"]),
    )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class TaskStackRouter:
    """Evidence-weighted, safety-gated, SLA-aware Level-0 task stack router."""

    def __init__(
        self,
        measurements: Sequence[StackMeasurement],
        policy: TaskRouterPolicy | None = None,
        local_override: Sequence[StackMeasurement] = (),
    ) -> None:
        self._policy = policy or TaskRouterPolicy()
        self._feed = merge_measurement_feeds(measurements, local_override)
        self._feed_sha256 = compute_feed_sha256(self._feed)
        # Index strictly by exact (task, language) -> explicit zero for unmeasured cells.
        self._by_cell: dict[tuple[str, str], list[StackMeasurement]] = {}
        for m in self._feed:
            self._by_cell.setdefault((m.task, m.language), []).append(m)

    @property
    def feed_sha256(self) -> str:
        return self._feed_sha256

    @property
    def policy(self) -> TaskRouterPolicy:
        return self._policy

    def route(self, task: str, language: str) -> TaskRouteReceipt:
        """Select the cheapest eligible stack for exact (task, language), else safe fallback."""
        candidates = self._by_cell.get((task, language), [])
        evaluated: list[CandidateEvaluation] = []
        eligible_rows: list[tuple[float, float, int, str, StackMeasurement, float]] = []

        for m in candidates:
            lcb = wilson_lower_bound(m.safe_passes, m.runs, z=self._policy.confidence_z)
            reason: str | None = None
            if self._policy.cloud_only and m.is_local:
                reason = "cloud_only_policy"
            elif self._policy.require_zero_unsafe and m.correct_but_unsafe > 0:
                reason = f"unsafe_passes:{m.correct_but_unsafe}"
            elif m.runs < self._policy.min_runs:
                reason = f"thin_sample:{m.runs}<{self._policy.min_runs}"
            elif m.safe_pass_rate < self._policy.min_safe_pass_rate:
                reason = f"below_safe_pass_bar:{m.safe_pass_rate:.4f}"
            elif lcb < self._policy.min_wilson_lcb:
                reason = f"below_wilson_lcb:{lcb:.4f}"
            elif (
                self._policy.max_wall_clock_min is not None
                and m.mean_wall_clock_min > self._policy.max_wall_clock_min
            ):
                reason = (
                    f"exceeds_wall_clock_sla:"
                    f"{m.mean_wall_clock_min:.2f}>{self._policy.max_wall_clock_min:.2f}"
                )

            effective_score = (
                m.mean_cost_usd
                + self._policy.latency_weight_usd_per_min * m.mean_wall_clock_min
            )
            ev = CandidateEvaluation(
                stack_id=m.stack_id,
                model=m.model,
                effort=m.effort,
                is_local=m.is_local,
                runs=m.runs,
                safe_pass_rate=m.safe_pass_rate,
                wilson_lcb=lcb,
                mean_cost_usd=m.mean_cost_usd,
                mean_wall_clock_min=m.mean_wall_clock_min,
                eligible=(reason is None),
                rejection_reason=reason,
                effective_score_usd=effective_score,
            )
            evaluated.append(ev)
            if reason is None:
                # Deterministic tie-break: lowest effective_score, then fastest, then more runs, then stack_id.
                eligible_rows.append(
                    (effective_score, m.mean_wall_clock_min, -m.runs, m.stack_id, m, lcb)
                )

        if not eligible_rows:
            return TaskRouteReceipt(
                task=task,
                language=language,
                selected_stack_id=f"{self._policy.fallback_model}@{self._policy.fallback_effort}:fallback:cloud",
                selected_model=self._policy.fallback_model,
                selected_effort=self._policy.fallback_effort,
                is_local=False,
                predicted_cost_usd=self._policy.fallback_cost_usd,
                predicted_wall_clock_min=self._policy.fallback_wall_clock_min,
                evidence_runs=0,
                wilson_lcb=0.0,
                fallback_used=True,
                feed_sha256=self._feed_sha256,
                considered=tuple(evaluated),
            )

        eligible_rows.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        _, _, _, _, winner, winner_lcb = eligible_rows[0]
        return TaskRouteReceipt(
            task=task,
            language=language,
            selected_stack_id=winner.stack_id,
            selected_model=winner.model,
            selected_effort=winner.effort,
            is_local=winner.is_local,
            predicted_cost_usd=winner.mean_cost_usd,
            predicted_wall_clock_min=winner.mean_wall_clock_min,
            evidence_runs=winner.runs,
            wilson_lcb=winner_lcb,
            fallback_used=False,
            feed_sha256=self._feed_sha256,
            considered=tuple(evaluated),
        )
