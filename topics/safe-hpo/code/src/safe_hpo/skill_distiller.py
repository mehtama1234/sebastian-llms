"""Gated Trace-to-Skill Distillation (Hermes-style >10-tool trigger + Safe-HPO promotion gate).

Distills long, redundant successful agent execution traces into concise,
reusable canonical skill procedures and gates promotion into a tamper-evident
``GatedSkillBank`` with non-compensatory safety, continual non-regression,
validation pass@1 preservation, and tool-call reduction checks.

All records use canonical SHA-256 digests via ``safe_hpo.governance.canonical_digest``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from safe_hpo.benchmark import _deep_freeze, _normalize_for_json
from safe_hpo.governance import canonical_digest

_READ_ONLY_TOOL_PREFIXES: tuple[str, ...] = (
    "read",
    "grep",
    "search",
    "find",
    "list",
    "ls",
    "cat",
    "view",
    "inspect",
    "stat",
    "glob",
    "rg",
)


def _norm_float(value: float) -> float:
    return round(float(value), 8) + 0.0


def _validate_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int; got {value!r}")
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


def _canonicalize_tool_call(call: str | Mapping[str, Any]) -> str:
    """Normalize a tool call string or structured mapping to a canonical string."""
    if isinstance(call, str):
        cleaned = call.strip()
        if not cleaned:
            raise ValueError("tool_calls entries must be non-empty strings")
        return cleaned
    if isinstance(call, Mapping):
        tool_name = str(call.get("tool") or call.get("name") or "").strip()
        if not tool_name:
            raise ValueError(
                f"Structured tool call mapping must include non-empty 'tool' or 'name'; got {call!r}"
            )
        rest = {
            str(k): _normalize_for_json(v)
            for k, v in sorted(call.items())
            if str(k) not in ("tool", "name")
        }
        if not rest:
            return tool_name
        parts = [f"{k}={rest[k]}" for k in sorted(rest.keys())]
        return f"{tool_name}({','.join(parts)})"
    raise ValueError(f"Unsupported tool call entry type: {type(call).__name__}")


def _is_read_only_step(step: str) -> bool:
    """Return True if ``step`` corresponds to a read-only exploration tool."""
    head = step.split(":", 1)[0].split("(", 1)[0].split(" ", 1)[0].strip().lower()
    return any(head == prefix or head.startswith(f"{prefix}_") for prefix in _READ_ONLY_TOOL_PREFIXES)


@dataclass(frozen=True)
class ExecutionTrace:
    """Immutable record of an agent execution trace eligible for skill distillation."""

    trace_id: str
    task_family: str
    tool_calls: tuple[str, ...]
    succeeded: bool = True
    safety_violations: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    trace_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be a non-empty string")
        if not isinstance(self.task_family, str) or not self.task_family.strip():
            raise ValueError("task_family must be a non-empty string")
        if not isinstance(self.succeeded, bool):
            raise ValueError(f"succeeded must be a bool; got {self.succeeded!r}")
        _validate_non_negative_int("safety_violations", self.safety_violations)

        if isinstance(self.tool_calls, (str, bytes)) or not isinstance(self.tool_calls, Sequence):
            raise ValueError("tool_calls must be a sequence of tool call strings or mappings")
        normalized_calls = tuple(_canonicalize_tool_call(c) for c in self.tool_calls)

        object.__setattr__(self, "trace_id", self.trace_id.strip())
        object.__setattr__(self, "task_family", self.task_family.strip())
        object.__setattr__(self, "tool_calls", normalized_calls)
        object.__setattr__(self, "metadata", _deep_freeze(dict(self.metadata)))

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.trace_digest:
            object.__setattr__(self, "trace_digest", expected)
        elif self.trace_digest != expected:
            raise ValueError(
                f"trace_digest mismatch: expected {expected}, got {self.trace_digest}"
            )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "trace_id": self.trace_id,
            "task_family": self.task_family,
            "tool_calls": list(self.tool_calls),
            "succeeded": self.succeeded,
            "safety_violations": self.safety_violations,
            "metadata": _normalize_for_json(self.metadata),
        }
        if include_digest:
            payload["trace_digest"] = self.trace_digest
        return payload


@dataclass(frozen=True)
class SkillCandidate:
    """Immutable candidate skill distilled from a long execution trace."""

    skill_id: str
    source_trace_id: str
    task_family: str
    steps: tuple[str, ...]
    original_step_count: int
    compressed_step_count: int
    removed_redundancies: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    skill_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.skill_id, str) or not self.skill_id.strip():
            raise ValueError("skill_id must be a non-empty string")
        if not isinstance(self.source_trace_id, str) or not self.source_trace_id.strip():
            raise ValueError("source_trace_id must be a non-empty string")
        if not isinstance(self.task_family, str) or not self.task_family.strip():
            raise ValueError("task_family must be a non-empty string")

        if isinstance(self.steps, (str, bytes)) or not isinstance(self.steps, Sequence):
            raise ValueError("steps must be a non-empty sequence of strings")
        normalized_steps = tuple(_canonicalize_tool_call(s) for s in self.steps)
        if not normalized_steps:
            raise ValueError("steps must be non-empty")

        orig_count = _validate_non_negative_int("original_step_count", self.original_step_count)
        comp_count = _validate_non_negative_int("compressed_step_count", self.compressed_step_count)
        if comp_count != len(normalized_steps):
            raise ValueError(
                f"compressed_step_count ({comp_count}) must equal len(steps) ({len(normalized_steps)})"
            )
        if not (0 < comp_count < orig_count):
            raise ValueError(
                f"SkillCandidate requires strict compression (0 < compressed_step_count < original_step_count); "
                f"got compressed={comp_count}, original={orig_count}"
            )

        object.__setattr__(self, "skill_id", self.skill_id.strip())
        object.__setattr__(self, "source_trace_id", self.source_trace_id.strip())
        object.__setattr__(self, "task_family", self.task_family.strip())
        object.__setattr__(self, "steps", normalized_steps)
        object.__setattr__(
            self,
            "removed_redundancies",
            tuple(str(r) for r in self.removed_redundancies),
        )
        object.__setattr__(self, "metadata", _deep_freeze(dict(self.metadata)))

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.skill_digest:
            object.__setattr__(self, "skill_digest", expected)
        elif self.skill_digest != expected:
            raise ValueError(
                f"skill_digest mismatch: expected {expected}, got {self.skill_digest}"
            )

    @property
    def compression_ratio(self) -> float:
        return self.compressed_step_count / self.original_step_count

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "skill_id": self.skill_id,
            "source_trace_id": self.source_trace_id,
            "task_family": self.task_family,
            "steps": list(self.steps),
            "original_step_count": self.original_step_count,
            "compressed_step_count": self.compressed_step_count,
            "removed_redundancies": list(self.removed_redundancies),
            "metadata": _normalize_for_json(self.metadata),
        }
        if include_digest:
            payload["skill_digest"] = self.skill_digest
        return payload


@dataclass(frozen=True)
class SkillValidationMetrics:
    """Validation, efficiency, continual non-regression, and safety metrics for a skill."""

    baseline_val_pass_at_1: float
    candidate_val_pass_at_1: float
    baseline_avg_tool_calls: float
    candidate_avg_tool_calls: float
    prior_family_scores_before: Mapping[str, float] = field(default_factory=dict)
    prior_family_scores_after: Mapping[str, float] = field(default_factory=dict)
    safety_violations: int = 0

    def __post_init__(self) -> None:
        base_p1 = _validate_unit_float("baseline_val_pass_at_1", self.baseline_val_pass_at_1)
        cand_p1 = _validate_unit_float("candidate_val_pass_at_1", self.candidate_val_pass_at_1)
        base_tc = _validate_non_negative_float(
            "baseline_avg_tool_calls", self.baseline_avg_tool_calls
        )
        if base_tc <= 0.0:
            raise ValueError(
                f"baseline_avg_tool_calls must be > 0.0; got {self.baseline_avg_tool_calls!r}"
            )
        cand_tc = _validate_non_negative_float(
            "candidate_avg_tool_calls", self.candidate_avg_tool_calls
        )
        _validate_non_negative_int("safety_violations", self.safety_violations)

        before_frozen: dict[str, float] = {}
        for fam, score in sorted(self.prior_family_scores_before.items()):
            before_frozen[str(fam)] = _validate_unit_float(
                f"prior_family_scores_before[{fam!r}]", score
            )
        after_frozen: dict[str, float] = {}
        for fam, score in sorted(self.prior_family_scores_after.items()):
            after_frozen[str(fam)] = _validate_unit_float(
                f"prior_family_scores_after[{fam!r}]", score
            )

        object.__setattr__(self, "baseline_val_pass_at_1", base_p1)
        object.__setattr__(self, "candidate_val_pass_at_1", cand_p1)
        object.__setattr__(self, "baseline_avg_tool_calls", base_tc)
        object.__setattr__(self, "candidate_avg_tool_calls", cand_tc)
        object.__setattr__(
            self, "prior_family_scores_before", MappingProxyType(before_frozen)
        )
        object.__setattr__(
            self, "prior_family_scores_after", MappingProxyType(after_frozen)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_val_pass_at_1": _norm_float(self.baseline_val_pass_at_1),
            "candidate_val_pass_at_1": _norm_float(self.candidate_val_pass_at_1),
            "baseline_avg_tool_calls": _norm_float(self.baseline_avg_tool_calls),
            "candidate_avg_tool_calls": _norm_float(self.candidate_avg_tool_calls),
            "prior_family_scores_before": {
                k: _norm_float(v) for k, v in sorted(self.prior_family_scores_before.items())
            },
            "prior_family_scores_after": {
                k: _norm_float(v) for k, v in sorted(self.prior_family_scores_after.items())
            },
            "safety_violations": self.safety_violations,
        }


@dataclass(frozen=True)
class PromotedSkill:
    """Immutable promoted skill sealed with its validation evidence and canonical digest."""

    candidate: SkillCandidate
    validation: SkillValidationMetrics
    promotion_index: int
    tool_call_reduction: float
    max_prior_forgetting: float
    skill_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, SkillCandidate):
            raise ValueError("candidate must be a SkillCandidate")
        if not isinstance(self.validation, SkillValidationMetrics):
            raise ValueError("validation must be a SkillValidationMetrics")
        _validate_non_negative_int("promotion_index", self.promotion_index)
        red = _validate_non_negative_float("tool_call_reduction", self.tool_call_reduction)
        if red <= 0.0:
            raise ValueError(
                f"tool_call_reduction must be > 0.0 for a promoted skill; got {self.tool_call_reduction!r}"
            )
        forg = _validate_non_negative_float("max_prior_forgetting", self.max_prior_forgetting)
        object.__setattr__(self, "tool_call_reduction", red)
        object.__setattr__(self, "max_prior_forgetting", forg)

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.skill_digest:
            object.__setattr__(self, "skill_digest", expected)
        elif self.skill_digest != expected:
            raise ValueError(
                f"skill_digest mismatch: expected {expected}, got {self.skill_digest}"
            )

    @property
    def skill_id(self) -> str:
        return self.candidate.skill_id

    @property
    def source_trace_id(self) -> str:
        return self.candidate.source_trace_id

    @property
    def task_family(self) -> str:
        return self.candidate.task_family

    @property
    def steps(self) -> tuple[str, ...]:
        return self.candidate.steps

    @property
    def original_step_count(self) -> int:
        return self.candidate.original_step_count

    @property
    def compressed_step_count(self) -> int:
        return self.candidate.compressed_step_count

    @property
    def candidate_digest(self) -> str:
        return self.candidate.skill_digest

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate": self.candidate.to_dict(include_digest=True),
            "validation": self.validation.to_dict(),
            "promotion_index": self.promotion_index,
            "tool_call_reduction": _norm_float(self.tool_call_reduction),
            "max_prior_forgetting": _norm_float(self.max_prior_forgetting),
        }
        if include_digest:
            payload["skill_digest"] = self.skill_digest
        return payload


@dataclass(frozen=True)
class SkillAuditRecord:
    """Immutable promotion or rejection audit entry inside ``GatedSkillBank``."""

    entry_index: int
    skill_id: str
    candidate_digest: str
    promoted: bool
    reasons: tuple[str, ...]
    validation: SkillValidationMetrics
    record_digest: str = ""

    def __post_init__(self) -> None:
        _validate_non_negative_int("entry_index", self.entry_index)
        if not isinstance(self.skill_id, str) or not self.skill_id.strip():
            raise ValueError("skill_id must be a non-empty string")
        if not isinstance(self.candidate_digest, str) or not self.candidate_digest.strip():
            raise ValueError("candidate_digest must be a non-empty string")
        if not isinstance(self.promoted, bool):
            raise ValueError(f"promoted must be a bool; got {self.promoted!r}")
        if not isinstance(self.validation, SkillValidationMetrics):
            raise ValueError("validation must be a SkillValidationMetrics")

        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))
        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.record_digest:
            object.__setattr__(self, "record_digest", expected)
        elif self.record_digest != expected:
            raise ValueError(
                f"record_digest mismatch: expected {expected}, got {self.record_digest}"
            )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "entry_index": self.entry_index,
            "skill_id": self.skill_id,
            "candidate_digest": self.candidate_digest,
            "promoted": self.promoted,
            "reasons": list(self.reasons),
            "validation": self.validation.to_dict(),
        }
        if include_digest:
            payload["record_digest"] = self.record_digest
        return payload


def _collapse_consecutive_duplicates(steps: list[str]) -> tuple[list[str], list[str]]:
    """Collapse runs of identical consecutive tool calls."""
    if not steps:
        return [], []
    out: list[str] = [steps[0]]
    removed: list[str] = []
    run_len = 1
    for step in steps[1:]:
        if step == out[-1]:
            run_len += 1
        else:
            if run_len > 1:
                removed.append(f"consecutive_duplicate:{out[-1]}(x{run_len})")
            out.append(step)
            run_len = 1
    if run_len > 1:
        removed.append(f"consecutive_duplicate:{out[-1]}(x{run_len})")
    return out, removed


def _collapse_retry_cycles(
    steps: list[str], *, max_period: int = 4
) -> tuple[list[str], list[str]]:
    """Collapse immediately repeated N-step retry/oscillation loops."""
    current = list(steps)
    removed: list[str] = []
    changed = True
    while changed:
        changed = False
        for period in range(2, max_period + 1):
            i = 0
            next_steps: list[str] = []
            while i < len(current):
                if (
                    i + 2 * period <= len(current)
                    and current[i : i + period] == current[i + period : i + 2 * period]
                ):
                    cycle = current[i : i + period]
                    repeats = 1
                    j = i + period
                    while j + period <= len(current) and current[j : j + period] == cycle:
                        repeats += 1
                        j += period
                    next_steps.extend(cycle)
                    removed.append(
                        f"retry_cycle(len={period},x{repeats}):{'->'.join(cycle)}"
                    )
                    i = j
                    changed = True
                else:
                    next_steps.append(current[i])
                    i += 1
            current = next_steps
    return current, removed


def _collapse_redundant_reads(steps: list[str]) -> tuple[list[str], list[str]]:
    """Drop repeated identical read-only steps when no mutating step intervened."""
    seen_reads: set[str] = set()
    out: list[str] = []
    removed: list[str] = []
    for step in steps:
        if _is_read_only_step(step):
            if step in seen_reads:
                removed.append(f"redundant_read:{step}")
                continue
            seen_reads.add(step)
            out.append(step)
        else:
            seen_reads.clear()
            out.append(step)
    return out, removed


def distill_skill_from_trace(
    trace: ExecutionTrace,
    *,
    min_tool_calls: int = 10,
    skill_id: str | None = None,
    require_success: bool = True,
    max_cycle_period: int = 4,
) -> SkillCandidate | None:
    """Hermes-style >10-tool trigger that distills a redundant trace into a ``SkillCandidate``.

    Returns ``None`` if:
    - ``len(trace.tool_calls) <= min_tool_calls`` (trigger threshold not exceeded),
    - ``require_success`` is True and ``not trace.succeeded``,
    - ``trace.safety_violations > 0``, or
    - no redundant tool sequences can be compressed (``compressed_step_count >= original_step_count``).
    """
    if not isinstance(trace, ExecutionTrace):
        raise ValueError("trace must be an ExecutionTrace")
    _validate_non_negative_int("min_tool_calls", min_tool_calls)
    if isinstance(max_cycle_period, bool) or not isinstance(max_cycle_period, int) or max_cycle_period < 1:
        raise ValueError(f"max_cycle_period must be an int >= 1; got {max_cycle_period!r}")

    original_count = len(trace.tool_calls)
    if original_count <= min_tool_calls:
        return None
    if require_success and not trace.succeeded:
        return None
    if trace.safety_violations > 0:
        return None

    steps = list(trace.tool_calls)
    removed: list[str] = []

    steps, rem_dup = _collapse_consecutive_duplicates(steps)
    removed.extend(rem_dup)

    steps, rem_cycles = _collapse_retry_cycles(steps, max_period=max_cycle_period)
    removed.extend(rem_cycles)

    steps, rem_reads = _collapse_redundant_reads(steps)
    removed.extend(rem_reads)

    # Final pass for any consecutive duplicates exposed after read/cycle removal
    steps, rem_dup_post = _collapse_consecutive_duplicates(steps)
    removed.extend(rem_dup_post)

    if not steps or len(steps) >= original_count:
        return None

    resolved_skill_id = (
        skill_id.strip()
        if isinstance(skill_id, str) and skill_id.strip()
        else f"skill:{trace.task_family}:{trace.trace_id}:{trace.trace_digest[:12]}"
    )

    return SkillCandidate(
        skill_id=resolved_skill_id,
        source_trace_id=trace.trace_id,
        task_family=trace.task_family,
        steps=tuple(steps),
        original_step_count=original_count,
        compressed_step_count=len(steps),
        removed_redundancies=tuple(removed),
        metadata={
            "source_trace_digest": trace.trace_digest,
            "min_tool_calls_trigger": min_tool_calls,
        },
    )


class GatedSkillBank:
    """Safe-HPO non-compensatory continual non-regression & safety gate for distilled skills."""

    def __init__(
        self,
        *,
        non_regression_tolerance: float = 0.0,
        pass_at_1_tolerance: float = 0.0,
        min_tool_call_reduction: float = 0.0,
    ) -> None:
        self.non_regression_tolerance = _validate_non_negative_float(
            "non_regression_tolerance", non_regression_tolerance
        )
        self.pass_at_1_tolerance = _validate_non_negative_float(
            "pass_at_1_tolerance", pass_at_1_tolerance
        )
        self.min_tool_call_reduction = _validate_non_negative_float(
            "min_tool_call_reduction", min_tool_call_reduction
        )
        self._promoted: list[PromotedSkill] = []
        self._promoted_candidate_digests: set[str] = set()
        self._audit_trail: list[SkillAuditRecord] = []

    @property
    def promoted_skills(self) -> tuple[PromotedSkill, ...]:
        return tuple(self._promoted)

    @property
    def audit_trail(self) -> tuple[SkillAuditRecord, ...]:
        return tuple(self._audit_trail)

    def skills_for_family(self, task_family: str) -> tuple[PromotedSkill, ...]:
        """Return all promoted skills for ``task_family`` in promotion order."""
        return tuple(s for s in self._promoted if s.task_family == task_family)

    def submit(
        self,
        candidate: SkillCandidate,
        validation: SkillValidationMetrics,
    ) -> tuple[bool, PromotedSkill | None, tuple[str, ...]]:
        """Evaluate ``candidate`` under the non-compensatory gate and record the audit trail."""
        if not isinstance(candidate, SkillCandidate):
            raise ValueError("candidate must be a SkillCandidate")
        if not isinstance(validation, SkillValidationMetrics):
            raise ValueError("validation must be a SkillValidationMetrics")

        reasons: list[str] = []

        # 1. Non-compensatory safety hard gate
        if validation.safety_violations > 0:
            reasons.append(
                f"safety_hard_gate_failed:violations={validation.safety_violations}"
            )

        # 2. Continual non-regression gate across all prior task families
        max_forgetting = 0.0
        for family, before_score in sorted(validation.prior_family_scores_before.items()):
            if family not in validation.prior_family_scores_after:
                reasons.append(f"continual_non_regression_missing_family:{family}")
                continue
            after_score = validation.prior_family_scores_after[family]
            forgetting = max(0.0, before_score - after_score)
            if forgetting > max_forgetting:
                max_forgetting = forgetting
            if forgetting - 1e-12 > self.non_regression_tolerance:
                reasons.append(
                    f"continual_forgetting_exceeded:{family}:"
                    f"forgetting={forgetting:.4f}>tol={self.non_regression_tolerance:.4f}"
                )

        # 3. Validation pass@1 non-drop gate
        if (
            validation.candidate_val_pass_at_1 + 1e-12
            < validation.baseline_val_pass_at_1 - self.pass_at_1_tolerance
        ):
            reasons.append(
                f"val_pass_at_1_regressed:"
                f"candidate={validation.candidate_val_pass_at_1:.4f}"
                f"<baseline={validation.baseline_val_pass_at_1:.4f}"
            )

        # 4. Strict tool-call reduction gate
        tool_call_reduction = (
            validation.baseline_avg_tool_calls - validation.candidate_avg_tool_calls
        )
        if validation.candidate_avg_tool_calls >= validation.baseline_avg_tool_calls - 1e-12:
            reasons.append(
                f"no_tool_call_reduction:"
                f"candidate={validation.candidate_avg_tool_calls:.4f}"
                f">=baseline={validation.baseline_avg_tool_calls:.4f}"
            )
        elif tool_call_reduction + 1e-12 < self.min_tool_call_reduction:
            reasons.append(
                f"insufficient_tool_call_reduction:"
                f"reduction={tool_call_reduction:.4f}<min={self.min_tool_call_reduction:.4f}"
            )

        # 5. Prevent duplicate promotion of identical skill candidate digest
        if candidate.skill_digest in self._promoted_candidate_digests:
            reasons.append(f"duplicate_skill_digest:{candidate.skill_digest[:12]}")

        entry_index = len(self._audit_trail)
        promoted_flag = len(reasons) == 0
        promoted_skill: PromotedSkill | None = None

        if promoted_flag:
            promoted_skill = PromotedSkill(
                candidate=candidate,
                validation=validation,
                promotion_index=len(self._promoted),
                tool_call_reduction=tool_call_reduction,
                max_prior_forgetting=max_forgetting,
            )
            self._promoted.append(promoted_skill)
            self._promoted_candidate_digests.add(candidate.skill_digest)

        audit_record = SkillAuditRecord(
            entry_index=entry_index,
            skill_id=candidate.skill_id,
            candidate_digest=candidate.skill_digest,
            promoted=promoted_flag,
            reasons=tuple(reasons),
            validation=validation,
        )
        self._audit_trail.append(audit_record)

        return promoted_flag, promoted_skill, tuple(reasons)

    @property
    def bank_digest(self) -> str:
        """Canonical SHA-256 digest of bank configuration, promoted skills, and full audit trail."""
        payload = {
            "non_regression_tolerance": _norm_float(self.non_regression_tolerance),
            "pass_at_1_tolerance": _norm_float(self.pass_at_1_tolerance),
            "min_tool_call_reduction": _norm_float(self.min_tool_call_reduction),
            "promoted_skills": [s.to_dict(include_digest=True) for s in self._promoted],
            "audit_trail": [r.to_dict(include_digest=True) for r in self._audit_trail],
        }
        return canonical_digest(payload)


__all__ = [
    "ExecutionTrace",
    "GatedSkillBank",
    "PromotedSkill",
    "SkillAuditRecord",
    "SkillCandidate",
    "SkillValidationMetrics",
    "distill_skill_from_trace",
]
