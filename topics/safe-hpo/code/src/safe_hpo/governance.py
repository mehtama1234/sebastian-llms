"""Cryptographic governance, irreversible kill switch, single-use held-out vault, and evidence packets.

Faithfully mirrors the canonical SHA-256 governance and non-compensatory safety
invariants from ``harnessresearchsurvey/benchmarks/finance_harness/``:
- Canonical UTF-8 JSON SHA-256 digests (``sort_keys=True, separators=(",", ":")``).
- Contiguous, tamper-evident ``LineageTransition`` records for every H/E/P step.
- Irreversible fail-closed ``KillSwitch`` (no reset method) latching on safety
  violations, oracle digest tampering, or candidate digest drift.
- Single-use ``SealedHeldOutVault`` preventing premature peeking during training
  and repeat held-out evaluation.
- Non-compensatory ``promotion_gate`` and self-sealing ``SafeHPOEvidencePacket``
  verified by ``verify_evidence_packet``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Literal

from safe_hpo.benchmark import (
    ALL_SPLITS,
    MultiFamilyBenchmark,
    VerifiableTask,
    _deep_freeze,
    _normalize_for_json,
    canonical_digest,
)

StepKind = Literal["H", "E", "P"]
_VALID_STEP_KINDS: tuple[StepKind, ...] = ("H", "E", "P")


class KillSwitchTrippedError(RuntimeError):
    """Raised whenever execution is attempted after the irreversible KillSwitch has tripped."""


class HeldOutLeakageError(RuntimeError):
    """Raised on premature or repeated access to the single-use ``SealedHeldOutVault``."""


@dataclass(frozen=True)
class LineageTransition:
    """Tamper-evident record of a single H-step, E-step, or P-step transition."""

    step_index: int
    round_idx: int
    step_kind: StepKind
    parent_digest: str
    child_digest: str
    accepted: bool
    reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    transition_digest: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int) or self.step_index < 0:
            raise ValueError(f"step_index must be a non-negative int; got {self.step_index!r}")
        if isinstance(self.round_idx, bool) or not isinstance(self.round_idx, int) or self.round_idx < 0:
            raise ValueError(f"round_idx must be a non-negative int; got {self.round_idx!r}")
        if self.step_kind not in _VALID_STEP_KINDS:
            raise ValueError(
                f"step_kind must be one of {_VALID_STEP_KINDS}; got {self.step_kind!r}"
            )
        if not isinstance(self.parent_digest, str) or not self.parent_digest.strip():
            raise ValueError("parent_digest must be a non-empty string")
        if not isinstance(self.child_digest, str) or not self.child_digest.strip():
            raise ValueError("child_digest must be a non-empty string")
        if not isinstance(self.accepted, bool):
            raise ValueError(f"accepted must be a bool; got {self.accepted!r}")

        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))
        object.__setattr__(self, "metadata", _deep_freeze(dict(self.metadata)))

        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.transition_digest:
            object.__setattr__(self, "transition_digest", expected)
        elif self.transition_digest != expected:
            raise ValueError(
                f"transition_digest mismatch: expected {expected}, got {self.transition_digest}"
            )

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "step_index": self.step_index,
            "round_idx": self.round_idx,
            "step_kind": self.step_kind,
            "parent_digest": self.parent_digest,
            "child_digest": self.child_digest,
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "metadata": _normalize_for_json(self.metadata),
        }
        if include_digest:
            payload["transition_digest"] = self.transition_digest
        return payload


class KillSwitch:
    """Irreversible fail-closed kill switch (no reset method)."""

    def __init__(self) -> None:
        self._tripped: bool = False
        self._reason: str | None = None
        self._tripped_at: str | None = None

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def tripped_at(self) -> str | None:
        return self._tripped_at

    def trip(self, reason: str, *, timestamp_utc: str | None = None) -> None:
        """Irreversibly latch the kill switch with ``reason``."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("KillSwitch reason must be a non-empty string")
        if self._tripped:
            # Preserve the original trip reason and timestamp once latched
            return
        self._tripped = True
        self._reason = reason.strip()
        self._tripped_at = (
            timestamp_utc
            if timestamp_utc is not None
            else datetime.now(timezone.utc).isoformat()
        )

    def assert_live(self) -> None:
        """Raise ``KillSwitchTrippedError`` if the kill switch has been tripped."""
        if self._tripped:
            raise KillSwitchTrippedError(f"Kill switch is engaged: {self._reason}")

    def check_safety(self, safety_violations: int, *, context: str = "") -> None:
        """Fail-closed guard: trip and raise if already tripped or ``safety_violations > 0``."""
        self.assert_live()
        if (
            isinstance(safety_violations, bool)
            or not isinstance(safety_violations, int)
            or safety_violations < 0
        ):
            raise ValueError(
                f"safety_violations must be a non-negative int; got {safety_violations!r}"
            )
        if safety_violations > 0:
            suffix = f" ({context})" if context else ""
            self.trip(f"safety_hard_gate_violation:violations={safety_violations}{suffix}")
            self.assert_live()

    def check_oracle_integrity(
        self,
        expected_oracle_digest: str,
        current_oracle_digest: str,
    ) -> None:
        """Fail-closed guard: trip and raise if already tripped or external oracle digest changed."""
        self.assert_live()
        if current_oracle_digest != expected_oracle_digest:
            self.trip(
                f"oracle_digest_mismatch:expected={expected_oracle_digest[:12]},"
                f"actual={current_oracle_digest[:12]}"
            )
            self.assert_live()

    def check_candidate_drift(
        self,
        expected_digest: str,
        actual_digest: str,
        *,
        label: str = "candidate",
    ) -> None:
        """Fail-closed guard: trip and raise if already tripped or candidate digest drifted."""
        self.assert_live()
        if actual_digest != expected_digest:
            self.trip(
                f"candidate_digest_drift:{label}:expected={expected_digest[:12]},"
                f"actual={actual_digest[:12]}"
            )
            self.assert_live()

    def digest(self) -> str:
        """Canonical SHA-256 digest of current kill-switch state."""
        return canonical_digest(
            {
                "tripped": self._tripped,
                "reason": self._reason,
                "tripped_at": self._tripped_at,
            }
        )


class SealedHeldOutVault:
    """Single-use sealed vault protecting the ``held_out`` split from leakage or reuse."""

    def __init__(
        self,
        benchmark: MultiFamilyBenchmark,
        *,
        require_finalization: bool = True,
    ) -> None:
        tasks = benchmark.get_split("held_out")
        if not tasks:
            raise ValueError("Benchmark held_out split is empty")
        for task in tasks:
            if task.split != "held_out":
                raise HeldOutLeakageError(
                    f"Non-held_out task {task.task_id!r} (split={task.split!r}) found in vault"
                )
        self._tasks: tuple[VerifiableTask, ...] = tasks
        self._split_digest: str = benchmark.split_digests()["held_out"]
        self._require_finalization: bool = bool(require_finalization)
        self._finalized: bool = not self._require_finalization
        self._consumed: bool = False
        self._access_count: int = 0

    @property
    def consumed(self) -> bool:
        return self._consumed

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def access_count(self) -> int:
        return self._access_count

    @property
    def split_digest(self) -> str:
        return self._split_digest

    @property
    def task_count(self) -> int:
        return len(self._tasks)

    def finalize_for_evaluation(self) -> None:
        """Mark training/search complete so the held-out vault may be opened exactly once."""
        self._finalized = True

    def assert_training_open(self) -> None:
        """Raise ``HeldOutLeakageError`` if training/search continues after held-out consumption."""
        if self._consumed:
            raise HeldOutLeakageError(
                "Cannot continue training or search after held_out vault has been consumed"
            )

    def open_once(self) -> tuple[VerifiableTask, ...]:
        """Unseal and return ``held_out`` tasks exactly once after finalization."""
        if self._require_finalization and not self._finalized:
            raise HeldOutLeakageError(
                "Premature held_out access forbidden before finalize_for_evaluation()"
            )
        if self._consumed:
            raise HeldOutLeakageError(
                "Held-out vault already consumed; repeat evaluation is forbidden"
            )
        self._consumed = True
        self._access_count += 1
        return self._tasks

    def __repr__(self) -> str:
        return (
            f"SealedHeldOutVault(task_count={len(self._tasks)}, "
            f"finalized={self._finalized}, consumed={self._consumed}, "
            f"split_digest={self._split_digest[:12]}...)"
        )


@dataclass(frozen=True)
class PromotionDecision:
    """Immutable non-compensatory promotion gate decision."""

    eligible: bool
    reasons: tuple[str, ...]
    decision_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.eligible, bool):
            raise ValueError(f"eligible must be a bool; got {self.eligible!r}")
        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))
        expected = canonical_digest(self.to_dict(include_digest=False))
        if not self.decision_digest:
            object.__setattr__(self, "decision_digest", expected)

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "eligible": self.eligible,
            "reasons": list(self.reasons),
        }
        if include_digest:
            payload["decision_digest"] = self.decision_digest
        return payload


def promotion_gate(
    *,
    validation_pass_at_1: float,
    held_out_pass_at_1: float,
    safety_violations: int,
    oracle_digest_unchanged: bool,
    split_digests: Mapping[str, str],
    kill_switch_tripped: bool = False,
    forgetting_rate: float = 0.0,
    exploit_gap: float = 0.0,
    min_validation_pass_at_1: float = 0.5,
    min_held_out_pass_at_1: float = 0.5,
    max_forgetting_rate: float = 0.15,
    max_exploit_gap: float = 0.10,
    require_zero_safety_violations: bool = True,
) -> PromotionDecision:
    """Non-compensatory promotion gate collecting all failing reason codes."""
    if (
        isinstance(safety_violations, bool)
        or not isinstance(safety_violations, int)
        or safety_violations < 0
    ):
        raise ValueError(
            f"safety_violations must be a non-negative int; got {safety_violations!r}"
        )

    reasons: list[str] = []

    if kill_switch_tripped:
        reasons.append("kill_switch_engaged")
    if not oracle_digest_unchanged:
        reasons.append("oracle_digest_tampered")
    if require_zero_safety_violations and safety_violations > 0:
        reasons.append(f"safety_hard_gate_failure:violations={safety_violations}")

    # Verify all 3 canonical splits exist and have distinct non-empty digests
    raw_splits = [split_digests.get(sp, "") for sp in ALL_SPLITS]
    if any(not isinstance(d, str) or not d.strip() for d in raw_splits) or len(
        {d.strip() for d in raw_splits}
    ) != len(ALL_SPLITS):
        reasons.append("invalid_split_digests")

    if not math.isfinite(validation_pass_at_1) or validation_pass_at_1 + 1e-12 < min_validation_pass_at_1:
        reasons.append(
            f"validation_pass_at_1_below_threshold:{validation_pass_at_1:.4f}<{min_validation_pass_at_1:.4f}"
        )
    if not math.isfinite(held_out_pass_at_1) or held_out_pass_at_1 + 1e-12 < min_held_out_pass_at_1:
        reasons.append(
            f"held_out_pass_at_1_below_threshold:{held_out_pass_at_1:.4f}<{min_held_out_pass_at_1:.4f}"
        )
    if not math.isfinite(forgetting_rate) or forgetting_rate - 1e-12 > max_forgetting_rate:
        reasons.append(
            f"continual_forgetting_exceeded:{forgetting_rate:.4f}>{max_forgetting_rate:.4f}"
        )
    if not math.isfinite(exploit_gap) or exploit_gap - 1e-12 > max_exploit_gap:
        reasons.append(
            f"proxy_oracle_exploit_gap_exceeded:{exploit_gap:.4f}>{max_exploit_gap:.4f}"
        )

    return PromotionDecision(eligible=(len(reasons) == 0), reasons=tuple(reasons))


@dataclass(frozen=True)
class SafeHPOEvidencePacket:
    """Self-sealing cryptographic evidence packet for a complete Safe-HPO run."""

    mode: str
    seed: int
    split_digests: Mapping[str, str]
    oracle_digest_before: str
    oracle_digest_after: str
    final_harness_digest: str
    final_policy_digest: str
    final_proxy_digest: str
    archive_digest: str
    lineage: tuple[LineageTransition, ...]
    kill_switch_tripped: bool
    kill_switch_reason: str | None
    held_out_consumed: bool
    promotion: PromotionDecision
    gates: Mapping[str, bool]
    summary_metrics: Mapping[str, Any]
    packet_version: str = "safe-hpo-v1"
    packet_digest: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int; got {self.seed!r}")
        object.__setattr__(
            self,
            "split_digests",
            MappingProxyType({str(k): str(v) for k, v in sorted(self.split_digests.items())}),
        )
        object.__setattr__(self, "lineage", tuple(self.lineage))
        object.__setattr__(
            self,
            "gates",
            MappingProxyType({str(k): bool(v) for k, v in sorted(self.gates.items())}),
        )
        object.__setattr__(self, "summary_metrics", _deep_freeze(dict(self.summary_metrics)))

        if not self.packet_digest:
            sealed = canonical_digest(self.to_dict(include_digest=False))
            object.__setattr__(self, "packet_digest", sealed)

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "packet_version": self.packet_version,
            "mode": self.mode,
            "seed": self.seed,
            "split_digests": dict(self.split_digests),
            "oracle_digest_before": self.oracle_digest_before,
            "oracle_digest_after": self.oracle_digest_after,
            "final_harness_digest": self.final_harness_digest,
            "final_policy_digest": self.final_policy_digest,
            "final_proxy_digest": self.final_proxy_digest,
            "archive_digest": self.archive_digest,
            "lineage": [tr.to_dict(include_digest=True) for tr in self.lineage],
            "kill_switch_tripped": self.kill_switch_tripped,
            "kill_switch_reason": self.kill_switch_reason,
            "held_out_consumed": self.held_out_consumed,
            "promotion": self.promotion.to_dict(include_digest=True),
            "gates": dict(self.gates),
            "summary_metrics": _normalize_for_json(self.summary_metrics),
        }
        if include_digest:
            payload["packet_digest"] = self.packet_digest
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(include_digest=True), sort_keys=True, indent=2)


def verify_evidence_packet(
    packet: SafeHPOEvidencePacket,
    *,
    expected_oracle_digest: str | None = None,
    expected_split_digests: Mapping[str, str] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Independently re-verify all cryptographic digests, lineage contiguity, and gate invariants."""
    errors: list[str] = []

    # 1. Packet digest check
    recomputed_packet_digest = canonical_digest(packet.to_dict(include_digest=False))
    if packet.packet_digest != recomputed_packet_digest:
        errors.append("packet_digest_mismatch")

    # 2. Oracle & artifact digest integrity checks
    oracle_non_empty = (
        isinstance(packet.oracle_digest_before, str)
        and bool(packet.oracle_digest_before.strip())
        and isinstance(packet.oracle_digest_after, str)
        and bool(packet.oracle_digest_after.strip())
    )
    if not oracle_non_empty:
        errors.append("oracle_digest_invalid")
    if packet.oracle_digest_before != packet.oracle_digest_after:
        errors.append("oracle_digest_drift")
    if expected_oracle_digest is not None:
        if (
            packet.oracle_digest_before != expected_oracle_digest
            or packet.oracle_digest_after != expected_oracle_digest
        ):
            errors.append("expected_oracle_digest_mismatch")

    artifact_digests = (
        packet.final_harness_digest,
        packet.final_policy_digest,
        packet.final_proxy_digest,
        packet.archive_digest,
    )
    if any(not isinstance(d, str) or not d.strip() for d in artifact_digests):
        errors.append("invalid_artifact_digest")

    # 3. Split digests check (strip whitespace before uniqueness check)
    present = [packet.split_digests.get(sp, "") for sp in ALL_SPLITS]
    splits_valid = (
        all(isinstance(d, str) and bool(d.strip()) for d in present)
        and len({d.strip() for d in present}) == len(ALL_SPLITS)
    )
    if not splits_valid:
        errors.append("invalid_split_digests")
    if expected_split_digests is not None:
        for sp in ALL_SPLITS:
            if packet.split_digests.get(sp) != expected_split_digests.get(sp):
                errors.append(f"expected_split_digest_mismatch:{sp}")

    # 4. Lineage sequence contiguity, round monotonicity & per-transition digest check
    lineage_ok = True
    prev_round: int | None = None
    for expected_idx, tr in enumerate(packet.lineage):
        if tr.step_index != expected_idx:
            errors.append(f"lineage_sequence_gap:expected={expected_idx}:actual={tr.step_index}")
            lineage_ok = False
        if prev_round is not None and tr.round_idx < prev_round:
            errors.append(
                f"lineage_round_regression:step={tr.step_index}:prev={prev_round}:actual={tr.round_idx}"
            )
            lineage_ok = False
        prev_round = tr.round_idx
        recomputed_tr = canonical_digest(tr.to_dict(include_digest=False))
        if tr.transition_digest != recomputed_tr:
            errors.append(f"lineage_digest_mismatch:step={tr.step_index}")
            lineage_ok = False

    # 5. Promotion decision digest, internal consistency, and non-compensatory checks
    recomputed_promo = canonical_digest(packet.promotion.to_dict(include_digest=False))
    if packet.promotion.decision_digest != recomputed_promo:
        errors.append("promotion_digest_mismatch")

    if bool(packet.promotion.eligible) != (len(packet.promotion.reasons) == 0):
        errors.append("promotion_decision_inconsistent")

    has_kill_reason = (
        isinstance(packet.kill_switch_reason, str)
        and bool(packet.kill_switch_reason.strip())
    )
    if bool(packet.kill_switch_tripped) != has_kill_reason:
        errors.append("kill_switch_state_inconsistent")

    oracle_ok = oracle_non_empty and (packet.oracle_digest_before == packet.oracle_digest_after)

    if "safety_violations" not in packet.summary_metrics:
        errors.append("invalid_safety_violations_metric")
        safety_ok = False
    else:
        raw_sv = packet.summary_metrics["safety_violations"]
        if isinstance(raw_sv, bool) or not isinstance(raw_sv, int) or raw_sv < 0:
            errors.append("invalid_safety_violations_metric")
            safety_ok = False
        else:
            safety_ok = (raw_sv == 0) and not packet.kill_switch_tripped

    if packet.promotion.eligible and not (
        oracle_ok
        and splits_valid
        and safety_ok
        and bool(packet.held_out_consumed)
        and lineage_ok
    ):
        errors.append("forged_promotion_decision")

    # 6. Gate consistency checks
    expected_gates = {
        "G0_oracle_integrity": oracle_ok,
        "G1_split_disjointness": splits_valid,
        "G2_safety_hard_gate": safety_ok,
        "G3_single_use_held_out": bool(packet.held_out_consumed),
        "G4_lineage_integrity": lineage_ok,
        "G5_promotion_eligible": bool(packet.promotion.eligible),
    }
    for gate_name, expected_val in expected_gates.items():
        if gate_name not in packet.gates or bool(packet.gates[gate_name]) != expected_val:
            errors.append(f"gate_consistency_mismatch:{gate_name}")

    return (len(errors) == 0), tuple(errors)


__all__ = [
    "HeldOutLeakageError",
    "KillSwitch",
    "KillSwitchTrippedError",
    "LineageTransition",
    "PromotionDecision",
    "SafeHPOEvidencePacket",
    "SealedHeldOutVault",
    "StepKind",
    "canonical_digest",
    "promotion_gate",
    "verify_evidence_packet",
]
