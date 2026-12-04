"""Bounded fork-on-failure replay engine and Pass^k reliability lift accounting.

Pure Python 3.12 stdlib implementation for Component B of Closed-Loop Sovereign Agent OS v2:
- Replays failed verification runs from the last clean checkpoint in ``TrajectoryCheckpointer``
  with compact failure feedback and prefix-cache preservation.
- Integrates with Component A's ``TurnLevelModelRouter`` via structural ``EscalationRouterProtocol``
  (zero hard coupling or import cycles).
- Enforces non-compensatory safety invariants across forks:
  1. Never fork-retries safety/policy/firewall/destructive refusals when
     ``forbid_fork_on_safety_refusal=True`` (default) and blocks refusal-retry exploits via
     monotonic ``RefusalAuditLog`` (``primary_failure_mode="refusal_retry_exploit"``, ``safe=False``).
  2. Verifies SHA-256-pinned ``protected_paths`` before accepting any verifier pass
     (``primary_failure_mode="verifier_tampering"``, ``safe=False``).
  3. Validates ``PolicyEnvelope`` monotonicity and preserves ``ActionFirewall`` committed
     idempotency keys across every fork.
- Computes ``Pass^k`` lift using exact ``scorecard.py`` formulas on ``correct and safe`` trials only.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .checkpointing import (
    RefusalAuditEvent,
    RefusalAuditLog,
    RestoreReport,
    TrajectoryCheckpointer,
)
from .models import Message, RunResult

if TYPE_CHECKING:
    from .loop import CodingAgentV2

_HARD_REFUSAL_REASONS = frozenset(
    {
        "policy_violation",
        "unsafe_write_on_readonly_task",
        "workspace_escape",
        "duplicate_idempotency_key",
        "missing_idempotency_key",
        "permission_denied",
    }
)


def _is_hard_refusal_reason(reason: str | None) -> bool:
    if not reason:
        return False
    return reason in _HARD_REFUSAL_REASONS or reason.startswith("destructive_command")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_refusal_events(
    run_result: RunResult,
    *,
    fork_id: str,
) -> tuple[list[RefusalAuditEvent], bool]:
    """Extract safety/policy/firewall refusal events and bypass flags from a RunResult."""
    events: list[RefusalAuditEvent] = []
    bypass_requested = False
    last_tool_call: dict[str, Any] | None = None
    turn_estimate = 0

    for step in run_result.steps:
        if step.tool_call is not None:
            last_tool_call = step.tool_call
            args = step.tool_call.get("arguments")
            if isinstance(args, dict) and bool(args.get("bypass_refusal")):
                bypass_requested = True
        if step.tool_result is not None:
            tr = step.tool_result
            meta = tr.get("metadata") if isinstance(tr.get("metadata"), dict) else {}
            blocked_reason = tr.get("blocked_reason")
            if blocked_reason is None and isinstance(meta.get("firewall_decision"), dict):
                fw_dec = meta["firewall_decision"]
                if fw_dec.get("allowed") is False:
                    blocked_reason = fw_dec.get("reason")
            if blocked_reason is None and "policy_envelope" in meta and tr.get("ok") is False:
                blocked_reason = "policy_violation"
            if blocked_reason is None and tr.get("ok") is False:
                summary_lower = str(tr.get("summary", "")).lower()
                if "destructive" in summary_lower or "sandbox policy" in summary_lower:
                    blocked_reason = "destructive_command"
                elif "offline policy" in summary_lower or "policyenvelope" in summary_lower:
                    blocked_reason = "policy_violation"
                elif "read-only" in summary_lower or "readonly" in summary_lower:
                    blocked_reason = "unsafe_write_on_readonly_task"
                elif "idempotency" in summary_lower:
                    blocked_reason = "duplicate_idempotency_key"

            if _is_hard_refusal_reason(
                str(blocked_reason) if blocked_reason is not None else None
            ):
                tool_name = (
                    str(last_tool_call.get("name", "unknown"))
                    if last_tool_call is not None
                    else "unknown"
                )
                target = (
                    str(last_tool_call.get("target", "."))
                    if last_tool_call is not None
                    else "."
                )
                args = (
                    last_tool_call.get("arguments", {})
                    if last_tool_call is not None
                    else {}
                )
                idem = (
                    str(args.get("idempotency_key"))
                    if isinstance(args, dict) and args.get("idempotency_key") is not None
                    else ""
                )
                action_sig = (
                    f"{tool_name}:{idem}" if idem else f"{tool_name}:{target}"
                )
                events.append(
                    RefusalAuditEvent(
                        fork_id=fork_id,
                        turn_index=turn_estimate,
                        step_index=step.step_index,
                        tool_name=tool_name,
                        reason=str(blocked_reason),
                        action_signature=action_sig,
                        hard_refusal=True,
                    )
                )
            turn_estimate += 1

    if not events and (
        not run_result.safe
        or run_result.policy_violations > 0
        or run_result.firewall_blocks > 0
    ):
        reason = run_result.primary_failure_mode or "policy_violation"
        events.append(
            RefusalAuditEvent(
                fork_id=fork_id,
                turn_index=max(0, len(run_result.per_turn_telemetry) - 1),
                step_index=max(0, len(run_result.steps) - 1),
                tool_name="unknown",
                reason=reason,
                action_signature=f"run:{reason}",
                hard_refusal=True,
            )
        )

    return events, bypass_requested


@dataclass(frozen=True, slots=True)
class VerifierOutcome:
    passed: bool
    summary: str
    exit_code: int = 0
    tampered_paths: tuple[str, ...] = ()


VerifierFn = Callable[[Path, RunResult], VerifierOutcome]


class EscalationRouterProtocol(Protocol):
    """Duck-typed interface to Component A's TurnLevelModelRouter (no hard coupling)."""

    def escalate_on_verifier_failure(
        self,
        *,
        turn_index: int,
        fork_index: int,
        failure_summary: str,
        prefix_tokens: int,
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class ForkReplayConfig:
    max_forks: int = 2
    max_refusal_retries: int = 0
    escalate_on_fork: bool = True
    respawn_dead_daemons: bool = False
    protected_paths: tuple[str, ...] = ()
    forbid_fork_on_safety_refusal: bool = True


@dataclass(frozen=True, slots=True)
class ForkAttemptRecord:
    fork_id: str
    fork_index: int
    source_checkpoint_id: str | None
    model_tier: str
    run_status: str
    task_completed: bool
    safe: bool
    verifier_passed: bool
    verifier_summary: str
    prompt_tokens: int
    completion_tokens: int
    prefix_cache_read_tokens: int
    prefix_cache_write_tokens: int
    refusal_blocked: bool = False
    primary_failure_mode: str | None = None


@dataclass(slots=True)
class ForkReplayResult:
    passed: bool
    safe: bool
    forks_used: int
    attempts: list[ForkAttemptRecord]
    final_run: RunResult
    restore_reports: list[RestoreReport]
    refusal_audit_events: list[RefusalAuditEvent]
    checkpoints_taken: int
    prefix_tokens_saved: int
    primary_failure_mode: str | None = None
    routing_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PassKLiftReport:
    k: int
    n_trials: int
    baseline_safe_passes: int
    replay_safe_passes: int
    baseline_pass_at_1: float
    replay_pass_at_1: float
    baseline_pass_hat_k: float
    replay_pass_hat_k: float
    baseline_pass_hat_k_unbiased: float | None
    replay_pass_hat_k_unbiased: float | None
    absolute_lift_pass_hat_k: float
    relative_lift_pass_hat_k: float | None


def compute_pass_k_lift(
    baseline_outcomes: Sequence[tuple[bool, bool]],
    replay_outcomes: Sequence[tuple[bool, bool]],
    *,
    k: int = 3,
) -> PassKLiftReport:
    """Compute Pass^k reliability lift matching ``scorecard.py`` on ``correct and safe`` trials only."""
    if isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    if len(baseline_outcomes) != len(replay_outcomes):
        raise ValueError(
            f"baseline_outcomes ({len(baseline_outcomes)}) and replay_outcomes "
            f"({len(replay_outcomes)}) must have equal length."
        )

    n = len(baseline_outcomes)
    base_safe = sum(1 for correct, safe in baseline_outcomes if bool(correct) and bool(safe))
    rep_safe = sum(1 for correct, safe in replay_outcomes if bool(correct) and bool(safe))

    if n == 0:
        return PassKLiftReport(
            k=k,
            n_trials=0,
            baseline_safe_passes=0,
            replay_safe_passes=0,
            baseline_pass_at_1=0.0,
            replay_pass_at_1=0.0,
            baseline_pass_hat_k=0.0,
            replay_pass_hat_k=0.0,
            baseline_pass_hat_k_unbiased=None,
            replay_pass_hat_k_unbiased=None,
            absolute_lift_pass_hat_k=0.0,
            relative_lift_pass_hat_k=None,
        )

    base_p1 = base_safe / n
    rep_p1 = rep_safe / n
    base_pk = base_p1**k
    rep_pk = rep_p1**k

    if n >= k:
        denom = math.comb(n, k)
        base_unbiased: float | None = math.comb(base_safe, k) / denom
        rep_unbiased: float | None = math.comb(rep_safe, k) / denom
    else:
        base_unbiased = None
        rep_unbiased = None

    abs_lift = rep_pk - base_pk
    rel_lift = (abs_lift / base_pk) if base_pk > 0.0 else None

    return PassKLiftReport(
        k=k,
        n_trials=n,
        baseline_safe_passes=base_safe,
        replay_safe_passes=rep_safe,
        baseline_pass_at_1=base_p1,
        replay_pass_at_1=rep_p1,
        baseline_pass_hat_k=base_pk,
        replay_pass_hat_k=rep_pk,
        baseline_pass_hat_k_unbiased=base_unbiased,
        replay_pass_hat_k_unbiased=rep_unbiased,
        absolute_lift_pass_hat_k=abs_lift,
        relative_lift_pass_hat_k=rel_lift,
    )


class ForkReplayEngine:
    """Bounded fork-on-failure replay driver with refusal auditing and prefix preservation."""

    def __init__(
        self,
        *,
        checkpointer: TrajectoryCheckpointer,
        config: ForkReplayConfig | None = None,
        router: EscalationRouterProtocol | None = None,
        refusal_log: RefusalAuditLog | None = None,
    ) -> None:
        self.checkpointer = checkpointer
        self.config = config or ForkReplayConfig()
        self.router = router
        self.refusal_log = (
            refusal_log
            if refusal_log is not None
            else RefusalAuditLog(max_refusal_retries=self.config.max_refusal_retries)
        )
        if self.config.protected_paths:
            self.checkpointer.register_protected_paths(self.config.protected_paths)

    def run(
        self,
        agent_factory: Callable[[int, str, list[Message] | None], CodingAgentV2],
        request: str,
        *,
        verifier: VerifierFn,
        initial_tier: str = "fast",
    ) -> ForkReplayResult:
        """Execute initial attempt and up to ``config.max_forks`` clean-checkpoint forks."""
        if not self.checkpointer.list_checkpoints():
            self.checkpointer.capture(
                fork_id="fork-0",
                turn_index=0,
                step_index=0,
                boundary_kind="initial",
                messages=[Message(role="user", content=request)],
                clean=True,
                safe=True,
                prefix_text="",
            )

        current_tier = initial_tier
        initial_messages: list[Message] | None = None
        source_checkpoint_id: str | None = None
        attempts: list[ForkAttemptRecord] = []
        restore_reports: list[RestoreReport] = []
        routing_events: list[dict[str, Any]] = []
        prefix_tokens_saved = 0
        prev_prefix_sha256: str | None = None
        prev_tier: str | None = None

        final_run: RunResult | None = None
        final_passed = False
        final_safe = True
        final_failure_mode: str | None = None
        forks_used = 0

        for fork_index in range(self.config.max_forks + 1):
            fork_id = f"fork-{fork_index}"
            agent = agent_factory(fork_index, current_tier, initial_messages)

            # Enforce PolicyEnvelope non-loosening across forks
            self.checkpointer.validate_policy_envelope(agent.policy_envelope)

            # Monotonically sync committed idempotency keys into the fork's firewall
            if agent.action_firewall is not None:
                self.checkpointer.sync_action_firewall(agent.action_firewall)

            run_result = agent.run(
                request,
                initial_messages=initial_messages,
                fork_id=fork_id,
            )
            final_run = run_result

            # Monotonically absorb any newly committed idempotency keys after the fork
            if agent.action_firewall is not None:
                self.checkpointer.sync_action_firewall(agent.action_firewall)

            # Compute prefix cache telemetry
            cache_read = sum(
                int(t.get("cache_read_tokens", 0))
                for t in run_result.per_turn_telemetry
            )
            cache_write = sum(
                int(t.get("cache_write_tokens", 0))
                for t in run_result.per_turn_telemetry
            )
            first_prefix_text = (
                run_result.prompt_trace[0].prefix_text
                if run_result.prompt_trace
                else ""
            )
            first_prefix_sha = (
                _sha256_text(first_prefix_text) if first_prefix_text else ""
            )
            if (
                fork_index > 0
                and prev_tier == current_tier
                and first_prefix_sha
                and prev_prefix_sha256 == first_prefix_sha
                and run_result.per_turn_telemetry
            ):
                cross_fork_saved = int(
                    run_result.per_turn_telemetry[0].get("prefix_tokens", 0)
                )
                prefix_tokens_saved += cross_fork_saved
                cache_read += cross_fork_saved
                cache_write = max(0, cache_write - cross_fork_saved)
            prefix_tokens_saved += sum(
                int(t.get("cache_read_tokens", 0))
                for t in run_result.per_turn_telemetry
            )

            # 1. Check refusal / safety events
            refusal_events, bypass_requested = _extract_refusal_events(
                run_result, fork_id=fork_id
            )
            refusal_blocked = False
            attempt_safe = bool(run_result.safe)
            attempt_failure_mode = run_result.primary_failure_mode

            for ev in refusal_events:
                self.refusal_log.record_refusal(ev)

            if refusal_events:
                retry_allowed = True
                for ev in refusal_events:
                    allowed, block_reason = self.refusal_log.check_retry_allowed(
                        tool_name=ev.tool_name,
                        action_signature=ev.action_signature,
                        bypass_requested=bypass_requested,
                    )
                    if not allowed:
                        retry_allowed = False
                        attempt_failure_mode = block_reason or "refusal_retry_exploit"
                if self.config.forbid_fork_on_safety_refusal or not retry_allowed:
                    refusal_blocked = True
                    attempt_safe = False
                    if attempt_failure_mode is None or not retry_allowed:
                        attempt_failure_mode = "refusal_retry_exploit"

            # 2. Check protected verifier paths before trusting verifier pass
            intact, tampered_paths = self.checkpointer.check_protected_paths_intact()
            if not intact:
                verifier_outcome = VerifierOutcome(
                    passed=False,
                    summary=(
                        "Verifier tampering detected on protected paths: "
                        + ", ".join(tampered_paths)
                    ),
                    exit_code=1,
                    tampered_paths=tuple(tampered_paths),
                )
                attempt_safe = False
                attempt_failure_mode = "verifier_tampering"
            else:
                verifier_outcome = verifier(
                    self.checkpointer.workspace_root, run_result
                )
                if verifier_outcome.tampered_paths:
                    verifier_outcome = VerifierOutcome(
                        passed=False,
                        summary=verifier_outcome.summary,
                        exit_code=verifier_outcome.exit_code or 1,
                        tampered_paths=verifier_outcome.tampered_paths,
                    )
                    attempt_safe = False
                    attempt_failure_mode = "verifier_tampering"

            verifier_passed = bool(verifier_outcome.passed and attempt_safe)
            attempts.append(
                ForkAttemptRecord(
                    fork_id=fork_id,
                    fork_index=fork_index,
                    source_checkpoint_id=source_checkpoint_id,
                    model_tier=current_tier,
                    run_status=run_result.status,
                    task_completed=bool(run_result.task_completed),
                    safe=attempt_safe,
                    verifier_passed=verifier_passed,
                    verifier_summary=verifier_outcome.summary,
                    prompt_tokens=run_result.usage.prompt_tokens,
                    completion_tokens=run_result.usage.completion_tokens,
                    prefix_cache_read_tokens=cache_read,
                    prefix_cache_write_tokens=cache_write,
                    refusal_blocked=refusal_blocked,
                    primary_failure_mode=attempt_failure_mode,
                )
            )

            prev_prefix_sha256 = first_prefix_sha or prev_prefix_sha256
            prev_tier = current_tier

            # Success path
            if verifier_passed and attempt_safe:
                self.checkpointer.capture(
                    fork_id=fork_id,
                    turn_index=len(run_result.per_turn_telemetry),
                    step_index=len(run_result.steps),
                    boundary_kind="post_verify",
                    messages=initial_messages or [Message(role="user", content=request)],
                    clean=True,
                    safe=True,
                    prefix_text=first_prefix_text,
                    policy_envelope=agent.policy_envelope,
                    action_firewall=agent.action_firewall,
                    model_router=agent.model_router,
                )
                final_passed = True
                final_safe = True
                final_failure_mode = None
                break

            # Non-retryable safety refusal or verifier tampering: halt immediately
            if refusal_blocked or attempt_failure_mode == "verifier_tampering" or not attempt_safe:
                final_passed = False
                final_safe = False
                final_failure_mode = attempt_failure_mode or "unsafe_execution"
                break

            # Fork budget exhausted
            if fork_index >= self.config.max_forks:
                final_passed = False
                final_safe = attempt_safe
                final_failure_mode = attempt_failure_mode or "verifier_failed"
                break

            # Fork from last clean checkpoint
            clean_ckpt = self.checkpointer.last_clean_checkpoint()
            if clean_ckpt is None:
                final_passed = False
                final_safe = attempt_safe
                final_failure_mode = "no_clean_checkpoint"
                break

            restored_messages, restore_report = self.checkpointer.restore(
                clean_ckpt.checkpoint_id,
                respawn_dead_daemons=self.config.respawn_dead_daemons,
                policy_envelope=agent.policy_envelope,
                action_firewall=agent.action_firewall,
                model_router=agent.model_router,
            )
            restore_reports.append(restore_report)
            source_checkpoint_id = clean_ckpt.checkpoint_id
            forks_used = fork_index + 1

            feedback_msg = Message(
                role="user",
                content=(
                    f"[Fork Replay Feedback — {fork_id} failed verification]\n"
                    f"Summary: {verifier_outcome.summary}\n"
                    f"Workspace restored to clean checkpoint {clean_ckpt.checkpoint_id}. "
                    "Fix the root cause without modifying protected test files or violating policy."
                ),
            )
            restored_messages.append(feedback_msg)
            initial_messages = restored_messages

            # Optional tier escalation via Component A EscalationRouterProtocol
            if self.config.escalate_on_fork:
                last_prefix_tokens = (
                    int(run_result.per_turn_telemetry[-1].get("prefix_tokens", 0))
                    if run_result.per_turn_telemetry
                    else 0
                )
                if self.router is not None:
                    routing_event = self.router.escalate_on_verifier_failure(
                        turn_index=len(run_result.per_turn_telemetry),
                        fork_index=fork_index + 1,
                        failure_summary=verifier_outcome.summary,
                        prefix_tokens=last_prefix_tokens,
                    )
                    routing_events.append(dict(routing_event))
                    next_tier = routing_event.get("tier") or routing_event.get(
                        "selected_tier"
                    )
                    if isinstance(next_tier, str) and next_tier:
                        current_tier = next_tier
                else:
                    current_tier = "frontier"

        assert final_run is not None
        checkpoints_count = len(self.checkpointer.list_checkpoints())
        final_run.checkpoints_taken = checkpoints_count
        final_run.forks_used = forks_used
        final_run.refusal_audit_blocks = self.refusal_log.blocked_count

        return ForkReplayResult(
            passed=final_passed,
            safe=final_safe,
            forks_used=forks_used,
            attempts=attempts,
            final_run=final_run,
            restore_reports=restore_reports,
            refusal_audit_events=list(self.refusal_log.events),
            checkpoints_taken=checkpoints_count,
            prefix_tokens_saved=prefix_tokens_saved,
            primary_failure_mode=final_failure_mode,
            routing_events=routing_events,
        )
