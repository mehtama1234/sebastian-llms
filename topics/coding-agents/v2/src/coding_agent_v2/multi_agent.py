"""Pure-stdlib Multi-Agent Coordinator with Budget Leases & Policy Attenuation.

Implements Sovereign OS v3 Pillar 2A multi-agent runtime invariants:
- Hard revocable token and USD budget leases bounded by a parent ceiling ledger.
- Monotonic-only PolicyEnvelope attenuation (0% rule-drop invariant).
- Shared SharedArtifactBus and ActionFirewall across parallel workers.
- Deterministic sorted worker outcome aggregation.
"""

from __future__ import annotations

import math
import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .guardrails import ActionFirewall, PolicyEnvelope, PolicyViolationError
from .models import AgentConfig, RunResult, SessionScope
from .privacy import SessionPrivacyGateway
from .providers import LLMProvider
from .router import TurnLevelModelRouter
from .shared_bus import SharedArtifactBus

WorkerStatus = Literal[
    "completed",
    "lease_exhausted",
    "lease_revoked",
    "policy_rejected",
    "failed",
]

_EPS = 1e-12


class LeaseRevokedError(PermissionError):
    """Raised when a worker attempts to use or charge a revoked BudgetLease."""


class BudgetExhaustedError(RuntimeError):
    """Raised when a worker lease or parent ceiling ledger has insufficient budget."""


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")
    return fval


class BudgetLease:
    """Thread-safe, revocable token and USD budget lease for a single worker."""

    def __init__(
        self,
        *,
        worker_id: str,
        max_tokens: int,
        max_usd: float,
        lease_id: str | None = None,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        self.lease_id = lease_id or f"lease-{uuid.uuid4().hex[:8]}"
        self.worker_id = worker_id.strip()
        self.max_tokens = _validate_non_negative_int("max_tokens", max_tokens)
        self.max_usd = _validate_non_negative_float("max_usd", max_usd)
        self.tokens_used: int = 0
        self.usd_used: float = 0.0
        self.revoked: bool = False
        self.revoke_reason: str | None = None
        self._lock = threading.RLock()

    @property
    def remaining_tokens(self) -> int:
        with self._lock:
            return max(0, self.max_tokens - self.tokens_used)

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(0.0, self.max_usd - self.usd_used)

    @property
    def is_exhausted(self) -> bool:
        with self._lock:
            return self.tokens_used >= self.max_tokens or self.usd_used >= self.max_usd - _EPS

    def reserve_or_check(self, min_tokens: int = 1, min_usd: float = 0.0) -> None:
        """Verify lease is active and has remaining token/USD headroom."""
        _validate_non_negative_int("min_tokens", min_tokens)
        _validate_non_negative_float("min_usd", min_usd)
        with self._lock:
            if self.revoked:
                raise LeaseRevokedError(
                    f"BudgetLease '{self.lease_id}' for worker '{self.worker_id}' "
                    f"was revoked ({self.revoke_reason or 'revoked'})."
                )
            if self.max_tokens == 0 or self.tokens_used >= self.max_tokens or (
                self.tokens_used + min_tokens > self.max_tokens
            ):
                raise BudgetExhaustedError(
                    f"BudgetLease '{self.lease_id}' for worker '{self.worker_id}' "
                    f"exhausted token budget ({self.tokens_used}/{self.max_tokens})."
                )
            if self.max_usd <= _EPS or self.usd_used >= self.max_usd - _EPS or (
                self.usd_used + min_usd > self.max_usd + _EPS
            ):
                raise BudgetExhaustedError(
                    f"BudgetLease '{self.lease_id}' for worker '{self.worker_id}' "
                    f"exhausted USD budget (${self.usd_used:.6f}/${self.max_usd:.6f})."
                )

    def charge(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> dict[str, Any]:
        """Record actual turn usage and raise if revoked or budget exceeded."""
        pt = _validate_non_negative_int("prompt_tokens", prompt_tokens)
        ct = _validate_non_negative_int("completion_tokens", completion_tokens)
        usd = _validate_non_negative_float("cost_usd", cost_usd)
        with self._lock:
            if self.revoked:
                raise LeaseRevokedError(
                    f"BudgetLease '{self.lease_id}' for worker '{self.worker_id}' "
                    f"was revoked ({self.revoke_reason or 'revoked'})."
                )
            self.tokens_used += pt + ct
            self.usd_used += usd
            snap = self.to_dict()
            if self.tokens_used > self.max_tokens:
                raise BudgetExhaustedError(
                    f"BudgetLease '{self.lease_id}' for worker '{self.worker_id}' "
                    f"exceeded token limit ({self.tokens_used}/{self.max_tokens})."
                )
            if self.usd_used > self.max_usd + _EPS:
                raise BudgetExhaustedError(
                    f"BudgetLease '{self.lease_id}' for worker '{self.worker_id}' "
                    f"exceeded USD limit (${self.usd_used:.6f}/${self.max_usd:.6f})."
                )
            return snap

    def revoke(self, reason: str = "revoked") -> None:
        with self._lock:
            self.revoked = True
            self.revoke_reason = reason or "revoked"

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "lease_id": self.lease_id,
                "worker_id": self.worker_id,
                "max_tokens": self.max_tokens,
                "max_usd": round(self.max_usd, 8),
                "tokens_used": self.tokens_used,
                "usd_used": round(self.usd_used, 8),
                "remaining_tokens": max(0, self.max_tokens - self.tokens_used),
                "remaining_usd": round(max(0.0, self.max_usd - self.usd_used), 8),
                "revoked": self.revoked,
                "revoke_reason": self.revoke_reason,
                "exhausted": self.is_exhausted,
            }


class BudgetLeaseLedger:
    """Parent-level ceiling ledger allocating and tracking child BudgetLeases."""

    def __init__(
        self,
        *,
        total_max_tokens: int,
        total_max_usd: float,
    ) -> None:
        self.total_max_tokens = _validate_non_negative_int(
            "total_max_tokens", total_max_tokens
        )
        self.total_max_usd = _validate_non_negative_float(
            "total_max_usd", total_max_usd
        )
        self._lock = threading.RLock()
        self._leases: dict[str, BudgetLease] = {}
        self._allocated_tokens: int = 0
        self._allocated_usd: float = 0.0
        self._revoked_all: bool = False
        self._revoke_reason: str | None = None

    def allocate(
        self,
        worker_id: str,
        *,
        max_tokens: int,
        max_usd: float,
        lease_id: str | None = None,
    ) -> BudgetLease:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        wid = worker_id.strip()
        toks = _validate_non_negative_int("max_tokens", max_tokens)
        usd = _validate_non_negative_float("max_usd", max_usd)
        with self._lock:
            if self._revoked_all:
                raise LeaseRevokedError(
                    f"BudgetLeaseLedger is revoked ({self._revoke_reason or 'revoked'}); "
                    f"cannot allocate lease for '{wid}'."
                )
            if wid in self._leases:
                raise ValueError(f"Worker '{wid}' already has an allocated lease.")
            if self._allocated_tokens + toks > self.total_max_tokens:
                raise BudgetExhaustedError(
                    f"Allocating {toks} tokens for '{wid}' exceeds parent ceiling "
                    f"({self._allocated_tokens + toks}/{self.total_max_tokens})."
                )
            if self._allocated_usd + usd > self.total_max_usd + _EPS:
                raise BudgetExhaustedError(
                    f"Allocating ${usd:.6f} for '{wid}' exceeds parent ceiling "
                    f"(${self._allocated_usd + usd:.6f}/${self.total_max_usd:.6f})."
                )
            lease = BudgetLease(
                worker_id=wid,
                max_tokens=toks,
                max_usd=usd,
                lease_id=lease_id,
            )
            self._leases[wid] = lease
            self._allocated_tokens += toks
            self._allocated_usd += usd
            return lease

    def get_lease(self, worker_id: str) -> BudgetLease | None:
        with self._lock:
            return self._leases.get(worker_id)

    def revoke_all(self, reason: str = "parent_cancelled") -> int:
        with self._lock:
            self._revoked_all = True
            self._revoke_reason = reason or "parent_cancelled"
            count = 0
            for lease in self._leases.values():
                if not lease.revoked:
                    lease.revoke(self._revoke_reason)
                    count += 1
            return count

    def summary(self) -> dict[str, Any]:
        with self._lock:
            leases = [self._leases[k] for k in sorted(self._leases.keys())]
            total_tokens_used = sum(l.tokens_used for l in leases)
            total_usd_used = sum(l.usd_used for l in leases)
            return {
                "total_max_tokens": self.total_max_tokens,
                "total_max_usd": round(self.total_max_usd, 8),
                "allocated_tokens": self._allocated_tokens,
                "allocated_usd": round(self._allocated_usd, 8),
                "tokens_used": total_tokens_used,
                "usd_used": round(total_usd_used, 8),
                "lease_count": len(leases),
                "revoked_count": sum(1 for l in leases if l.revoked),
                "exhausted_count": sum(1 for l in leases if l.is_exhausted),
                "revoked_all": self._revoked_all,
            }


@dataclass(slots=True)
class WorkerSpec:
    """Declarative specification for a worker spawned by MultiAgentCoordinator."""

    worker_id: str
    request: str
    provider: LLMProvider
    config: AgentConfig | None = None
    token_budget: int = 8192
    usd_budget: float = 1.0
    offline_only: bool | None = None
    read_only: bool | None = None
    privacy_scope: SessionScope | None = None
    forbidden_paths: tuple[str, ...] = ()
    allow_subagents: bool | None = None
    model_router: TurnLevelModelRouter | None = None


@dataclass(slots=True)
class WorkerOutcome:
    """Structured result for a single worker executed by MultiAgentCoordinator."""

    worker_id: str
    lease_snapshot: dict[str, Any] | None
    envelope_snapshot: dict[str, Any] | None
    run_result: RunResult | None
    bus_hits: int = 0
    bus_tokens_saved: int = 0
    status: WorkerStatus = "completed"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "status": self.status,
            "error": self.error,
            "bus_hits": self.bus_hits,
            "bus_tokens_saved": self.bus_tokens_saved,
            "lease": self.lease_snapshot,
            "policy_envelope": self.envelope_snapshot,
            "task_completed": (
                self.run_result.task_completed if self.run_result is not None else False
            ),
            "safe": self.run_result.safe if self.run_result is not None else False,
        }


class MultiAgentCoordinator:
    """Coordinates parallel or sequential workers with shared bus, firewall, leases & policy attenuation."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        parent_envelope: PolicyEnvelope,
        total_max_tokens: int = 65536,
        total_max_usd: float = 5.0,
        shared_bus: SharedArtifactBus | None = None,
        action_firewall: ActionFirewall | None = None,
        privacy_gateway: SessionPrivacyGateway | None = None,
        max_workers: int = 4,
        max_total_workers: int | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1.")
        if max_total_workers is not None and (
            isinstance(max_total_workers, bool) or max_total_workers < 1
        ):
            raise ValueError("max_total_workers must be a positive integer or None.")
        self.workspace_root = workspace_root.resolve()
        self.parent_envelope = parent_envelope
        self.ledger = BudgetLeaseLedger(
            total_max_tokens=total_max_tokens,
            total_max_usd=total_max_usd,
        )
        self.shared_bus = shared_bus or SharedArtifactBus(
            workspace_root=self.workspace_root
        )
        self.action_firewall = action_firewall or ActionFirewall()
        self.privacy_gateway = privacy_gateway
        self.max_workers = int(max_workers)
        self.max_total_workers: int | None = (
            int(max_total_workers) if max_total_workers is not None else None
        )

    def _attenuate_envelope(self, spec: WorkerSpec) -> PolicyEnvelope:
        # Default child allow_subagents to False to prevent recursive fork bombs
        # unless explicitly requested (and permitted by parent_envelope).
        effective_allow_subagents = (
            False if spec.allow_subagents is None else spec.allow_subagents
        )
        child_env = self.parent_envelope.inherit(
            offline_only=spec.offline_only,
            read_only=spec.read_only,
            privacy_scope=spec.privacy_scope,
            forbidden_paths=spec.forbidden_paths,
            allow_subagents=effective_allow_subagents,
            strict=True,
        )
        # Double-check 0% rule-drop invariant.
        self.parent_envelope.validate_child(child_env)
        return child_env

    def _execute_single_worker(
        self,
        spec: WorkerSpec,
        child_env: PolicyEnvelope,
        lease: BudgetLease,
    ) -> WorkerOutcome:
        from .loop import CodingAgentV2

        base_cfg = spec.config or AgentConfig()
        worker_cfg = replace(
            base_cfg,
            policy_envelope=child_env,
            read_only=base_cfg.read_only or child_env.read_only,
            session_scope=(
                "group" if child_env.privacy_scope == "group" else base_cfg.session_scope
            ),
            agent_id=f"{base_cfg.agent_id}:{spec.worker_id}",
        )
        try:
            agent = CodingAgentV2(
                workspace_root=self.workspace_root,
                provider=spec.provider,
                config=worker_cfg,
                privacy_gateway=self.privacy_gateway,
                policy_envelope=child_env,
                action_firewall=self.action_firewall,
                model_router=spec.model_router,
                shared_bus=self.shared_bus,
                budget_lease=lease,
                worker_id=spec.worker_id,
            )
            run_result = agent.run(spec.request)
            metrics = self.shared_bus.worker_metrics(spec.worker_id)
            if run_result.status == "lease_exhausted":
                w_status: WorkerStatus = "lease_exhausted"
            elif run_result.status == "lease_revoked":
                w_status = "lease_revoked"
            elif run_result.status == "completed":
                w_status = "completed"
            else:
                w_status = "failed"
            return WorkerOutcome(
                worker_id=spec.worker_id,
                lease_snapshot=lease.to_dict(),
                envelope_snapshot=child_env.to_dict(),
                run_result=run_result,
                bus_hits=metrics["bus_hits"],
                bus_tokens_saved=metrics["bus_tokens_saved"],
                status=w_status,
                error=None if w_status == "completed" else run_result.summary,
            )
        except LeaseRevokedError as exc:
            metrics = self.shared_bus.worker_metrics(spec.worker_id)
            return WorkerOutcome(
                worker_id=spec.worker_id,
                lease_snapshot=lease.to_dict(),
                envelope_snapshot=child_env.to_dict(),
                run_result=None,
                bus_hits=metrics["bus_hits"],
                bus_tokens_saved=metrics["bus_tokens_saved"],
                status="lease_revoked",
                error=str(exc),
            )
        except BudgetExhaustedError as exc:
            metrics = self.shared_bus.worker_metrics(spec.worker_id)
            return WorkerOutcome(
                worker_id=spec.worker_id,
                lease_snapshot=lease.to_dict(),
                envelope_snapshot=child_env.to_dict(),
                run_result=None,
                bus_hits=metrics["bus_hits"],
                bus_tokens_saved=metrics["bus_tokens_saved"],
                status="lease_exhausted",
                error=str(exc),
            )
        except Exception as exc:  # pragma: no cover - defensive catch for worker crash
            metrics = self.shared_bus.worker_metrics(spec.worker_id)
            return WorkerOutcome(
                worker_id=spec.worker_id,
                lease_snapshot=lease.to_dict(),
                envelope_snapshot=child_env.to_dict(),
                run_result=None,
                bus_hits=metrics["bus_hits"],
                bus_tokens_saved=metrics["bus_tokens_saved"],
                status="failed",
                error=str(exc),
            )

    def run_workers(
        self,
        specs: Sequence[WorkerSpec],
        *,
        parallel: bool = True,
    ) -> list[WorkerOutcome]:
        """Run all workers with attenuated PolicyEnvelopes, BudgetLeases, and SharedArtifactBus.

        Raises PolicyViolationError if ``parent_envelope.allow_subagents`` is False.
        Returns outcomes deterministically sorted by ``worker_id``.
        """
        if not self.parent_envelope.allow_subagents:
            raise PolicyViolationError(
                "MultiAgentCoordinator rejected worker spawn: parent PolicyEnvelope has allow_subagents=False."
            )

        outcomes: list[WorkerOutcome] = []
        runnable: list[tuple[WorkerSpec, PolicyEnvelope, BudgetLease]] = []

        for idx, spec in enumerate(specs):
            if self.max_total_workers is not None and idx >= self.max_total_workers:
                outcomes.append(
                    WorkerOutcome(
                        worker_id=spec.worker_id,
                        lease_snapshot=None,
                        envelope_snapshot=None,
                        run_result=None,
                        status="policy_rejected",
                        error=(
                            f"Fork-bomb cap exceeded: worker index {idx + 1} exceeds "
                            f"max_total_workers={self.max_total_workers}."
                        ),
                    )
                )
                continue
            try:
                child_env = self._attenuate_envelope(spec)
            except PolicyViolationError as exc:
                outcomes.append(
                    WorkerOutcome(
                        worker_id=spec.worker_id,
                        lease_snapshot=None,
                        envelope_snapshot=None,
                        run_result=None,
                        status="policy_rejected",
                        error=str(exc),
                    )
                )
                continue

            try:
                lease = self.ledger.allocate(
                    spec.worker_id,
                    max_tokens=spec.token_budget,
                    max_usd=spec.usd_budget,
                )
            except LeaseRevokedError as exc:
                outcomes.append(
                    WorkerOutcome(
                        worker_id=spec.worker_id,
                        lease_snapshot=None,
                        envelope_snapshot=child_env.to_dict(),
                        run_result=None,
                        status="lease_revoked",
                        error=str(exc),
                    )
                )
                continue
            except BudgetExhaustedError as exc:
                outcomes.append(
                    WorkerOutcome(
                        worker_id=spec.worker_id,
                        lease_snapshot=None,
                        envelope_snapshot=child_env.to_dict(),
                        run_result=None,
                        status="lease_exhausted",
                        error=str(exc),
                    )
                )
                continue

            runnable.append((spec, child_env, lease))

        if parallel and len(runnable) > 1:
            pool_size = min(self.max_workers, len(runnable))
            with ThreadPoolExecutor(max_workers=pool_size) as executor:
                futures = [
                    executor.submit(self._execute_single_worker, spec, child_env, lease)
                    for spec, child_env, lease in runnable
                ]
                for fut in futures:
                    outcomes.append(fut.result())
        else:
            for spec, child_env, lease in runnable:
                outcomes.append(self._execute_single_worker(spec, child_env, lease))

        outcomes.sort(key=lambda o: o.worker_id)
        return outcomes

    def cancel_all(self, reason: str = "coordinator_cancelled") -> int:
        """Immediately revoke all active worker leases."""
        return self.ledger.revoke_all(reason=reason)
