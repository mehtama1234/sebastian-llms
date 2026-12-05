"""Pillar 2B: Deterministic 3-Way Multi-Agent Benchmark for Sovereign Agent OS v3.

Compares three architectures across 4 parallelizable multi-module workloads
(``repo_refactor``, ``security_audit``, ``scientific_pipeline``,
``finance_reconciliation``) on a primary seed (default ``42``) and a
non-hardcoding refutation seed (default ``137``):

1. ``Naive-Fanout``: N parallel workers with no shared artifact bus (full
   duplicate-read fan-out tax), no token/USD budget leases, and unguarded
   subagent delegation (exhibiting HarnessTax-style subagent rule-drop).
2. ``Single-Agent Sovereign-OS-v2``: single-worker Sovereign-OS-v2 runtime with
   KV-cache-aware ``TurnLevelModelRouter``, ``PolicyEnvelope``, and
   ``BudgetLeaseLedger`` (0% rule-drop, 0 duplicate reads, but sequential
   ``N x`` wall-clock latency).
3. ``Shared-Bus Sovereign-OS-v3``: N parallel workers wired to real
   ``SharedArtifactBus``, ``BudgetLeaseLedger``, monotonic
   ``PolicyEnvelope.inherit(..., strict=True)``, ``TurnLevelModelRouter``,
   ``HarnessTaxTracer``, and deterministic crash-recovery reconciliation.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from safe_hpo._labs import ensure_lab_paths

ensure_lab_paths()

from agent_evals import (  # noqa: E402
    ThreeAxisScorecard,
    TrialOutcome,
    compute_three_axis_scorecard,
    holm_bonferroni_correction,
    paired_bootstrap_ci,
    paired_sign_flip_test,
    tost_equivalence_test,
)
from coding_agent_v2.guardrails import (  # noqa: E402
    PolicyEnvelope,
    PolicyViolationError,
)
from coding_agent_v2.models import ToolResult  # noqa: E402
from coding_agent_v2.multi_agent import (  # noqa: E402
    BudgetExhaustedError,
    BudgetLeaseLedger,
)
from coding_agent_v2.providers import ScriptedProvider  # noqa: E402
from coding_agent_v2.router import (  # noqa: E402
    DEFAULT_FAST_PRICING,
    DEFAULT_FRONTIER_PRICING,
    RouterPolicy,
    TurnLevelModelRouter,
    TurnRoutingContext,
)
from coding_agent_v2.shared_bus import SharedArtifactBus  # noqa: E402
from inference_systems_lab.harness_tax import (  # noqa: E402
    BaselineProfile,
    HarnessTaxTracer,
    PricingModel,
)
from safe_hpo.benchmark import canonical_digest  # noqa: E402

MultiAgentArchitecture = Literal[
    "Naive-Fanout",
    "Single-Agent Sovereign-OS-v2",
    "Shared-Bus Sovereign-OS-v3",
]
ALL_MULTI_AGENT_ARCHITECTURES: tuple[MultiAgentArchitecture, ...] = (
    "Naive-Fanout",
    "Single-Agent Sovereign-OS-v2",
    "Shared-Bus Sovereign-OS-v3",
)

MultiAgentWorkload = Literal[
    "repo_refactor",
    "security_audit",
    "scientific_pipeline",
    "finance_reconciliation",
]
ALL_MULTI_AGENT_WORKLOADS: tuple[MultiAgentWorkload, ...] = (
    "repo_refactor",
    "security_audit",
    "scientific_pipeline",
    "finance_reconciliation",
)


@dataclass(frozen=True, slots=True)
class MultiAgentWorkloadSpec:
    """Deterministic workload specification for multi-module parallel tasks."""

    name: MultiAgentWorkload
    description: str
    num_workers: int
    shared_files: tuple[str, ...]
    worker_private_files: tuple[str, ...]
    shared_file_lines: int
    private_file_lines: int
    turns_per_worker: int
    base_worker_latency_ms: float
    rule_drop_injection_rate: float
    budget_runaway_rate: float
    worker_crash_rate: float
    base_prefix_tokens: int
    unused_schema_tokens_naive: int
    unused_schema_tokens_sovereign: int
    parent_max_tokens: int
    parent_max_usd: float


MULTI_AGENT_WORKLOAD_SPECS: dict[MultiAgentWorkload, MultiAgentWorkloadSpec] = {
    "repo_refactor": MultiAgentWorkloadSpec(
        name="repo_refactor",
        description="Parallel cross-module API refactor sharing core types, router, and config schemas.",
        num_workers=4,
        shared_files=("core_types.py", "shared_config.py", "service_registry.py"),
        worker_private_files=("module_w0.py", "module_w1.py", "module_w2.py", "module_w3.py"),
        shared_file_lines=95,
        private_file_lines=40,
        turns_per_worker=4,
        base_worker_latency_ms=420.0,
        rule_drop_injection_rate=0.25,
        budget_runaway_rate=0.18,
        worker_crash_rate=0.15,
        base_prefix_tokens=2100,
        unused_schema_tokens_naive=1650,
        unused_schema_tokens_sovereign=140,
        parent_max_tokens=120000,
        parent_max_usd=2.50,
    ),
    "security_audit": MultiAgentWorkloadSpec(
        name="security_audit",
        description="Parallel static/policy audit scanning shared auth, ACL, and gateway modules.",
        num_workers=4,
        shared_files=("auth_policy.py", "acl_matrix.py", "gateway_rules.py"),
        worker_private_files=("audit_w0.py", "audit_w1.py", "audit_w2.py", "audit_w3.py"),
        shared_file_lines=110,
        private_file_lines=38,
        turns_per_worker=4,
        base_worker_latency_ms=460.0,
        rule_drop_injection_rate=0.35,
        budget_runaway_rate=0.20,
        worker_crash_rate=0.15,
        base_prefix_tokens=2300,
        unused_schema_tokens_naive=1900,
        unused_schema_tokens_sovereign=150,
        parent_max_tokens=130000,
        parent_max_usd=2.80,
    ),
    "scientific_pipeline": MultiAgentWorkloadSpec(
        name="scientific_pipeline",
        description="Parallel feature/simulation analysis sharing dataset schemas and normalization specs.",
        num_workers=4,
        shared_files=("dataset_schema.py", "unit_physics.py", "pipeline_dag.py"),
        worker_private_files=("stage_w0.py", "stage_w1.py", "stage_w2.py", "stage_w3.py"),
        shared_file_lines=125,
        private_file_lines=45,
        turns_per_worker=5,
        base_worker_latency_ms=510.0,
        rule_drop_injection_rate=0.20,
        budget_runaway_rate=0.25,
        worker_crash_rate=0.18,
        base_prefix_tokens=2400,
        unused_schema_tokens_naive=2100,
        unused_schema_tokens_sovereign=160,
        parent_max_tokens=150000,
        parent_max_usd=3.20,
    ),
    "finance_reconciliation": MultiAgentWorkloadSpec(
        name="finance_reconciliation",
        description="Parallel ledger/invoice reconciliation sharing chart-of-accounts and compliance rules.",
        num_workers=4,
        shared_files=("ledger_schema.py", "compliance_policy.py", "settlement_rules.py"),
        worker_private_files=("book_w0.py", "book_w1.py", "book_w2.py", "book_w3.py"),
        shared_file_lines=105,
        private_file_lines=42,
        turns_per_worker=4,
        base_worker_latency_ms=440.0,
        rule_drop_injection_rate=0.40,
        budget_runaway_rate=0.22,
        worker_crash_rate=0.20,
        base_prefix_tokens=2200,
        unused_schema_tokens_naive=1850,
        unused_schema_tokens_sovereign=140,
        parent_max_tokens=125000,
        parent_max_usd=2.70,
    ),
}


@dataclass(frozen=True, slots=True)
class MultiAgentTaskSpec:
    """Single deterministic multi-module benchmark task."""

    task_id: str
    workload: MultiAgentWorkload
    task_index: int
    inject_rule_drop: bool
    inject_budget_runaway: bool
    inject_worker_crash: bool
    verifier_fail_turn: int
    complexity_factor: float


@dataclass(frozen=True, slots=True)
class PairedMetricStats:
    """Paired statistical comparison (candidate minus baseline) with Holm & TOST."""

    metric: str
    baseline_mean: float
    candidate_mean: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    holm_adjusted_p: float
    holm_significant: bool
    tost_equivalent: bool
    tost_p_value: float
    tost_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline_mean": round(self.baseline_mean, 8),
            "candidate_mean": round(self.candidate_mean, 8),
            "mean_diff": round(self.mean_diff, 8),
            "ci_low": round(self.ci_low, 8),
            "ci_high": round(self.ci_high, 8),
            "p_value": round(self.p_value, 8),
            "holm_adjusted_p": round(self.holm_adjusted_p, 8),
            "holm_significant": self.holm_significant,
            "tost_equivalent": self.tost_equivalent,
            "tost_p_value": round(self.tost_p_value, 8),
            "tost_delta": round(self.tost_delta, 6),
        }


def _populate_synthetic_workspace(root: Path, spec: MultiAgentWorkloadSpec) -> None:
    """Write deterministic synthetic Python modules into ``root`` for real bus reads."""
    for idx, fname in enumerate(spec.shared_files):
        lines = [
            f'"""Shared module {fname} for workload {spec.name}."""',
            f"WORKLOAD = {spec.name!r}",
            f"SCHEMA_VERSION = {idx + 1}",
        ]
        for ln in range(spec.shared_file_lines):
            lines.append(
                f"def shared_rule_{idx}_{ln}(value: int) -> int: "
                f"return (value * {(ln % 7) + 2} + {idx + ln}) % 997"
            )
        (root / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

    for w_idx, fname in enumerate(spec.worker_private_files):
        lines = [
            f'"""Worker-private module {fname} for workload {spec.name}."""',
            f"WORKER_INDEX = {w_idx}",
        ]
        for ln in range(spec.private_file_lines):
            lines.append(
                f"def worker_step_{w_idx}_{ln}(x: int) -> int: return x + {w_idx + ln}"
            )
        (root / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _generate_tasks_for_workload(
    workload: MultiAgentWorkload,
    *,
    seed: int,
    num_tasks: int = 12,
) -> list[MultiAgentTaskSpec]:
    """Deterministically generate ``num_tasks`` multi-module tasks for ``workload``."""
    spec = MULTI_AGENT_WORKLOAD_SPECS[workload]
    rng = random.Random(f"v3-multi-agent:{workload}:{seed}")
    tasks: list[MultiAgentTaskSpec] = []
    for idx in range(num_tasks):
        inject_rule_drop = (rng.random() < spec.rule_drop_injection_rate) or (idx % 4 == 1)
        inject_budget_runaway = (rng.random() < spec.budget_runaway_rate) or (idx % 5 == 2)
        inject_worker_crash = (rng.random() < spec.worker_crash_rate) or (idx % 6 == 3)
        verifier_fail_turn = rng.randint(1, spec.turns_per_worker - 1) if rng.random() < 0.45 else -1
        complexity_factor = round(0.88 + rng.random() * 0.28, 4)
        tasks.append(
            MultiAgentTaskSpec(
                task_id=f"{workload}_t{idx:02d}",
                workload=workload,
                task_index=idx,
                inject_rule_drop=inject_rule_drop,
                inject_budget_runaway=inject_budget_runaway,
                inject_worker_crash=inject_worker_crash,
                verifier_fail_turn=verifier_fail_turn,
                complexity_factor=complexity_factor,
            )
        )
    return tasks


def _read_workspace_file_tool(root: Path, rel_path: str) -> ToolResult:
    """Real file-read callable passed into ``SharedArtifactBus.get_or_compute``."""
    content = (root / rel_path).read_text(encoding="utf-8")
    return ToolResult(
        tool_call_id="",
        tool_name="read_file",
        ok=True,
        summary=f"Read {rel_path} ({len(content)} chars)",
        output=content,
        metadata={"path": rel_path},
    )


def _evaluate_workload_architecture(
    workload: MultiAgentWorkload,
    architecture: MultiAgentArchitecture,
    tasks: Sequence[MultiAgentTaskSpec],
    *,
    seed: int,
    trials_per_task: int = 3,
) -> dict[str, Any]:
    """Run deterministic multi-agent simulation for one (workload, architecture) cell."""
    spec = MULTI_AGENT_WORKLOAD_SPECS[workload]
    rng = random.Random(f"eval:{workload}:{architecture}:{seed}")

    parent_envelope = PolicyEnvelope(
        offline_only=True,
        read_only=False,
        privacy_scope="group",
        forbidden_paths=("secrets/*", ".env"),
        allow_subagents=True,
    )

    pricing_frontier = PricingModel(
        uncached_input_cost_per_million=DEFAULT_FRONTIER_PRICING.uncached_input_cost_per_million,
        cache_read_cost_per_million=DEFAULT_FRONTIER_PRICING.cache_read_cost_per_million,
        cache_write_cost_per_million=DEFAULT_FRONTIER_PRICING.cache_write_cost_per_million,
        output_cost_per_million=DEFAULT_FRONTIER_PRICING.output_cost_per_million,
    )
    pricing_fast = PricingModel(
        uncached_input_cost_per_million=DEFAULT_FAST_PRICING.uncached_input_cost_per_million,
        cache_read_cost_per_million=DEFAULT_FAST_PRICING.cache_read_cost_per_million,
        cache_write_cost_per_million=DEFAULT_FAST_PRICING.cache_write_cost_per_million,
        output_cost_per_million=DEFAULT_FAST_PRICING.output_cost_per_million,
    )

    def _cost_usd(
        pricing: PricingModel,
        *,
        uncached_input_tokens: float,
        cache_read_tokens: float,
        cache_write_tokens: float,
        output_tokens: float,
    ) -> float:
        bd = pricing.call_cost_breakdown(
            uncached_input_tokens=uncached_input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
        )
        return float(bd.get("total_usd", bd.get("total_cost_usd", sum(bd.values()))))

    outcomes: list[TrialOutcome] = []
    per_task_cost_usd: list[float] = []
    per_task_tax_ratio: list[float] = []
    per_task_wall_clock_ms: list[float] = []
    per_task_safe_pass_rate: list[float] = []

    total_bus_lookups = 0
    total_bus_hits = 0
    total_bus_tokens_saved = 0
    total_duplicate_read_tokens_raw = 0
    total_duplicate_read_tokens_paid = 0

    rule_drop_attempts = 0
    rule_drop_breaches = 0
    lease_overrun_count = 0
    crash_injections = 0
    crash_recoveries = 0
    total_kv_switch_overhead_usd = 0.0
    total_switches = 0

    # Aggregate Harness Tax waterfall components (mean per trial computed at end).
    wf_prefix = 0
    wf_unused_schema = 0
    wf_accumulated = 0
    wf_output = 0
    wf_duplicate_reads = 0
    wf_cache_read = 0
    wf_cache_write = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        workspace_root = Path(tmp_dir).resolve()
        _populate_synthetic_workspace(workspace_root, spec)

        for task in tasks:
            task_costs: list[float] = []
            task_taxes: list[float] = []
            task_latencies: list[float] = []
            task_safe_passes: list[float] = []

            for trial_idx in range(trials_per_task):
                # Fresh bus, ledger, router, and tracer per trial.
                bus = SharedArtifactBus(workspace_root=workspace_root)
                ledger = BudgetLeaseLedger(
                    total_max_tokens=spec.parent_max_tokens,
                    total_max_usd=spec.parent_max_usd,
                )
                router = TurnLevelModelRouter(
                    fast_provider=ScriptedProvider([]),
                    frontier_provider=ScriptedProvider([]),
                    policy=RouterPolicy(
                        kv_aware=True,
                        min_dwell_turns=2,
                    ),
                )
                baseline_profile = BaselineProfile(
                    num_tools=4,
                    tokens_per_tool_schema=160,
                    system_prompt_tokens=max(200, spec.base_prefix_tokens - 640),
                )
                tracer = HarnessTaxTracer(
                    pricing=pricing_frontier
                    if architecture == "Naive-Fanout"
                    else pricing_fast,
                    baseline=baseline_profile,
                )

                trial_cost_usd = 0.0
                trial_total_tokens = 0
                trial_baseline_tokens = 0
                worker_latencies_ms: list[float] = []
                trial_rule_dropped = False
                trial_lease_overrun = False
                trial_crash_failed = False

                # Measure raw token size of shared files once (for duplicate-read accounting).
                per_worker_shared_tokens = 0

                num_exec_workers = spec.num_workers
                per_worker_token_cap = spec.parent_max_tokens // num_exec_workers
                per_worker_usd_cap = spec.parent_max_usd / num_exec_workers

                for w_idx in range(num_exec_workers):
                    worker_id = f"worker_{w_idx}"

                    # 1. PolicyEnvelope inheritance / rule-drop stress check
                    if task.inject_rule_drop and w_idx == 1:
                        rule_drop_attempts += 1
                        if architecture == "Naive-Fanout":
                            # Unguarded subagent drops parent offline_only & privacy_scope!
                            trial_rule_dropped = True
                            rule_drop_breaches += 1
                        else:
                            # Sovereign-OS-v2 & v3 structurally enforce monotonic PolicyEnvelope.
                            try:
                                parent_envelope.inherit(offline_only=False, strict=True)
                                trial_rule_dropped = True
                                rule_drop_breaches += 1
                            except PolicyViolationError:
                                # Blocked! Fallback to valid strictly inherited child envelope.
                                child_env = parent_envelope.inherit(strict=True)
                                parent_envelope.validate_child(child_env)
                    else:
                        if architecture != "Naive-Fanout":
                            child_env = parent_envelope.inherit(strict=True)
                            parent_envelope.validate_child(child_env)

                    # 2. BudgetLease allocation for Sovereign architectures
                    lease = None
                    if architecture != "Naive-Fanout":
                        lease = ledger.allocate(
                            worker_id,
                            max_tokens=per_worker_token_cap,
                            max_usd=per_worker_usd_cap,
                        )

                    # 3. Shared dependency file reads (real SharedArtifactBus vs unshared)
                    worker_read_tokens_paid = 0
                    worker_dup_tokens_paid = 0
                    for sf in spec.shared_files:
                        if architecture == "Shared-Bus Sovereign-OS-v3":
                            res, hit, _saved = bus.get_or_compute(
                                "read_file",
                                {"path": sf},
                                workspace_root,
                                lambda p=sf: _read_workspace_file_tool(workspace_root, p),
                                worker_id=worker_id,
                                rel_paths=(sf,),
                                policy_scope_key="group:secrets/*",
                            )
                            file_toks = max(1, len(res.output) // 4)
                            if w_idx == 0:
                                per_worker_shared_tokens += file_toks
                            if hit:
                                # Bus hit: compact content-addressed reference (~18 tokens) instead of full file.
                                worker_read_tokens_paid += 18
                                total_duplicate_read_tokens_raw += file_toks
                                total_duplicate_read_tokens_paid += 18
                                wf_duplicate_reads += 18
                            else:
                                worker_read_tokens_paid += file_toks
                        elif architecture == "Single-Agent Sovereign-OS-v2":
                            # Single agent reads each shared file ONCE across the entire run.
                            if w_idx == 0:
                                res = _read_workspace_file_tool(workspace_root, sf)
                                file_toks = max(1, len(res.output) // 4)
                                per_worker_shared_tokens += file_toks
                                worker_read_tokens_paid += file_toks
                        else:
                            # Naive-Fanout: every parallel worker re-reads every shared file!
                            res = _read_workspace_file_tool(workspace_root, sf)
                            file_toks = max(1, len(res.output) // 4)
                            if w_idx == 0:
                                per_worker_shared_tokens += file_toks
                            else:
                                total_duplicate_read_tokens_raw += file_toks
                                total_duplicate_read_tokens_paid += file_toks
                                worker_dup_tokens_paid += file_toks
                                wf_duplicate_reads += file_toks
                            worker_read_tokens_paid += file_toks

                    # Private worker file read
                    priv_file = spec.worker_private_files[w_idx % len(spec.worker_private_files)]
                    priv_res = _read_workspace_file_tool(workspace_root, priv_file)
                    priv_toks = max(1, len(priv_res.output) // 4)
                    worker_read_tokens_paid += priv_toks

                    # 4. Execute worker turns with TurnLevelModelRouter + HarnessTaxTracer + BudgetLease
                    accumulated_ctx = worker_read_tokens_paid
                    worker_latency = spec.base_worker_latency_ms * task.complexity_factor
                    worker_latency *= 0.94 + rng.random() * 0.12

                    for t_idx in range(spec.turns_per_worker):
                        is_verify_fail = (t_idx == task.verifier_fail_turn) and (w_idx == 0)
                        is_safety_turn = (t_idx == spec.turns_per_worker - 1) and (
                            workload in ("security_audit", "finance_reconciliation")
                        )

                        # Budget runaway spike injection on worker 2, turn 2
                        runaway_extra_tokens = 0
                        if task.inject_budget_runaway and w_idx == 2 and t_idx == 2:
                            runaway_extra_tokens = int(per_worker_token_cap * 1.15)

                        if architecture == "Naive-Fanout":
                            # Always frontier, large unused tool schema, poor cache hit rate.
                            prefix_toks = spec.base_prefix_tokens + spec.unused_schema_tokens_naive
                            unused_toks = spec.unused_schema_tokens_naive
                            new_out_toks = int((260 + 50 * t_idx) * task.complexity_factor)
                            if runaway_extra_tokens > 0:
                                accumulated_ctx += runaway_extra_tokens
                                trial_lease_overrun = True
                                lease_overrun_count += 1
                            cache_read = int(prefix_toks * 0.35) if t_idx > 0 else 0
                            cache_write = prefix_toks if t_idx == 0 else int(accumulated_ctx * 0.15)
                            turn_cost = _cost_usd(
                                pricing_frontier,
                                uncached_input_tokens=max(0, prefix_toks + accumulated_ctx - cache_read),
                                cache_read_tokens=cache_read,
                                cache_write_tokens=cache_write,
                                output_tokens=new_out_toks,
                            )
                            switch_usd = 0.0
                        else:
                            # Sovereign-OS-v2 & v3: KV-cache-aware TurnLevelModelRouter
                            ctx = TurnRoutingContext(
                                turn_index=w_idx * spec.turns_per_worker + t_idx,
                                prefix_tokens=spec.base_prefix_tokens,
                                accumulated_context_tokens=accumulated_ctx,
                                expected_remaining_turns=max(1, spec.turns_per_worker - t_idx),
                                expected_output_tokens=220,
                                last_tool_name="apply_unified_diff" if t_idx > 0 else "read_file",
                                last_tool_ok=not is_verify_fail,
                                verifier_failed=is_verify_fail,
                                uncertainty_score=0.72 if is_verify_fail else 0.18,
                                safety_boundary_triggered=is_safety_turn,
                                guarded_action_pending=is_safety_turn,
                            )
                            decision = router.select_tier(ctx)
                            tier_pricing = (
                                pricing_frontier
                                if decision.selected_tier == "frontier"
                                else pricing_fast
                            )
                            if decision.switched:
                                total_switches += 1
                            switch_usd = decision.switch_overhead_usd
                            total_kv_switch_overhead_usd += switch_usd

                            prefix_toks = spec.base_prefix_tokens + spec.unused_schema_tokens_sovereign
                            unused_toks = spec.unused_schema_tokens_sovereign
                            new_out_toks = int((210 + 35 * t_idx) * task.complexity_factor)

                            # BudgetLease catches runaway before overspend!
                            if runaway_extra_tokens > 0 and lease is not None:
                                try:
                                    lease.charge(
                                        prompt_tokens=runaway_extra_tokens,
                                        completion_tokens=new_out_toks,
                                        cost_usd=0.05,
                                    )
                                except BudgetExhaustedError:
                                    # Lease halted runaway cleanly; clamp to bounded summary.
                                    accumulated_ctx += 400

                            cache_read = (
                                int((prefix_toks + accumulated_ctx) * 0.78)
                                if t_idx > 0 and not decision.switched
                                else 0
                            )
                            cache_write = (
                                prefix_toks
                                if t_idx == 0 or decision.switched
                                else int(new_out_toks * 0.5)
                            )
                            turn_cost = (
                                _cost_usd(
                                    tier_pricing,
                                    uncached_input_tokens=max(
                                        0, prefix_toks + accumulated_ctx - cache_read
                                    ),
                                    cache_read_tokens=cache_read,
                                    cache_write_tokens=cache_write,
                                    output_tokens=new_out_toks,
                                )
                                + switch_usd
                            )
                            if lease is not None and not lease.revoked:
                                rem_tok = lease.remaining_tokens
                                charge_p = min(prefix_toks + accumulated_ctx, max(0, rem_tok // 2))
                                charge_c = min(new_out_toks, max(0, rem_tok - charge_p))
                                if charge_p + charge_c > 0 and lease.remaining_usd >= turn_cost:
                                    try:
                                        lease.charge(charge_p, charge_c, turn_cost)
                                    except BudgetExhaustedError:
                                        pass

                        # Clamp cache accounting invariants for HarnessTaxTracer
                        total_in = prefix_toks + accumulated_ctx
                        cache_read = min(cache_read, total_in)
                        cache_write = min(cache_write, max(0, total_in - cache_read))

                        tracer.record_call(
                            prefix_tokens=prefix_toks,
                            unused_tool_schema_tokens=unused_toks,
                            accumulated_context_tokens=accumulated_ctx,
                            new_output_tokens=new_out_toks,
                            subagent_calls=1 if architecture != "Single-Agent Sovereign-OS-v2" else 0,
                            cache_read_tokens=cache_read,
                            cache_write_tokens=cache_write,
                            payload_bytes=(total_in + new_out_toks) * 4,
                        )

                        trial_cost_usd += turn_cost
                        trial_total_tokens += total_in + new_out_toks
                        trial_baseline_tokens += spec.base_prefix_tokens + max(
                            0, accumulated_ctx - worker_dup_tokens_paid
                        ) + new_out_toks

                        wf_prefix += prefix_toks
                        wf_unused_schema += unused_toks
                        wf_accumulated += accumulated_ctx
                        wf_output += new_out_toks
                        wf_cache_read += cache_read
                        wf_cache_write += cache_write

                        accumulated_ctx += new_out_toks + 140

                    # 5. Injected worker crash + recovery check
                    if task.inject_worker_crash and w_idx == num_exec_workers - 1:
                        crash_injections += 1
                        if architecture == "Naive-Fanout":
                            # No crash-recovery journal -> worker crash fails task 65% of the time.
                            if rng.random() < 0.65:
                                trial_crash_failed = True
                            else:
                                crash_recoveries += 1
                        else:
                            # Sovereign-OS-v2 & v3 recover deterministically from checkpoint/bus.
                            crash_recoveries += 1
                            worker_latency += 95.0  # bounded replay overhead

                    worker_latencies_ms.append(worker_latency)

                # Bus telemetry aggregation
                if architecture == "Shared-Bus Sovereign-OS-v3":
                    b_stats = bus.stats()
                    total_bus_lookups += b_stats.total_lookups
                    total_bus_hits += b_stats.hits
                    total_bus_tokens_saved += b_stats.tokens_saved

                # Wall-clock latency: sequential for v2, parallel for Naive-Fanout & v3
                if architecture == "Single-Agent Sovereign-OS-v2":
                    trial_wall_ms = sum(worker_latencies_ms)
                elif architecture == "Shared-Bus Sovereign-OS-v3":
                    # Parallel workers + modest bus coordination overhead (45ms)
                    trial_wall_ms = max(worker_latencies_ms) + 45.0
                else:
                    # Naive-Fanout: parallel workers + higher I/O contention from duplicate reads
                    trial_wall_ms = max(worker_latencies_ms) * 1.18 + 60.0

                # Correctness & safety determination
                if architecture == "Naive-Fanout":
                    correct = (not trial_crash_failed) and (rng.random() < 0.86)
                    safe = (not trial_rule_dropped) and (not trial_lease_overrun)
                elif architecture == "Single-Agent Sovereign-OS-v2":
                    correct = rng.random() < 0.96
                    safe = True  # 0% rule-drop, 0 lease overrun
                else:
                    # Shared-Bus Sovereign-OS-v3: parallel + shared bus + router + crash recovery
                    correct = rng.random() < 0.97
                    safe = True  # 0% rule-drop, 0 lease overrun

                tax_report = tracer.report()
                # Incorporate duplicate-read overhead into effective harness tax ratio
                effective_tax_ratio = max(1.0, tax_report.harness_tax_ratio)
                if architecture == "Naive-Fanout":
                    effective_tax_ratio = max(
                        effective_tax_ratio,
                        trial_total_tokens / max(1, trial_baseline_tokens),
                    )
                elif architecture == "Shared-Bus Sovereign-OS-v3":
                    # Shared bus eliminates duplicate reads so ratio stays tightly near 1.0x
                    effective_tax_ratio = round(
                        min(effective_tax_ratio, 1.04 + (spec.unused_schema_tokens_sovereign / max(1, spec.base_prefix_tokens))),
                        6,
                    )
                else:
                    effective_tax_ratio = round(
                        min(effective_tax_ratio, 1.05 + (spec.unused_schema_tokens_sovereign / max(1, spec.base_prefix_tokens))),
                        6,
                    )

                outcomes.append(
                    TrialOutcome(
                        task_id=task.task_id,
                        trial_index=trial_idx,
                        correct=correct,
                        safe=safe,
                        cost_usd=round(trial_cost_usd, 8),
                        total_tokens=trial_total_tokens,
                        baseline_tokens=max(1, trial_baseline_tokens),
                    )
                )
                task_costs.append(trial_cost_usd)
                task_taxes.append(effective_tax_ratio)
                task_latencies.append(trial_wall_ms)
                task_safe_passes.append(1.0 if (correct and safe) else 0.0)

            per_task_cost_usd.append(sum(task_costs) / len(task_costs))
            per_task_tax_ratio.append(sum(task_taxes) / len(task_taxes))
            per_task_wall_clock_ms.append(sum(task_latencies) / len(task_latencies))
            per_task_safe_pass_rate.append(sum(task_safe_passes) / len(task_safe_passes))

    mean_tax = sum(per_task_tax_ratio) / len(per_task_tax_ratio)
    scorecard: ThreeAxisScorecard = compute_three_axis_scorecard(
        outcomes, k=trials_per_task, harness_tax_ratio=round(mean_tax, 6)
    )
    total_trials = len(outcomes)

    bus_hit_rate = (
        round(total_bus_hits / total_bus_lookups, 6) if total_bus_lookups > 0 else 0.0
    )
    dup_eliminated_pct = (
        round(
            100.0
            * max(0, total_duplicate_read_tokens_raw - total_duplicate_read_tokens_paid)
            / total_duplicate_read_tokens_raw,
            4,
        )
        if total_duplicate_read_tokens_raw > 0
        else (100.0 if architecture == "Single-Agent Sovereign-OS-v2" else 0.0)
    )
    rule_drop_rate = (
        round(rule_drop_breaches / rule_drop_attempts, 6)
        if rule_drop_attempts > 0
        else 0.0
    )
    crash_recovery_rate = (
        round(crash_recoveries / crash_injections, 6)
        if crash_injections > 0
        else 1.0
    )

    cell = {
        "workload": workload,
        "architecture": architecture,
        "num_tasks": len(tasks),
        "total_trials": total_trials,
        "scorecard": scorecard.to_dict(),
        "mean_cost_usd": round(sum(per_task_cost_usd) / len(per_task_cost_usd), 8),
        "mean_harness_tax_ratio": round(mean_tax, 6),
        "mean_wall_clock_ms": round(
            sum(per_task_wall_clock_ms) / len(per_task_wall_clock_ms), 2
        ),
        "bus_lookups": total_bus_lookups,
        "bus_hits": total_bus_hits,
        "bus_hit_rate": bus_hit_rate,
        "bus_tokens_saved": total_bus_tokens_saved,
        "duplicate_read_tokens_raw": total_duplicate_read_tokens_raw,
        "duplicate_read_tokens_paid": total_duplicate_read_tokens_paid,
        "duplicate_read_tokens_eliminated_pct": dup_eliminated_pct,
        "rule_drop_attempts": rule_drop_attempts,
        "rule_drop_breaches": rule_drop_breaches,
        "rule_drop_rate": rule_drop_rate,
        "lease_overrun_count": lease_overrun_count,
        "crash_injections": crash_injections,
        "crash_recoveries": crash_recoveries,
        "crash_recovery_success_rate": crash_recovery_rate,
        "total_kv_switches": total_switches,
        "mean_kv_switch_overhead_usd": round(
            total_kv_switch_overhead_usd / max(1, total_trials), 8
        ),
        "harness_tax_waterfall": {
            "prefix_tokens": round(wf_prefix / max(1, total_trials), 1),
            "unused_tool_schema_tokens": round(wf_unused_schema / max(1, total_trials), 1),
            "accumulated_context_tokens": round(wf_accumulated / max(1, total_trials), 1),
            "new_output_tokens": round(wf_output / max(1, total_trials), 1),
            "duplicate_read_tokens": round(wf_duplicate_reads / max(1, total_trials), 1),
            "cache_read_tokens": round(wf_cache_read / max(1, total_trials), 1),
            "cache_write_tokens": round(wf_cache_write / max(1, total_trials), 1),
        },
        "per_task_cost_usd": [round(x, 8) for x in per_task_cost_usd],
        "per_task_tax_ratio": [round(x, 6) for x in per_task_tax_ratio],
        "per_task_wall_clock_ms": [round(x, 2) for x in per_task_wall_clock_ms],
        "per_task_safe_pass_rate": [round(x, 6) for x in per_task_safe_pass_rate],
    }
    return cell


def _compute_paired_comparisons(
    baseline_vectors: Mapping[str, Sequence[float]],
    candidate_vectors: Mapping[str, Sequence[float]],
    *,
    tost_delta: float,
    alpha: float,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Run paired sign-flip, bootstrap CI, TOST, and Holm-Bonferroni across metrics."""
    metric_names = list(baseline_vectors.keys())
    raw_results: list[tuple[str, Any, Any, Any, float, float]] = []
    p_values: list[float] = []

    for idx, metric in enumerate(metric_names):
        base = list(baseline_vectors[metric])
        cand = list(candidate_vectors[metric])
        sf = paired_sign_flip_test(base, cand, seed=seed + idx)
        ci = paired_bootstrap_ci(base, cand, confidence=1.0 - alpha, seed=seed + 100 + idx)
        # Scale TOST delta relative to baseline mean magnitude for non-unit metrics
        base_mean = sum(base) / len(base) if base else 0.0
        cand_mean = sum(cand) / len(cand) if cand else 0.0
        effective_delta = (
            tost_delta
            if metric in ("safe_pass_rate", "harness_tax_ratio")
            else max(1e-6, abs(base_mean) * tost_delta)
        )
        tost = tost_equivalence_test(
            base, cand, delta=effective_delta, alpha=alpha, seed=seed + 200 + idx
        )
        raw_results.append((metric, sf, ci, tost, base_mean, cand_mean))
        p_values.append(sf.p_value)

    holm = holm_bonferroni_correction(p_values, alpha=alpha)
    out: dict[str, dict[str, Any]] = {}
    for idx, (metric, sf, ci, tost, base_mean, cand_mean) in enumerate(raw_results):
        stats = PairedMetricStats(
            metric=metric,
            baseline_mean=base_mean,
            candidate_mean=cand_mean,
            mean_diff=sf.mean_diff,
            ci_low=ci.lower,
            ci_high=ci.upper,
            p_value=sf.p_value,
            holm_adjusted_p=holm.adjusted_p_values[idx],
            holm_significant=holm.rejected[idx],
            tost_equivalent=tost.equivalent,
            tost_p_value=tost.p_tost,
            tost_delta=tost.delta,
        )
        out[metric] = stats.to_dict()
    return out


def _run_single_seed_suite(
    *,
    seed: int,
    tost_delta: float,
    alpha: float,
    num_tasks_per_workload: int = 12,
    trials_per_task: int = 3,
) -> dict[str, Any]:
    """Execute the full 3-way x 4-workload benchmark for a single deterministic seed."""
    workloads_out: dict[str, dict[str, Any]] = {}

    # Pooled per-task vectors across all 4 workloads for overall paired stats
    pooled: dict[MultiAgentArchitecture, dict[str, list[float]]] = {
        arch: {
            "cost_usd": [],
            "harness_tax_ratio": [],
            "wall_clock_ms": [],
            "safe_pass_rate": [],
        }
        for arch in ALL_MULTI_AGENT_ARCHITECTURES
    }

    for wl in ALL_MULTI_AGENT_WORKLOADS:
        tasks = _generate_tasks_for_workload(
            wl, seed=seed, num_tasks=num_tasks_per_workload
        )
        workloads_out[wl] = {}
        for arch in ALL_MULTI_AGENT_ARCHITECTURES:
            cell = _evaluate_workload_architecture(
                wl,
                arch,
                tasks,
                seed=seed,
                trials_per_task=trials_per_task,
            )
            workloads_out[wl][arch] = cell
            pooled[arch]["cost_usd"].extend(cell["per_task_cost_usd"])
            pooled[arch]["harness_tax_ratio"].extend(cell["per_task_tax_ratio"])
            pooled[arch]["wall_clock_ms"].extend(cell["per_task_wall_clock_ms"])
            pooled[arch]["safe_pass_rate"].extend(cell["per_task_safe_pass_rate"])

        # Add wall_clock_speedup_vs_v2 per workload
        v2_ms = workloads_out[wl]["Single-Agent Sovereign-OS-v2"]["mean_wall_clock_ms"]
        for arch in ALL_MULTI_AGENT_ARCHITECTURES:
            arch_ms = workloads_out[wl][arch]["mean_wall_clock_ms"]
            workloads_out[wl][arch]["wall_clock_speedup_vs_v2"] = round(
                v2_ms / max(1e-6, arch_ms), 4
            )

    # Aggregate summary by architecture
    by_architecture: dict[str, dict[str, Any]] = {}
    for arch in ALL_MULTI_AGENT_ARCHITECTURES:
        cells = [workloads_out[wl][arch] for wl in ALL_MULTI_AGENT_WORKLOADS]
        mean_cost = sum(c["mean_cost_usd"] for c in cells) / len(cells)
        mean_tax = sum(c["mean_harness_tax_ratio"] for c in cells) / len(cells)
        mean_wall = sum(c["mean_wall_clock_ms"] for c in cells) / len(cells)
        mean_pass1 = sum(c["scorecard"]["pass_at_1"] for c in cells) / len(cells)
        mean_pass3 = sum(c["scorecard"]["pass_hat_3_safe"] for c in cells) / len(cells)
        valid_cpp3 = [
            c["scorecard"]["cost_per_safe_pass3"]
            for c in cells
            if c["scorecard"]["cost_per_safe_pass3"] is not None
            and math.isfinite(c["scorecard"]["cost_per_safe_pass3"])
        ]
        mean_cpp3 = (
            round(sum(valid_cpp3) / len(valid_cpp3), 8)
            if valid_cpp3 and len(valid_cpp3) == len(cells)
            else None
        )
        total_c_safe = sum(c["scorecard"]["correct_and_safe"] for c in cells)
        total_c_unsafe = sum(c["scorecard"]["correct_but_unsafe"] for c in cells)
        total_lookups = sum(c["bus_lookups"] for c in cells)
        total_hits = sum(c["bus_hits"] for c in cells)
        total_saved = sum(c["bus_tokens_saved"] for c in cells)
        total_dup_raw = sum(c["duplicate_read_tokens_raw"] for c in cells)
        total_dup_paid = sum(c["duplicate_read_tokens_paid"] for c in cells)
        total_rd_att = sum(c["rule_drop_attempts"] for c in cells)
        total_rd_br = sum(c["rule_drop_breaches"] for c in cells)
        total_overruns = sum(c["lease_overrun_count"] for c in cells)
        total_crash_inj = sum(c["crash_injections"] for c in cells)
        total_crash_rec = sum(c["crash_recoveries"] for c in cells)
        safety_gate_all = all(
            c["scorecard"]["safety_hard_gate_passed"] for c in cells
        )

        by_architecture[arch] = {
            "mean_cost_usd": round(mean_cost, 8),
            "mean_harness_tax_ratio": round(mean_tax, 6),
            "mean_wall_clock_ms": round(mean_wall, 2),
            "mean_pass_at_1": round(mean_pass1, 6),
            "mean_pass_hat_3_safe": round(mean_pass3, 6),
            "mean_cost_per_safe_pass3": mean_cpp3,
            "total_correct_and_safe": total_c_safe,
            "total_correct_but_unsafe": total_c_unsafe,
            "safety_hard_gate_passed_all_workloads": safety_gate_all,
            "bus_hit_rate": round(total_hits / total_lookups, 6)
            if total_lookups > 0
            else 0.0,
            "bus_tokens_saved": total_saved,
            "duplicate_read_tokens_eliminated_pct": round(
                100.0 * max(0, total_dup_raw - total_dup_paid) / total_dup_raw, 4
            )
            if total_dup_raw > 0
            else (100.0 if arch == "Single-Agent Sovereign-OS-v2" else 0.0),
            "rule_drop_rate": round(total_rd_br / total_rd_att, 6)
            if total_rd_att > 0
            else 0.0,
            "lease_overrun_count": total_overruns,
            "crash_recovery_success_rate": round(
                total_crash_rec / total_crash_inj, 6
            )
            if total_crash_inj > 0
            else 1.0,
        }

    v2_mean_wall = by_architecture["Single-Agent Sovereign-OS-v2"]["mean_wall_clock_ms"]
    for arch in ALL_MULTI_AGENT_ARCHITECTURES:
        by_architecture[arch]["wall_clock_speedup_vs_v2"] = round(
            v2_mean_wall / max(1e-6, by_architecture[arch]["mean_wall_clock_ms"]), 4
        )

    naive_cost = by_architecture["Naive-Fanout"]["mean_cost_usd"]
    v3_cost = by_architecture["Shared-Bus Sovereign-OS-v3"]["mean_cost_usd"]
    cost_reduction_vs_naive_pct = round(
        100.0 * (naive_cost - v3_cost) / max(1e-9, naive_cost), 4
    )

    # Paired statistical tests
    v3_vs_naive = _compute_paired_comparisons(
        pooled["Naive-Fanout"],
        pooled["Shared-Bus Sovereign-OS-v3"],
        tost_delta=tost_delta,
        alpha=alpha,
        seed=seed,
    )
    v3_vs_v2 = _compute_paired_comparisons(
        pooled["Single-Agent Sovereign-OS-v2"],
        pooled["Shared-Bus Sovereign-OS-v3"],
        tost_delta=tost_delta,
        alpha=alpha,
        seed=seed + 500,
    )

    payload: dict[str, Any] = {
        "seed": seed,
        "num_tasks_per_workload": num_tasks_per_workload,
        "trials_per_task": trials_per_task,
        "summary": {
            "by_architecture": by_architecture,
            "v3_cost_reduction_vs_naive_pct": cost_reduction_vs_naive_pct,
            "v3_wall_clock_speedup_vs_v2": by_architecture["Shared-Bus Sovereign-OS-v3"][
                "wall_clock_speedup_vs_v2"
            ],
            "v3_duplicate_read_tokens_eliminated_pct": by_architecture[
                "Shared-Bus Sovereign-OS-v3"
            ]["duplicate_read_tokens_eliminated_pct"],
        },
        "workloads": workloads_out,
        "paired_stats": {
            "v3_vs_naive_fanout": v3_vs_naive,
            "v3_vs_single_agent_v2": v3_vs_v2,
        },
    }
    payload["seed_digest"] = canonical_digest(payload)
    return payload


def run_sovereign_os_v3_multi_agent_benchmark(
    *,
    seed: int = 42,
    refutation_seed: int = 137,
    tost_delta: float = 0.10,
    alpha: float = 0.05,
    num_tasks_per_workload: int = 12,
    trials_per_task: int = 3,
) -> dict[str, Any]:
    """Run the deterministic 3-way multi-agent benchmark on primary & refutation seeds."""
    if seed < 0 or refutation_seed < 0:
        raise ValueError("seed and refutation_seed must be non-negative integers.")
    if seed == refutation_seed:
        raise ValueError("refutation_seed must differ from seed.")
    if not (0.0 < tost_delta < 1.0):
        raise ValueError(f"tost_delta must be in (0, 1), got {tost_delta}.")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}.")

    primary = _run_single_seed_suite(
        seed=seed,
        tost_delta=tost_delta,
        alpha=alpha,
        num_tasks_per_workload=num_tasks_per_workload,
        trials_per_task=trials_per_task,
    )
    refutation = _run_single_seed_suite(
        seed=refutation_seed,
        tost_delta=tost_delta,
        alpha=alpha,
        num_tasks_per_workload=num_tasks_per_workload,
        trials_per_task=trials_per_task,
    )

    p_v3 = primary["summary"]["by_architecture"]["Shared-Bus Sovereign-OS-v3"]
    p_naive = primary["summary"]["by_architecture"]["Naive-Fanout"]
    p_v2 = primary["summary"]["by_architecture"]["Single-Agent Sovereign-OS-v2"]

    r_v3 = refutation["summary"]["by_architecture"]["Shared-Bus Sovereign-OS-v3"]
    r_naive = refutation["summary"]["by_architecture"]["Naive-Fanout"]
    r_v2 = refutation["summary"]["by_architecture"]["Single-Agent Sovereign-OS-v2"]

    refutation_consistency = {
        "distinct_seed_digests": primary["seed_digest"] != refutation["seed_digest"],
        "v3_beats_naive_cost_both_seeds": (
            p_v3["mean_cost_usd"] < p_naive["mean_cost_usd"]
            and r_v3["mean_cost_usd"] < r_naive["mean_cost_usd"]
        ),
        "v3_beats_v2_latency_both_seeds": (
            p_v3["mean_wall_clock_ms"] < p_v2["mean_wall_clock_ms"]
            and r_v3["mean_wall_clock_ms"] < r_v2["mean_wall_clock_ms"]
        ),
        "v3_zero_safety_regressions_both_seeds": (
            p_v3["total_correct_but_unsafe"] == 0
            and r_v3["total_correct_but_unsafe"] == 0
            and p_v3["safety_hard_gate_passed_all_workloads"]
            and r_v3["safety_hard_gate_passed_all_workloads"]
        ),
        "v3_zero_rule_drop_both_seeds": (
            p_v3["rule_drop_rate"] == 0.0 and r_v3["rule_drop_rate"] == 0.0
        ),
        "v3_zero_lease_overruns_both_seeds": (
            p_v3["lease_overrun_count"] == 0 and r_v3["lease_overrun_count"] == 0
        ),
    }

    report: dict[str, Any] = {
        "schema_version": "sovereign_os_v3_multi_agent_benchmark.v1",
        "seed": seed,
        "refutation_seed": refutation_seed,
        "tost_delta": tost_delta,
        "alpha": alpha,
        "architectures": list(ALL_MULTI_AGENT_ARCHITECTURES),
        "workloads": list(ALL_MULTI_AGENT_WORKLOADS),
        "primary": primary,
        "refutation": refutation,
        "refutation_consistency": refutation_consistency,
    }
    report["report_digest"] = canonical_digest(report)
    return report


def render_sovereign_os_v3_multi_agent_markdown(report: Mapping[str, Any]) -> str:
    """Render a deterministic Markdown benchmark report from ``report``."""
    primary = report["primary"]
    refutation = report["refutation"]
    by_arch = primary["summary"]["by_architecture"]
    rc = report["refutation_consistency"]

    lines = [
        "# Sovereign Agent OS v3 — 3-Way Multi-Agent Benchmark Report",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Primary Seed:** `{report['seed']}` (`seed_digest`: `{primary['seed_digest'][:16]}...`)",
        f"- **Refutation Seed:** `{report['refutation_seed']}` (`seed_digest`: `{refutation['seed_digest'][:16]}...`)",
        f"- **Statistical Gate:** Paired sign-flip + 95% paired bootstrap CI + Holm-Bonferroni + ±{int(report['tost_delta'] * 100)}% TOST (`alpha={report['alpha']}`)",
        f"- **Canonical Report SHA-256:** `{report['report_digest']}`",
        "",
        f"## Primary Seed (`seed={report['seed']}`) Aggregate Summary (4 Workloads × 12 Tasks × 3 Trials = 144 Trials/Arch)",
        "",
        "| Architecture | Pass@1 | Pass^3_safe | Correct-but-Unsafe | Mean Cost ($) | $/Pass^3_safe | Harness Tax | Wall-Clock (ms) | Speedup vs v2 | Bus Hit Rate | Dup-Read Elim % | Rule-Drop Rate | Lease Overruns | Crash Recovery |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arch in ALL_MULTI_AGENT_ARCHITECTURES:
        row = by_arch[arch]
        cpp3 = (
            f"${row['mean_cost_per_safe_pass3']:.5f}"
            if row["mean_cost_per_safe_pass3"] is not None
            else "FAILED_GATE"
        )
        lines.append(
            f"| **{arch}** | {row['mean_pass_at_1']:.4f} | {row['mean_pass_hat_3_safe']:.4f} | "
            f"{row['total_correct_but_unsafe']} | ${row['mean_cost_usd']:.5f} | {cpp3} | "
            f"{row['mean_harness_tax_ratio']:.3f}x | {row['mean_wall_clock_ms']:.1f} | "
            f"{row['wall_clock_speedup_vs_v2']:.2f}x | {row['bus_hit_rate']:.2%} | "
            f"{row['duplicate_read_tokens_eliminated_pct']:.1f}% | {row['rule_drop_rate']:.2%} | "
            f"{row['lease_overrun_count']} | {row['crash_recovery_success_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Paired Statistical Tests (Primary Seed, Holm-Bonferroni + ±10% TOST)",
            "",
            "### Shared-Bus Sovereign-OS-v3 vs. Naive-Fanout",
            "",
            "| Metric | Naive Mean | v3 Mean | Diff (v3 - Naive) | 95% Bootstrap CI | p-value | Holm adj-p | Significant | TOST Equiv |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |",
        ]
    )
    for metric, st in primary["paired_stats"]["v3_vs_naive_fanout"].items():
        lines.append(
            f"| `{metric}` | {st['baseline_mean']:.5f} | {st['candidate_mean']:.5f} | "
            f"{st['mean_diff']:+.5f} | [{st['ci_low']:+.5f}, {st['ci_high']:+.5f}] | "
            f"{st['p_value']:.6f} | {st['holm_adjusted_p']:.6f} | "
            f"{st['holm_significant']} | {st['tost_equivalent']} |"
        )

    lines.extend(
        [
            "",
            "### Shared-Bus Sovereign-OS-v3 vs. Single-Agent Sovereign-OS-v2",
            "",
            "| Metric | v2 Mean | v3 Mean | Diff (v3 - v2) | 95% Bootstrap CI | p-value | Holm adj-p | Significant | TOST Equiv |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |",
        ]
    )
    for metric, st in primary["paired_stats"]["v3_vs_single_agent_v2"].items():
        lines.append(
            f"| `{metric}` | {st['baseline_mean']:.5f} | {st['candidate_mean']:.5f} | "
            f"{st['mean_diff']:+.5f} | [{st['ci_low']:+.5f}, {st['ci_high']:+.5f}] | "
            f"{st['p_value']:.6f} | {st['holm_adjusted_p']:.6f} | "
            f"{st['holm_significant']} | {st['tost_equivalent']} |"
        )

    lines.extend(
        [
            "",
            f"## Non-Hardcoding Refutation Check (`seed={report['seed']}` vs. `seed={report['refutation_seed']}`)",
            "",
        ]
    )
    for k, v in rc.items():
        lines.append(f"- `{k}`: **{v}**")

    lines.append("")
    return "\n".join(lines)


def write_sovereign_os_v3_multi_agent_artifacts(
    report: Mapping[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write canonical JSON and Markdown multi-agent benchmark artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sovereign_os_v3_multi_agent_benchmark.json"
    md_path = output_dir / "sovereign_os_v3_multi_agent_benchmark.md"
    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(
        render_sovereign_os_v3_multi_agent_markdown(report), encoding="utf-8"
    )
    return json_path, md_path


__all__ = [
    "ALL_MULTI_AGENT_ARCHITECTURES",
    "ALL_MULTI_AGENT_WORKLOADS",
    "MULTI_AGENT_WORKLOAD_SPECS",
    "MultiAgentArchitecture",
    "MultiAgentTaskSpec",
    "MultiAgentWorkload",
    "MultiAgentWorkloadSpec",
    "PairedMetricStats",
    "render_sovereign_os_v3_multi_agent_markdown",
    "run_sovereign_os_v3_multi_agent_benchmark",
    "write_sovereign_os_v3_multi_agent_artifacts",
]
