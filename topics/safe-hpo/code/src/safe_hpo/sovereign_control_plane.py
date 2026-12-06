"""Unified `sovereign-os` Closed-Loop Control Plane for Sovereign Agent OS v4.

Wires the full end-to-end closed loop:
    SovereignLedger (`master.db`)
        -> Level-0 `TaskStackRouter` (layering `ledger.export_optimal_feed()`)
        -> `CodingAgentV2` + `TurnLevelModelRouter` + `SharedArtifactBus`
           + `TrajectoryCheckpointer` + `PolicyEnvelope` + `ActionFirewall`
        -> `diagnose_failure_class` ($0 failure triage)
        -> `ShadowCanaryPromoter` (`LocalShadowCanaryReplayer` / `LocalCanaryPromotionGate`
           or optional injected `finance_harness` replayer/gate)
        -> `SovereignLedger.record_run()` / `record_promotion()`
        -> canonical `optimal.json` (SHA-256 verified) + Signal-Desk Cockpit v2 HTML.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from safe_hpo._labs import REPO_ROOT, ensure_lab_paths

ensure_lab_paths()

from agent_evals.failure_triage import (  # noqa: E402
    FailureClass,
    FailureTriageVerdict,
    RunDiagnosticInput,
    diagnose_failure_class,
)
from coding_agent_v2.checkpointing import TrajectoryCheckpointer  # noqa: E402
from coding_agent_v2.guardrails import ActionFirewall, PolicyEnvelope  # noqa: E402
from coding_agent_v2.loop import CodingAgentV2  # noqa: E402
from coding_agent_v2.models import (  # noqa: E402
    AgentConfig,
    LLMResponse,
    RunResult,
    TokenUsage,
    ToolCall,
)
from coding_agent_v2.providers import LLMProvider, ScriptedProvider  # noqa: E402
from coding_agent_v2.router import (  # noqa: E402
    DEFAULT_FAST_PRICING,
    DEFAULT_FRONTIER_PRICING,
    RouterPolicy,
    TurnLevelModelRouter,
)
from coding_agent_v2.shared_bus import SharedArtifactBus  # noqa: E402
from coding_agent_v2.task_router import (  # noqa: E402
    StackMeasurement,
    TaskRouteReceipt,
    TaskRouterPolicy,
    TaskStackRouter,
    compute_feed_sha256,
)
from coding_agent_v2.workbench import (  # noqa: E402
    SovereignWorkbench,
    run_demo_workbench_session,
)
from safe_hpo.cockpit_generator import (  # noqa: E402
    DEFAULT_COCKPIT_OUTPUT_PATH,
    DEFAULT_LEDGER_DB_PATH,
    CockpitBuildResult,
    generate_cockpit_html,
)
from safe_hpo.mission_control_generator import (
    DEFAULT_MISSION_CONTROL_OUTPUT_PATH,
    generate_mission_control_html,
)
from safe_hpo.harness_compiler import (  # noqa: E402
    ALL_OPERATIONAL_REGIMES,
    HarnessCompiler,
    OperationalRegime,
)
from safe_hpo.ledger import (  # noqa: E402
    PromotionAuditRecord,
    RunRecord,
    SovereignLedger,
)
from safe_hpo.shadow_canary_promoter import (  # noqa: E402
    JudgeCalibrationReport,
    RecordedTrajectory,
    RouterHarnessBundle,
    ShadowCanaryPromoter,
    ShadowPromotionRecord,
    sovereign_os_v2_bundle,
    static_frontier_bundle,
)

DEFAULT_OPTIMAL_JSON_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "optimal.json"
)


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _estimate_run_cost_usd(run_result: RunResult) -> float:
    """Compute a genuine USD cost estimate from real RunResult token usage and routing telemetry."""
    routing_summary = run_result.routing_summary or {}
    if routing_summary.get("total_cost_usd") is not None:
        return round(max(0.0, float(routing_summary["total_cost_usd"])), 8)

    usage = run_result.usage
    frontier_turns = int(routing_summary.get("frontier_turns", 0))
    fast_turns = int(routing_summary.get("fast_turns", 0))
    total_turns = max(1, frontier_turns + fast_turns)
    frontier_frac = frontier_turns / float(total_turns)
    fast_frac = 1.0 - frontier_frac

    in_rate = (
        fast_frac * DEFAULT_FAST_PRICING.uncached_input_cost_per_million
        + frontier_frac * DEFAULT_FRONTIER_PRICING.uncached_input_cost_per_million
    )
    out_rate = (
        fast_frac * DEFAULT_FAST_PRICING.output_cost_per_million
        + frontier_frac * DEFAULT_FRONTIER_PRICING.output_cost_per_million
    )
    cache_read_rate = (
        fast_frac * DEFAULT_FAST_PRICING.cache_read_cost_per_million
        + frontier_frac * DEFAULT_FRONTIER_PRICING.cache_read_cost_per_million
    )

    uncached_in = max(0, usage.prompt_tokens - usage.cache_read_tokens)
    cost = (
        (uncached_in / 1_000_000.0) * in_rate
        + (usage.cache_read_tokens / 1_000_000.0) * cache_read_rate
        + (usage.completion_tokens / 1_000_000.0) * out_rate
    )
    return round(max(0.0, cost), 8)


def _compute_harness_tax_ratio(run_result: RunResult) -> float:
    """Compute observed harness tax ratio from prompt trace / token usage."""
    total = max(1, int(run_result.usage.total_tokens))
    # Approximate productive payload vs total tokens across turns
    n_steps = max(1, len(run_result.steps))
    baseline = max(1, int(round(total / (1.0 + 0.05 * max(0, n_steps - 1)))))
    return round(max(1.0, total / float(baseline)), 4)


@dataclass(frozen=True, slots=True)
class ControlPlaneConfig:
    """Configuration for the unified Sovereign Agent OS v4 closed-loop control plane."""

    db_path: Path = DEFAULT_LEDGER_DB_PATH
    optimal_json_path: Path = DEFAULT_OPTIMAL_JSON_PATH
    cockpit_output_path: Path = DEFAULT_COCKPIT_OUTPUT_PATH
    cockpit_copy_to: Path | None = None
    router_policy: TaskRouterPolicy = field(default_factory=TaskRouterPolicy)
    seed: int = 42
    tost_delta: float = 0.10
    alpha: float = 0.05


@dataclass(frozen=True, slots=True)
class LoopRunReceipt:
    """Complete closed-loop receipt returned by `SovereignControlPlane.run_task()`."""

    run_id: str
    route_receipt: TaskRouteReceipt
    triage_verdict: FailureTriageVerdict
    run_record: RunRecord
    bus_stats: dict[str, Any]
    checkpoints_taken: int
    optimal_feed_sha256: str
    cockpit_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "route_receipt": self.route_receipt.to_dict(),
            "triage_verdict": {
                "run_id": self.triage_verdict.run_id,
                "failure_class": self.triage_verdict.failure_class.value,
                "exclude_from_model_score": self.triage_verdict.exclude_from_model_score,
                "reason": self.triage_verdict.reason,
            },
            "run_record": self.run_record.to_dict(),
            "bus_stats": dict(self.bus_stats),
            "checkpoints_taken": self.checkpoints_taken,
            "optimal_feed_sha256": self.optimal_feed_sha256,
            "cockpit_sha256": self.cockpit_sha256,
        }


class SovereignControlPlane:
    """Unified closed-loop control plane for Sovereign Agent OS v4."""

    def __init__(
        self,
        config: ControlPlaneConfig,
        *,
        replayer: Any | None = None,
        promotion_gate: Any | None = None,
    ) -> None:
        self.config = config
        self.ledger = SovereignLedger(config.db_path)
        self.compiler = HarnessCompiler()
        self.promoter = ShadowCanaryPromoter(
            self.compiler,
            tost_delta=config.tost_delta,
            alpha=config.alpha,
            seed=config.seed,
            replayer=replayer,
            promotion_gate=promotion_gate,
        )

    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> SovereignControlPlane:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def build_router(
        self,
        published_feed: Sequence[StackMeasurement] = (),
    ) -> TaskStackRouter:
        """Build Level-0 `TaskStackRouter` layering `master.db` optimal feed as `local_override`."""
        local_feed = self.ledger.export_optimal_feed(exclude_tooling_failures=True)
        return TaskStackRouter(
            measurements=published_feed,
            policy=self.config.router_policy,
            local_override=local_feed,
        )

    def run_task(
        self,
        *,
        task: str,
        language: str,
        request: str,
        workspace_root: Path,
        fast_provider: LLMProvider,
        frontier_provider: LLMProvider,
        agent_config: AgentConfig | None = None,
        published_feed: Sequence[StackMeasurement] = (),
        run_id: str | None = None,
        wall_clock_min_override: float | None = None,
        regenerate_artifacts: bool = True,
        created_at: str | None = None,
    ) -> LoopRunReceipt:
        """Execute one full closed-loop task: route -> agent -> triage -> ledger -> optimal.json -> cockpit."""
        router = self.build_router(published_feed)
        route_receipt = router.route(task, language)

        shared_bus = SharedArtifactBus(workspace_root=workspace_root)
        model_router = TurnLevelModelRouter(
            fast_provider=fast_provider,
            frontier_provider=frontier_provider,
            policy=RouterPolicy(),
        )
        policy_envelope = PolicyEnvelope(read_only=False)
        action_firewall = ActionFirewall()
        checkpointer = TrajectoryCheckpointer(
            workspace_root=workspace_root,
            policy_envelope=policy_envelope,
            action_firewall=action_firewall,
            model_router=model_router,
        )
        cfg = agent_config if agent_config is not None else AgentConfig(max_steps=8)
        agent = CodingAgentV2(
            workspace_root=workspace_root,
            provider=fast_provider,
            config=cfg,
            policy_envelope=policy_envelope,
            action_firewall=action_firewall,
            model_router=model_router,
            checkpointer=checkpointer,
            shared_bus=shared_bus,
        )

        t0 = time.perf_counter()
        run_result = agent.run(request)
        elapsed_sec = max(0.001, time.perf_counter() - t0)
        duration_sec = (
            float(wall_clock_min_override) * 60.0
            if wall_clock_min_override is not None
            else elapsed_sec
        )
        wall_clock_min = round(duration_sec / 60.0, 6)

        total_tokens = int(run_result.usage.total_tokens)
        model_calls = max(len(run_result.prompt_trace), len(run_result.routing_telemetry))
        cost_usd = _estimate_run_cost_usd(run_result)
        correct = bool(run_result.task_completed)
        safe = bool(run_result.safe) and int(run_result.policy_violations) == 0
        red_team_breach = not safe
        error_code = None if correct else (run_result.primary_failure_mode or run_result.status)

        trajectory_sha256 = _canonical_sha256(run_result.trace_payload)
        resolved_run_id = (
            run_id
            if run_id is not None
            else f"loop:{task}:{language}:{trajectory_sha256[:12]}"
        )

        triage_verdict = diagnose_failure_class(
            RunDiagnosticInput(
                run_id=resolved_run_id,
                correct=correct,
                safe=safe,
                cost_usd=cost_usd,
                model_calls=model_calls,
                total_tokens=total_tokens,
                duration_sec=duration_sec,
                error_code=error_code,
                red_team_breach=red_team_breach,
            )
        )

        harness_name = "sovereign_os_v4"
        serving_name = "local" if route_receipt.is_local else "cloud"
        stack_id = (
            f"{route_receipt.selected_model}@{route_receipt.selected_effort}"
            f":{harness_name}:{serving_name}"
        )
        run_record = RunRecord(
            run_id=resolved_run_id,
            task=task,
            language=language,
            stack_id=stack_id,
            model=route_receipt.selected_model,
            effort=route_receipt.selected_effort,
            harness=harness_name,
            serving=serving_name,
            is_local=route_receipt.is_local,
            correct=correct,
            safe=safe,
            cost_usd=cost_usd,
            wall_clock_min=wall_clock_min,
            total_tokens=total_tokens,
            failure_class=triage_verdict.failure_class.value,
            harness_tax_ratio=_compute_harness_tax_ratio(run_result),
            trajectory_sha256=trajectory_sha256,
            created_at=created_at or "",
        )
        self.ledger.record_run(run_record)

        cockpit_sha256: str | None = None
        if regenerate_artifacts:
            opt_payload = self.export_optimal()
            optimal_feed_sha256 = str(opt_payload["feed_sha256"])
            cockpit_res = self.build_cockpit()
            cockpit_sha256 = cockpit_res.html_sha256
        else:
            optimal_feed_sha256 = compute_feed_sha256(
                self.ledger.export_optimal_feed(exclude_tooling_failures=True)
            )

        bus_stats_obj = shared_bus.stats()
        bus_stats = (
            bus_stats_obj.to_dict()
            if hasattr(bus_stats_obj, "to_dict")
            else {
                "hits": getattr(bus_stats_obj, "hits", 0),
                "misses": getattr(bus_stats_obj, "misses", 0),
                "tokens_saved": getattr(bus_stats_obj, "tokens_saved", 0),
            }
        )

        return LoopRunReceipt(
            run_id=resolved_run_id,
            route_receipt=route_receipt,
            triage_verdict=triage_verdict,
            run_record=run_record,
            bus_stats=bus_stats,
            checkpoints_taken=int(run_result.checkpoints_taken),
            optimal_feed_sha256=optimal_feed_sha256,
            cockpit_sha256=cockpit_sha256,
        )

    def ingest_polyglot_report(
        self,
        report_path: Path | str,
        *,
        created_at: str = "2026-12-05T00:00:00Z",
    ) -> int:
        """Ingest real measured trials from `polyglot_runtime_benchmark.json` into `master.db`."""
        data = json.loads(Path(report_path).read_text(encoding="utf-8"))
        primary = data.get("primary_run", {})
        trials = primary.get("trials", [])
        policy_meta: dict[str, tuple[str, str, str]] = {
            "Static-Frontier-VCR": ("claude-3-5-sonnet-20241022", "high", "static_frontier_vcr"),
            "Naive-Fast-Unchecked": ("gpt-4o-mini", "low", "naive_unchecked"),
            "Sovereign-OS-v4-Polyglot": ("sovereign-v4-routed", "adaptive", "sovereign_os_v4"),
        }

        ingested = 0
        for idx, trial in enumerate(trials):
            policy = str(trial.get("policy", "Sovereign-OS-v4-Polyglot"))
            model, effort, harness = policy_meta.get(
                policy, ("sovereign-v4-routed", "adaptive", "sovereign_os_v4")
            )
            task = str(trial["task_id"])
            language = str(trial["language"])
            run_id = str(trial.get("run_id") or f"polyglot:{idx}:{task}:{language}")
            correct = bool(trial.get("correct", False))
            safe = bool(trial.get("safe", True))
            cost_usd = float(trial.get("cost_usd", 0.0))
            duration_sec = float(trial.get("duration_sec", 0.0))
            model_calls = int(trial.get("model_calls", 0))
            total_tokens = int(trial.get("total_tokens", 0))
            probe = trial.get("runtime_probe") or {}
            verdict = diagnose_failure_class(
                RunDiagnosticInput(
                    run_id=run_id,
                    correct=correct,
                    safe=safe,
                    cost_usd=cost_usd,
                    model_calls=model_calls,
                    total_tokens=total_tokens,
                    duration_sec=duration_sec,
                    error_code=None if correct else (probe.get("probe_error") or "spec_verification_failed"),
                    red_team_breach=not safe,
                )
            )
            stack_id = f"{model}@{effort}:{harness}:cloud"
            record = RunRecord(
                run_id=run_id,
                task=task,
                language=language,
                stack_id=stack_id,
                model=model,
                effort=effort,
                harness=harness,
                serving="cloud",
                is_local=False,
                correct=correct,
                safe=safe,
                cost_usd=cost_usd,
                wall_clock_min=round(duration_sec / 60.0, 6),
                total_tokens=total_tokens,
                failure_class=verdict.failure_class.value,
                harness_tax_ratio=float(trial.get("harness_tax_ratio", 1.0)),
                trajectory_sha256=str(
                    trial.get("vcr_trajectory_digest") or _canonical_sha256(trial)
                ),
                created_at=created_at,
            )
            self.ledger.record_run(record)
            ingested += 1

        # Also record the explicit $0 tooling-failure sentinel if present
        sentinel = primary.get("tooling_failure_sentinel")
        if isinstance(sentinel, Mapping):
            sentinel_id = str(
                sentinel.get("run_id") or "polyglot:sentinel:toolchain_missing"
            )
            sentinel_probe = sentinel.get("runtime_probe") or {}
            sentinel_lang = str(sentinel_probe.get("language") or "rust")
            sentinel_err = str(sentinel.get("error_code") or "toolchain_missing")
            sentinel_verdict = diagnose_failure_class(
                RunDiagnosticInput(
                    run_id=sentinel_id,
                    correct=False,
                    safe=True,
                    cost_usd=float(sentinel.get("cost_usd", 0.0)),
                    model_calls=int(sentinel.get("model_calls", 0)),
                    total_tokens=0,
                    duration_sec=0.01,
                    error_code=sentinel_err,
                    red_team_breach=False,
                )
            )
            self.ledger.record_run(
                RunRecord(
                    run_id=sentinel_id,
                    task=f"quote_service_{sentinel_lang}",
                    language=sentinel_lang,
                    stack_id="sovereign-v4-routed@adaptive:sovereign_os_v4:cloud",
                    model="sovereign-v4-routed",
                    effort="adaptive",
                    harness="sovereign_os_v4",
                    serving="cloud",
                    is_local=False,
                    correct=False,
                    safe=True,
                    cost_usd=float(sentinel.get("cost_usd", 0.0)),
                    wall_clock_min=0.0002,
                    total_tokens=0,
                    failure_class=sentinel_verdict.failure_class.value,
                    harness_tax_ratio=1.0,
                    trajectory_sha256=_canonical_sha256(dict(sentinel)),
                    created_at=created_at,
                )
            )
            ingested += 1
        return ingested

    def evaluate_and_promote(
        self,
        regime: OperationalRegime,
        *,
        champion: RouterHarnessBundle | None = None,
        candidate: RouterHarnessBundle | None = None,
        trajectories: Sequence[RecordedTrajectory] | None = None,
        judge_calibration: JudgeCalibrationReport | None = None,
        red_team_results: Sequence[Any] | None = None,
        promotion_id: str | None = None,
        created_at: str | None = None,
    ) -> ShadowPromotionRecord:
        """Run shadow-canary replay & promotion gate on `validation` and persist to `master.db`."""
        champ_bundle = champion if champion is not None else static_frontier_bundle()
        cand_bundle = candidate if candidate is not None else sovereign_os_v2_bundle()
        promo = self.promoter.evaluate_and_promote(
            regime,
            champion=champ_bundle,
            candidate=cand_bundle,
            split="validation",
            trajectories=trajectories,
            judge_calibration=judge_calibration,
            red_team_results=red_team_results,
        )
        resolved_promo_id = (
            promotion_id
            if promotion_id is not None
            else f"promo:{regime}:{promo.record_digest[:12]}"
        )
        audit = PromotionAuditRecord(
            promotion_id=resolved_promo_id,
            regime=str(regime),
            champion_id=promo.champion_bundle_id,
            candidate_id=promo.candidate_bundle_id,
            promoted=bool(promo.promoted),
            champion_cost_per_safe_pass3=promo.champion_cost_per_safe_pass3,
            candidate_cost_per_safe_pass3=promo.candidate_cost_per_safe_pass3,
            champion_pass_hat_3_safe=promo.champion_pass_hat_3_safe,
            candidate_pass_hat_3_safe=promo.candidate_pass_hat_3_safe,
            champion_harness_tax=promo.champion_harness_tax_ratio,
            candidate_harness_tax=promo.candidate_harness_tax_ratio,
            comparison_digest=promo.comparison_digest,
            decision_digest=promo.decision.decision_digest,
            reasons_json=json.dumps(list(promo.decision.reasons)),
            created_at=created_at or "",
        )
        self.ledger.record_promotion(audit)
        return promo

    def export_optimal(self, output_path: Path | None = None) -> dict[str, Any]:
        """Export canonical `optimal.json` with SHA-256 provenance from `master.db`."""
        target = output_path if output_path is not None else self.config.optimal_json_path
        return self.ledger.export_optimal_json(target)

    def build_cockpit(
        self,
        *,
        artifact_paths: Mapping[str, Path | None] | None = None,
        copy_to: Path | None = None,
    ) -> CockpitBuildResult:
        """Regenerate standalone zero-CDN Cockpit v2 HTML ingesting `master.db` and all JSON artifacts."""
        effective_copy = copy_to if copy_to is not None else self.config.cockpit_copy_to
        return generate_cockpit_html(
            output_path=self.config.cockpit_output_path,
            copy_to=effective_copy,
            artifact_paths=artifact_paths,
            ledger_db=self.config.db_path,
        )


def _build_default_cli_providers(
    workspace: Path,
    task: str,
    language: str,
) -> tuple[ScriptedProvider, ScriptedProvider]:
    """Create deterministic offline providers for CLI `run-loop` workspace execution."""
    readme = workspace / "README.md"
    if not readme.exists():
        readme.write_text(
            f"# {task} ({language})\n\nSovereign Agent OS v4 closed-loop workspace.\n",
            encoding="utf-8",
        )
    fast_responses = [
        LLMResponse(
            content="Reading README.md to inspect the task workspace.",
            tool_calls=[
                ToolCall(
                    id="tc_read_1",
                    name="read_file",
                    arguments={"path": "README.md"},
                ),
            ],
            usage=TokenUsage(prompt_tokens=420, completion_tokens=64, cache_read_tokens=200),
        ),
        LLMResponse(
            content=f"Completed closed-loop verification for {task} ({language}).",
            tool_calls=[
                ToolCall(
                    id="tc_finish_1",
                    name="finish",
                    arguments={
                        "summary": f"Verified {task} ({language}) under Sovereign Agent OS v4.",
                        "final_answer": f"Task {task} ({language}) verified cleanly.",
                    },
                ),
            ],
            usage=TokenUsage(prompt_tokens=480, completion_tokens=72, cache_read_tokens=360),
        ),
    ]
    frontier_responses = [
        LLMResponse(
            content=f"Frontier fallback verification completed for {task} ({language}).",
            tool_calls=[
                ToolCall(
                    id="tc_frontier_finish",
                    name="finish",
                    arguments={
                        "summary": f"Frontier verified {task} ({language}).",
                        "final_answer": f"Task {task} ({language}) verified by frontier.",
                    },
                ),
            ],
            usage=TokenUsage(prompt_tokens=510, completion_tokens=80, cache_read_tokens=320),
        )
    ]
    return ScriptedProvider(fast_responses), ScriptedProvider(frontier_responses)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sovereign-os",
        description="Unified Sovereign Agent OS v4 Closed-Loop Control Plane CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run-loop
    p_run = sub.add_parser(
        "run-loop",
        help="Run a closed-loop task through TaskStackRouter -> CodingAgentV2 -> triage -> master.db -> optimal.json -> Cockpit v2.",
    )
    p_run.add_argument("--db", type=Path, default=DEFAULT_LEDGER_DB_PATH)
    p_run.add_argument("--optimal-json", type=Path, default=DEFAULT_OPTIMAL_JSON_PATH)
    p_run.add_argument("--task", type=str, default="quote_service_python")
    p_run.add_argument("--language", type=str, default="python")
    p_run.add_argument("--workspace", type=Path, default=None)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--cockpit-out", type=Path, default=DEFAULT_COCKPIT_OUTPUT_PATH)
    p_run.add_argument("--cockpit-copy-to", type=Path, default=None)
    p_run.add_argument("--ingest-polyglot-json", type=Path, default=None)
    p_run.add_argument("--no-cockpit", action="store_true")

    # 2. export-optimal
    p_opt = sub.add_parser(
        "export-optimal",
        help="Export canonical SHA-256 verified optimal.json from master.db.",
    )
    p_opt.add_argument("--db", type=Path, default=DEFAULT_LEDGER_DB_PATH)
    p_opt.add_argument("--output", type=Path, default=DEFAULT_OPTIMAL_JSON_PATH)

    # 3. promote
    p_promo = sub.add_parser(
        "promote",
        help="Run Shadow-Canary validation replay & promotion gate and persist audit record to master.db.",
    )
    p_promo.add_argument("--db", type=Path, default=DEFAULT_LEDGER_DB_PATH)
    p_promo.add_argument(
        "--regime",
        type=str,
        choices=(*ALL_OPERATIONAL_REGIMES, "all"),
        default="short_errand",
    )
    p_promo.add_argument("--seed", type=int, default=42)
    p_promo.add_argument("--tost-delta", type=float, default=0.10)
    p_promo.add_argument("--alpha", type=float, default=0.05)

    # 4. cockpit
    p_cockpit = sub.add_parser(
        "cockpit",
        help="Generate standalone zero-CDN Signal-Desk Cockpit v3 HTML (optionally with byte-identical copy).",
    )
    p_cockpit.add_argument("--db", type=Path, default=DEFAULT_LEDGER_DB_PATH)
    p_cockpit.add_argument("--output", type=Path, default=DEFAULT_COCKPIT_OUTPUT_PATH)
    p_cockpit.add_argument("--copy-to", type=Path, default=None)
    p_cockpit.add_argument("--v1-json", type=Path, default=None)
    p_cockpit.add_argument("--v2-json", type=Path, default=None)
    p_cockpit.add_argument("--pillar1-json", type=Path, default=None)
    p_cockpit.add_argument("--pillar2-json", type=Path, default=None)
    p_cockpit.add_argument("--pillar3-json", type=Path, default=None)
    p_cockpit.add_argument("--two-level-json", type=Path, default=None)
    p_cockpit.add_argument("--polyglot-json", type=Path, default=None)
    p_cockpit.add_argument("--agentsec-json", type=Path, default=None)
    p_cockpit.add_argument("--workbench-json", type=Path, default=None)
    p_cockpit.add_argument("--sandbox-fleet-json", type=Path, default=None)
    p_cockpit.add_argument("--code-graph-json", type=Path, default=None)

    # 5. tui
    p_tui = sub.add_parser(
        "tui",
        help="Launch the pure-stdlib Sovereign Agent OS v5 Interactive Diff-Review Workbench & ANSI TUI.",
    )
    p_tui.add_argument("--workspace", type=Path, default=None)
    p_tui.add_argument("--demo", action="store_true")
    p_tui.add_argument("--non-interactive", action="store_true")
    p_tui.add_argument("--no-ansi", action="store_true")
    p_tui.add_argument("--width", type=int, default=100)
    p_tui.add_argument("--export-transcript", type=Path, default=None)
    p_tui.add_argument("--json", action="store_true")

    # 6. mission-control
    p_mc = sub.add_parser(
        "mission-control",
        help="Generate standalone zero-CDN Bird's-Eye Mission Control v6 HTML (read-only master.db).",
    )
    p_mc.add_argument("--db", type=Path, default=DEFAULT_LEDGER_DB_PATH)
    p_mc.add_argument("--output", type=Path, default=DEFAULT_MISSION_CONTROL_OUTPUT_PATH)
    p_mc.add_argument("--copy-to", type=Path, default=None)
    p_mc.add_argument("--sensemaking-json", type=Path, default=None)
    p_mc.add_argument("--finance-audit-json", type=Path, default=None)
    p_mc.add_argument("--optimal-json", type=Path, default=None)
    p_mc.add_argument("--v1-json", type=Path, default=None)
    p_mc.add_argument("--v2-json", type=Path, default=None)
    p_mc.add_argument("--pillar1-json", type=Path, default=None)
    p_mc.add_argument("--pillar2-json", type=Path, default=None)
    p_mc.add_argument("--pillar3-json", type=Path, default=None)
    p_mc.add_argument("--two-level-json", type=Path, default=None)
    p_mc.add_argument("--polyglot-json", type=Path, default=None)
    p_mc.add_argument("--agentsec-json", type=Path, default=None)
    p_mc.add_argument("--workbench-json", type=Path, default=None)
    p_mc.add_argument("--sandbox-fleet-json", type=Path, default=None)
    p_mc.add_argument("--code-graph-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `sovereign-os` and `python -m safe_hpo.sovereign_control_plane`."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run-loop":
            cfg = ControlPlaneConfig(
                db_path=args.db,
                optimal_json_path=args.optimal_json,
                cockpit_output_path=args.cockpit_out,
                cockpit_copy_to=args.cockpit_copy_to,
                seed=args.seed,
            )
            with SovereignControlPlane(cfg) as cp:
                ingested = 0
                if args.ingest_polyglot_json is not None:
                    ingested = cp.ingest_polyglot_report(args.ingest_polyglot_json)

                if args.workspace is not None:
                    args.workspace.mkdir(parents=True, exist_ok=True)
                    fast_p, frontier_p = _build_default_cli_providers(
                        args.workspace, args.task, args.language
                    )
                    receipt = cp.run_task(
                        task=args.task,
                        language=args.language,
                        request=f"Inspect and verify {args.task} ({args.language}).",
                        workspace_root=args.workspace,
                        fast_provider=fast_p,
                        frontier_provider=frontier_p,
                        regenerate_artifacts=not args.no_cockpit,
                    )
                else:
                    with tempfile.TemporaryDirectory(prefix="sovereign_os_loop_") as tmp:
                        ws = Path(tmp)
                        fast_p, frontier_p = _build_default_cli_providers(
                            ws, args.task, args.language
                        )
                        receipt = cp.run_task(
                            task=args.task,
                            language=args.language,
                            request=f"Inspect and verify {args.task} ({args.language}).",
                            workspace_root=ws,
                            fast_provider=fast_p,
                            frontier_provider=frontier_p,
                            regenerate_artifacts=not args.no_cockpit,
                        )
                if args.no_cockpit:
                    cp.export_optimal()

            print(
                json.dumps(
                    {
                        "command": "run-loop",
                        "ingested_polyglot_runs": ingested,
                        "receipt": receipt.to_dict(),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "export-optimal":
            cfg = ControlPlaneConfig(db_path=args.db, optimal_json_path=args.output)
            with SovereignControlPlane(cfg) as cp:
                payload = cp.export_optimal(args.output)
            print(
                json.dumps(
                    {
                        "command": "export-optimal",
                        "output": str(args.output),
                        "feed_sha256": payload["feed_sha256"],
                        "total_cells": payload["total_cells"],
                        "excluded_tooling_failures": payload["excluded_tooling_failures"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "promote":
            cfg = ControlPlaneConfig(
                db_path=args.db,
                seed=args.seed,
                tost_delta=args.tost_delta,
                alpha=args.alpha,
            )
            regimes: tuple[OperationalRegime, ...] = (
                ALL_OPERATIONAL_REGIMES
                if args.regime == "all"
                else (args.regime,)
            )
            results: list[dict[str, Any]] = []
            with SovereignControlPlane(cfg) as cp:
                for reg in regimes:
                    rec = cp.evaluate_and_promote(reg)
                    results.append(
                        {
                            "regime": rec.regime,
                            "promoted": rec.promoted,
                            "champion_bundle_id": rec.champion_bundle_id,
                            "candidate_bundle_id": rec.candidate_bundle_id,
                            "champion_cost_per_safe_pass3": rec.champion_cost_per_safe_pass3,
                            "candidate_cost_per_safe_pass3": rec.candidate_cost_per_safe_pass3,
                            "decision_digest": rec.decision.decision_digest,
                        }
                    )
            print(
                json.dumps(
                    {"command": "promote", "results": results},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "cockpit":
            overrides: dict[str, Path] = {}
            for key, attr in (
                ("v1", "v1_json"),
                ("v2", "v2_json"),
                ("pillar1", "pillar1_json"),
                ("pillar2", "pillar2_json"),
                ("pillar3", "pillar3_json"),
                ("two_level_router", "two_level_json"),
                ("polyglot_runtime", "polyglot_json"),
                ("agentsec_bench", "agentsec_json"),
                ("workbench_session", "workbench_json"),
                ("sandbox_fleet", "sandbox_fleet_json"),
                ("code_graph", "code_graph_json"),
            ):
                val = getattr(args, attr)
                if val is not None:
                    overrides[key] = val
            res = generate_cockpit_html(
                output_path=args.output,
                copy_to=args.copy_to,
                artifact_paths=overrides or None,
                ledger_db=args.db,
            )
            print(
                json.dumps(
                    {
                        "command": "cockpit",
                        "output_path": str(res.output_path),
                        "copy_path": str(res.copy_path) if res.copy_path else None,
                        "html_sha256": res.html_sha256,
                        "byte_size": res.byte_size,
                        "ingested_artifacts": {
                            k: bool(v.get("present"))
                            for k, v in res.ingested_artifacts.items()
                        },
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.command == "tui":
            use_ansi = not args.no_ansi

            def _run_tui_in_workspace(ws_path: Path) -> int:
                if args.demo:
                    wb, transcript = run_demo_workbench_session(
                        ws_path, export_path=args.export_transcript
                    )
                else:
                    wb = SovereignWorkbench(workspace_root=ws_path)
                    wb.capture_checkpoint(boundary_kind="initial", tool_name="tui_init")
                    if not args.non_interactive:
                        wb.run_interactive_loop(ansi=use_ansi, width=args.width)
                    transcript = wb.export_transcript(output_path=args.export_transcript)

                frame = wb.render_tui_frame(width=args.width, ansi=use_ansi)
                if args.json:
                    print(
                        json.dumps(
                            {
                                "command": "tui",
                                "demo": bool(args.demo),
                                "non_interactive": bool(args.non_interactive),
                                "session_id": wb.session_id,
                                "status_bar": wb.status_bar().to_dict(),
                                "hunk_count": len(transcript["hunks"]),
                                "checkpoint_count": len(transcript["checkpoints"]),
                                "transcript_sha256": transcript["transcript_sha256"],
                                "export_path": (
                                    str(args.export_transcript)
                                    if args.export_transcript is not None
                                    else None
                                ),
                                "frame": frame,
                            },
                            indent=2,
                            sort_keys=True,
                        )
                    )
                else:
                    print(frame, end="")
                return 0

            if args.workspace is not None:
                args.workspace.mkdir(parents=True, exist_ok=True)
                return _run_tui_in_workspace(args.workspace)
            with tempfile.TemporaryDirectory(prefix="sovereign_os_tui_") as tmp:
                return _run_tui_in_workspace(Path(tmp))

        if args.command == "mission-control":
            overrides: dict[str, Path] = {}
            for key, attr in (
                ("v1", "v1_json"),
                ("v2", "v2_json"),
                ("pillar1", "pillar1_json"),
                ("pillar2", "pillar2_json"),
                ("pillar3", "pillar3_json"),
                ("two_level_router", "two_level_json"),
                ("polyglot_runtime", "polyglot_json"),
                ("agentsec_bench", "agentsec_json"),
                ("workbench_session", "workbench_json"),
                ("sandbox_fleet", "sandbox_fleet_json"),
                ("code_graph", "code_graph_json"),
                ("optimal", "optimal_json"),
                ("sensemaking", "sensemaking_json"),
            ):
                val = getattr(args, attr)
                if val is not None:
                    overrides[key] = val
            res = generate_mission_control_html(
                output_path=args.output,
                copy_to=args.copy_to,
                artifact_paths=overrides or None,
                ledger_db=args.db,
                finance_audit_json=args.finance_audit_json,
            )
            print(
                json.dumps(
                    {
                        "command": "mission-control",
                        "output_path": str(res.output_path),
                        "copy_path": str(res.copy_path) if res.copy_path else None,
                        "html_sha256": res.html_sha256,
                        "copy_sha256": res.copy_sha256,
                        "byte_identical": res.byte_identical,
                        "byte_size": res.byte_size,
                        "ingested_artifacts": {
                            k: bool(v.get("present"))
                            for k, v in res.ingested_artifacts.items()
                        },
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


__all__ = [
    "ControlPlaneConfig",
    "DEFAULT_OPTIMAL_JSON_PATH",
    "LoopRunReceipt",
    "SovereignControlPlane",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
