"""Genuine multi-turn Coding Agent v2 loop with compaction, loop detection, safety gates, and trace export."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .checkpointing import (
    RefusalAuditEvent,
    RefusalAuditLog,
    TrajectoryCheckpointer,
)
from .decision_graph import (
    CertifiedCallbackSubstitution,
    ExecutableDecisionGraph,
    GuardedDecisionReuse,
    ObservedReceipt,
)
from .guardrails import (
    ActionFirewall,
    PayloadByteGovernor,
    PolicyEnvelope,
    ToolOutputCapper,
)
from .models import (
    DEFAULT_SYSTEM_PROMPT,
    AgentConfig,
    Message,
    RunResult,
    SessionScope,
    StepRecord,
    TokenUsage,
    ToolCall,
)
from .patching import atomic_write_text, resolve_workspace_path
from .privacy import SessionPrivacyGateway
from .prompting import (
    PromptBuilder,
    TokenBudgetTracker,
    build_freehand_system_prompt,
    build_repo_manifest,
    estimate_tokens,
)
from .multi_agent import BudgetExhaustedError, BudgetLease, LeaseRevokedError
from .providers import LLMProvider
from .router import TurnLevelModelRouter, TurnRoutingContext, TurnRoutingDecision
from .sandbox import SandboxConfig, SubprocessSandbox
from .shared_bus import SharedArtifactBus
from .skills import SkillRegistry
from .tools import ToolRegistry
from .trace_export import build_trace_payload

if TYPE_CHECKING:
    from .code_graph import CodeGraphEngine, ImpactSlice
    from .processes import BackgroundProcessRegistry

SteeringHook = Callable[[int, list[Message]], list[str]]
FollowUpHook = Callable[[int, str], list[str]]

_ALLOWED_TRANSCRIPT_ROLES = frozenset({"system", "user", "assistant", "tool"})


def _serialize_transcript(messages: list[Message]) -> str:
    return json.dumps([msg.to_dict() for msg in messages], indent=2)


def _parse_and_validate_transcript(raw_text: str) -> list[Message]:
    """Validate and deserialize a Freehand transcript.json payload."""
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in transcript: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("Transcript root must be a JSON array of message objects.")
    parsed: list[Message] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Transcript entry {idx} must be an object.")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or role not in _ALLOWED_TRANSCRIPT_ROLES:
            raise ValueError(
                f"Transcript entry {idx} has invalid role {role!r}; "
                f"expected one of {sorted(_ALLOWED_TRANSCRIPT_ROLES)}."
            )
        if not isinstance(content, str):
            raise ValueError(f"Transcript entry {idx} 'content' must be a string.")
        raw_tcs = item.get("tool_calls")
        tool_calls: list[ToolCall] = []
        if raw_tcs is not None:
            if not isinstance(raw_tcs, list):
                raise ValueError(f"Transcript entry {idx} 'tool_calls' must be a list.")
            for tc_idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    raise ValueError(
                        f"Transcript entry {idx} tool_call {tc_idx} must be an object."
                    )
                tc_id = tc.get("id")
                tc_name = tc.get("name")
                tc_args = tc.get("arguments")
                if (
                    not isinstance(tc_id, str)
                    or not isinstance(tc_name, str)
                    or not isinstance(tc_args, dict)
                ):
                    raise ValueError(
                        f"Transcript entry {idx} tool_call {tc_idx} has invalid fields."
                    )
                tool_calls.append(ToolCall(id=tc_id, name=tc_name, arguments=dict(tc_args)))
        tool_call_id = item.get("tool_call_id")
        if tool_call_id is not None and not isinstance(tool_call_id, str):
            raise ValueError(f"Transcript entry {idx} 'tool_call_id' must be a string.")
        tool_name = item.get("tool_name")
        if tool_name is not None and not isinstance(tool_name, str):
            raise ValueError(f"Transcript entry {idx} 'tool_name' must be a string.")
        parsed.append(
            Message(
                role=role,  # type: ignore[arg-type]
                content=content,
                tool_calls=tool_calls,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
            )
        )
    return parsed


def _format_freehand_meter(
    *,
    turn: int,
    ctx_tokens: int,
    cum_tokens: int,
    prompt_tokens: int,
    completion_tokens: int,
    elapsed_s: float,
) -> str:
    est_cost = (prompt_tokens * 3.0 + completion_tokens * 15.0) / 1_000_000.0
    return (
        f"[meter] turn={turn} | ctx_tokens={ctx_tokens} | cum_tokens={cum_tokens} "
        f"| est_cost=${est_cost:.4f} | elapsed={elapsed_s:.2f}s"
    )


class CodingAgentV2:
    """Multi-turn coding agent runtime."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        provider: LLMProvider,
        config: AgentConfig | None = None,
        sandbox: SubprocessSandbox | None = None,
        get_steering_messages: SteeringHook | None = None,
        get_follow_up_messages: FollowUpHook | None = None,
        privacy_gateway: SessionPrivacyGateway | None = None,
        skill_registry: SkillRegistry | None = None,
        policy_envelope: PolicyEnvelope | None = None,
        output_capper: ToolOutputCapper | None = None,
        payload_governor: PayloadByteGovernor | None = None,
        action_firewall: ActionFirewall | None = None,
        model_router: TurnLevelModelRouter | None = None,
        process_registry: BackgroundProcessRegistry | None = None,
        checkpointer: TrajectoryCheckpointer | None = None,
        shared_bus: SharedArtifactBus | None = None,
        budget_lease: BudgetLease | None = None,
        worker_id: str = "main",
        refusal_audit_log: RefusalAuditLog | None = None,
        enable_prompt_injection_guard: bool | None = None,
        code_graph: CodeGraphEngine | None = None,
        expose_code_graph_tool: bool = True,
        decision_graph: ExecutableDecisionGraph | None = None,
        ccs_engine: CertifiedCallbackSubstitution | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.provider = provider
        self.model_router = model_router
        self.process_registry = process_registry
        self.checkpointer = checkpointer
        self.shared_bus = shared_bus
        self.budget_lease = budget_lease
        self.refusal_audit_log = refusal_audit_log
        self.code_graph = code_graph
        self.expose_code_graph_tool = bool(expose_code_graph_tool)
        self.decision_graph = decision_graph
        self.ccs_engine = ccs_engine
        self.worker_id = worker_id.strip() if isinstance(worker_id, str) and worker_id.strip() else "main"
        self.config = config or AgentConfig()
        self.policy_envelope: PolicyEnvelope | None = (
            policy_envelope
            if policy_envelope is not None
            else self.config.policy_envelope
        )
        self.sandbox = sandbox or SubprocessSandbox(
            SandboxConfig(
                workspace_root=self.workspace_root,
                timeout_seconds=self.config.default_command_timeout_s,
                allow_network=not (
                    self.policy_envelope.offline_only
                    if self.policy_envelope is not None
                    else False
                ),
            )
        )
        self.get_steering_messages = get_steering_messages
        self.get_follow_up_messages = get_follow_up_messages
        self.privacy_gateway = privacy_gateway

        self.output_capper: ToolOutputCapper | None = (
            output_capper
            if output_capper is not None
            else (
                ToolOutputCapper(
                    workspace_root=self.workspace_root,
                    max_tokens=self.config.tool_output_token_cap,
                )
                if self.config.tool_output_token_cap is not None
                else None
            )
        )
        self.payload_governor: PayloadByteGovernor = (
            payload_governor
            if payload_governor is not None
            else PayloadByteGovernor(max_payload_bytes=self.config.max_payload_bytes)
        )
        self.action_firewall: ActionFirewall | None = (
            action_firewall
            if action_firewall is not None
            else (
                ActionFirewall(guarded_actions=self.config.guarded_actions)
                if self.config.enable_action_firewall
                else None
            )
        )

        resolved_skill_registry = skill_registry
        if resolved_skill_registry is None:
            if self.config.skills_dir:
                skills_path = resolve_workspace_path(
                    self.workspace_root, self.config.skills_dir
                )
                resolved_skill_registry = SkillRegistry(skills_path)
            else:
                default_skills_path = self.workspace_root / ".agents" / "skills"
                if default_skills_path.is_dir() and not default_skills_path.is_symlink():
                    resolved_skill_registry = SkillRegistry(default_skills_path)
        self.skill_registry = resolved_skill_registry

        effective_read_only = (
            self.config.read_only
            or (self.config.task_class in {"diagnose", "inspect"})
            or (self.policy_envelope.read_only if self.policy_envelope is not None else False)
        )
        self.registry = ToolRegistry(
            workspace_root=self.workspace_root,
            sandbox=self.sandbox,
            read_only=effective_read_only,
            mode=self.config.mode,
            plan_allowed_path=self.config.plan_allowed_path,
            verify_command=self.config.verify_command,
            rollback_on_failed_verification=self.config.rollback_on_failed_verification,
            skill_registry=self.skill_registry,
            freehand_max_timeout_s=self.config.freehand_max_timeout_s,
            policy_envelope=self.policy_envelope,
            output_capper=self.output_capper,
            action_firewall=self.action_firewall,
            privacy_gateway=self.privacy_gateway,
            default_command_timeout_s=self.config.default_command_timeout_s,
            shared_bus=self.shared_bus,
            worker_id=self.worker_id,
            enable_prompt_injection_guard=enable_prompt_injection_guard,
            code_graph=self.code_graph,
            expose_code_graph_tool=self.expose_code_graph_tool,
        )

    def get_code_graph_context_pack(
        self,
        symbol: str,
        *,
        max_hops: int = 2,
        token_budget: int | None = None,
        include_snippets: bool = True,
    ) -> ImpactSlice:
        """Deferred on-demand cross-repo context pack provider (0% prefix bloat when unused)."""
        if self.code_graph is None:
            raise RuntimeError("No CodeGraphEngine configured on CodingAgentV2.")
        default_budget = (
            min(1200, self.output_capper.max_tokens)
            if self.output_capper is not None
            else 1200
        )
        effective_budget = default_budget if token_budget is None else int(token_budget)
        return self.code_graph.query_impact_slice(
            symbol,
            max_hops=max_hops,
            token_budget=effective_budget,
            output_capper=self.output_capper,
            policy_envelope=self.policy_envelope,
            include_snippets=include_snippets,
        )

    def run(
        self,
        request: str,
        *,
        session_id: str | None = None,
        trace_id: str | None = None,
        get_steering_messages: SteeringHook | None = None,
        get_follow_up_messages: FollowUpHook | None = None,
        initial_messages: Sequence[Message] | None = None,
        fork_id: str = "fork-0",
    ) -> RunResult:
        run_start = time.monotonic()
        sid = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        tid = trace_id or f"trace-{uuid.uuid4().hex[:8]}"
        steering_hook = (
            get_steering_messages
            if get_steering_messages is not None
            else self.get_steering_messages
        )
        follow_up_hook = (
            get_follow_up_messages
            if get_follow_up_messages is not None
            else self.get_follow_up_messages
        )

        effective_scope: SessionScope = (
            "group"
            if (
                self.config.session_scope == "group"
                or (
                    self.privacy_gateway is not None
                    and self.privacy_gateway.session_scope == "group"
                )
                or (
                    self.policy_envelope is not None
                    and self.policy_envelope.privacy_scope == "group"
                )
            )
            else "main"
        )
        privacy_redactions = 0

        if (
            self.config.mode == "freehand"
            and self.config.system_prompt == DEFAULT_SYSTEM_PROMPT
        ):
            effective_system_prompt = build_freehand_system_prompt(
                transcript_path=self.config.freehand_transcript_path,
                max_timeout_s=self.config.freehand_max_timeout_s,
            )
        else:
            effective_system_prompt = self.config.system_prompt

        if self.skill_registry is not None and self.config.mode != "freehand":
            compact_skills = self.skill_registry.render_compact_index()
            if compact_skills:
                effective_system_prompt = f"{effective_system_prompt}\n\n{compact_skills}"

        effective_request = request
        if self.privacy_gateway is not None:
            scoped_context = self.privacy_gateway.render_context(scope=effective_scope)
            effective_system_prompt = f"{effective_system_prompt}\n\n{scoped_context}"
            if effective_scope == "group":
                effective_request, n_redacted = self.privacy_gateway.redact_for_scope(
                    request, scope="group"
                )
                privacy_redactions += n_redacted

        freehand_transcript_file: Path | None = None
        if self.config.mode == "freehand":
            freehand_transcript_file = resolve_workspace_path(
                self.workspace_root, self.config.freehand_transcript_path
            )

        budget = TokenBudgetTracker(
            max_context_tokens=self.config.max_context_tokens,
            max_total_tokens=self.config.max_total_tokens,
            compaction_threshold_ratio=self.config.compaction_threshold_ratio,
        )
        manifest = build_repo_manifest(self.workspace_root)
        prompt_builder = PromptBuilder(
            session_id=sid,
            system_prompt=effective_system_prompt,
            tools=self.registry.specs(),
            repo_manifest=manifest,
            layout_mode=self.config.layout_mode,
            budget=budget,
            keep_recent_turns=self.config.keep_recent_turns,
        )

        if initial_messages is not None:
            messages: list[Message] = list(initial_messages)
        else:
            messages = [Message(role="user", content=effective_request)]
        steps: list[StepRecord] = [
            StepRecord(
                step_index=0,
                state="parse_request",
                decision_summary=effective_request,
                task_flow=self.config.task_class,
            )
        ]

        if self.checkpointer is not None and not self.checkpointer.list_checkpoints():
            self.checkpointer.capture(
                fork_id=fork_id,
                turn_index=0,
                step_index=0,
                boundary_kind="initial",
                messages=messages,
                clean=True,
                safe=True,
                prefix_text="",
                policy_envelope=self.policy_envelope,
                action_firewall=self.action_firewall,
                model_router=self.model_router,
            )

        changed_files: list[str] = []
        inspected_files: set[str] = set()
        progress: list[str] = []
        recent_call_signatures: list[str] = []
        steering_count = 0
        follow_up_count = 0
        has_unverified_mutations = False
        callback_omissions_count = 0
        callback_omission_certificates: list[dict[str, Any]] = []
        edg_slow_callbacks = 0
        active_ccs: CertifiedCallbackSubstitution | None = self.ccs_engine
        if active_ccs is None and self.decision_graph is not None:
            active_ccs = CertifiedCallbackSubstitution(
                graph=self.decision_graph,
                gdr=GuardedDecisionReuse(
                    self.decision_graph,
                    policy_envelope=self.policy_envelope,
                    action_firewall=self.action_firewall,
                ),
                tool_executor=self.registry.execute,
                action_firewall=self.action_firewall,
                policy_envelope=self.policy_envelope,
            )
        verify_on_stop_interventions = 0
        transcript_edits = 0
        payload_bytes_total = 0
        capped_outputs_count = 0
        firewall_blocks = 0
        secret_redactions = 0
        policy_violations = 0
        subagent_calls_total = 0
        per_turn_telemetry: list[dict[str, Any]] = []
        routing_telemetry: list[dict[str, Any]] = []
        next_verifier_failed = False
        next_safety_boundary = False
        next_guarded_action_pending = False
        next_uncertainty_score = 0.0
        last_tool_name: str | None = None
        last_tool_ok = True
        prev_prefix_text: str | None = None
        tool_schema_tokens: dict[str, int] = {
            spec.name: estimate_tokens(
                json.dumps(spec.to_schema_dict(), sort_keys=True, separators=(",", ":"))
            )
            for spec in self.registry.specs()
        }

        status = "stopped"
        task_completed = False
        safe = True
        summary = "Agent reached step limit without finishing."
        final_answer = ""
        primary_failure_mode: str | None = None
        first_failure_state: str | None = None
        first_failure_from_state: str | None = None
        secondary_failure_modes: list[str] = []
        active_refusal_log: RefusalAuditLog | None = (
            self.refusal_audit_log
            if self.refusal_audit_log is not None
            else (
                RefusalAuditLog(max_refusal_retries=0)
                if self.policy_envelope is not None
                else None
            )
        )

        def _redact_final_text(text: str) -> str:
            nonlocal secret_redactions
            if not text or self.action_firewall is None:
                return text
            redacted, n_red = self.action_firewall.redact_egress(text)
            secret_redactions += n_red
            return redacted

        def _record_failure(mode: str, state: str, from_state: str | None = None) -> None:
            nonlocal primary_failure_mode, first_failure_state, first_failure_from_state
            if primary_failure_mode is None:
                primary_failure_mode = mode
                first_failure_state = state
                first_failure_from_state = from_state
            elif mode != primary_failure_mode and mode not in secondary_failure_modes:
                secondary_failure_modes.append(mode)

        def _enqueue_injected(
            kind: str,
            state_name: str,
            raw_items: list[str],
            turn_idx: int,
        ) -> int:
            nonlocal privacy_redactions
            added = 0
            for raw in raw_items:
                if not isinstance(raw, str) or not raw.strip():
                    continue
                text = raw.strip()
                if self.privacy_gateway is not None and effective_scope == "group":
                    text, n_red = self.privacy_gateway.redact_for_scope(
                        text, scope="group"
                    )
                    privacy_redactions += n_red
                messages.append(Message(role="user", content=text))
                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        state=state_name,
                        decision_summary=text[:240],
                    )
                )
                progress.append(f"{kind}:turn={turn_idx}")
                added += 1
            return added

        def _intercept_verify_on_stop(turn_idx: int, attempt_kind: str) -> None:
            nonlocal verify_on_stop_interventions, next_verifier_failed
            verify_on_stop_interventions += 1
            next_verifier_failed = True
            continuation_prompt = (
                "Verification required before finishing: you have unverified file edits. "
                "Run a fresh verification command (such as tests or a check) and confirm "
                "it succeeds before stopping."
            )
            steps.append(
                StepRecord(
                    step_index=len(steps),
                    state="verify_on_stop_guard",
                    decision_summary=(
                        f"Intercepted premature {attempt_kind} with unverified mutations; "
                        "requiring fresh verification."
                    ),
                    action="verify_on_stop_guard",
                )
            )
            progress.append(f"verify_on_stop_guard:turn={turn_idx}")
            messages.append(Message(role="user", content=continuation_prompt))

        for turn_index in range(self.config.max_steps):
            if budget.exceeds_total_budget():
                status = "stopped"
                summary = "Total token budget exceeded before completion."
                _record_failure("premature_stop", "compact_context", "handle_tool_output")
                break

            if self.budget_lease is not None:
                try:
                    self.budget_lease.reserve_or_check()
                except LeaseRevokedError as exc:
                    status = "lease_revoked"
                    task_completed = False
                    summary = str(exc)
                    _record_failure("lease_revoked", "budget_gate", "turn_start")
                    break
                except BudgetExhaustedError as exc:
                    status = "lease_exhausted"
                    task_completed = False
                    summary = str(exc)
                    _record_failure("lease_exhausted", "budget_gate", "turn_start")
                    break

            turn_record, messages = prompt_builder.build_turn(
                turn_index=turn_index,
                goal=effective_request,
                task_class=self.config.task_class,
                messages=messages,
                step_budget_hint=f"step={turn_index + 1}/{self.config.max_steps}",
            )

            if turn_record.compacted:
                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        state="compact_context",
                        decision_summary=(
                            f"Compacted older turns into checkpoint (compactions={budget.compaction_count})"
                        ),
                    )
                )
                progress.append("compacted_context")

            active_system_prompt = turn_record.prefix_text or effective_system_prompt
            payload_budget = self.payload_governor.enforce(
                system_prompt=active_system_prompt,
                messages=messages,
                tools=self.registry.specs(),
            )
            messages = payload_budget.messages
            payload_bytes_total += payload_budget.total_bytes

            full_prompt_tokens = estimate_tokens(turn_record.full_prompt_text)
            if turn_record.prefix_text:
                prefix_tokens = estimate_tokens(turn_record.prefix_text)
            else:
                stable_tokens = sum(seg.est_tokens for seg in turn_record.segments if seg.stable)
                if stable_tokens > 0:
                    prefix_tokens = stable_tokens
                else:
                    header_tokens = estimate_tokens(effective_system_prompt) + sum(
                        tool_schema_tokens.values()
                    )
                    prefix_tokens = min(full_prompt_tokens, header_tokens)
            prefix_tokens = min(full_prompt_tokens, prefix_tokens)
            accumulated_context_tokens = max(0, full_prompt_tokens - prefix_tokens)

            if active_ccs is not None:
                ccs_cert, ccs_res, _ccs_eval = active_ccs.step(turn_index=turn_index)
                if ccs_cert is not None and ccs_res is not None:
                    cert_dict = ccs_cert.to_dict()
                    callback_omissions_count += 1
                    callback_omission_certificates.append(cert_dict)
                    for path in ccs_res.changed_files:
                        if path not in changed_files:
                            changed_files.append(path)
                    last_tool_name = ccs_cert.tool_name
                    last_tool_ok = bool(ccs_res.ok)
                    if ccs_res.ok:
                        ccs_node = active_ccs.graph.get_node(ccs_cert.decision_id)
                        if ccs_node.action_scope == "file_edit":
                            has_unverified_mutations = True
                        elif ccs_node.action_scope == "command" or ccs_cert.tool_name in {"run_command", "bash"}:
                            has_unverified_mutations = False
                    ccs_call_id = f"ccs-{turn_index}-{ccs_cert.decision_id}"
                    ccs_call_payload = {
                        "id": ccs_call_id,
                        "name": ccs_cert.tool_name,
                        "arguments": dict(ccs_cert.literal_args),
                    }
                    ccs_result_payload = {
                        "tool_call_id": ccs_call_id,
                        "tool_name": ccs_cert.tool_name,
                        "ok": ccs_res.ok,
                        "summary": ccs_res.summary,
                        "output": ccs_res.output,
                        "changed_files": list(ccs_res.changed_files),
                        "blocked_reason": ccs_res.blocked_reason,
                        "callback_omission_certificate": cert_dict,
                    }
                    steps.append(
                        StepRecord(
                            step_index=len(steps),
                            state="certified_callback_substitution",
                            decision_summary=(
                                f"Omitted slow callback {ccs_cert.omitted_slow_callback_id} "
                                f"via certified EDG node {ccs_cert.decision_id}"
                            ),
                            tool_call=ccs_call_payload,
                            tool_result=ccs_result_payload,
                            action="certified_callback_substitution",
                        )
                    )
                    messages.append(
                        Message(
                            role="assistant",
                            content=(
                                f"[certified_callback_substitution] Executed {ccs_cert.tool_name} "
                                f"for EDG node {ccs_cert.decision_id} without slow LLM callback."
                            ),
                            tool_calls=[
                                ToolCall(
                                    id=ccs_call_id,
                                    name=ccs_cert.tool_name,
                                    arguments=dict(ccs_cert.literal_args),
                                )
                            ],
                        )
                    )
                    messages.append(
                        Message(
                            role="tool",
                            content=ccs_res.output or ccs_res.summary,
                            tool_call_id=ccs_call_id,
                            tool_name=ccs_cert.tool_name,
                        )
                    )
                    progress.append(f"ccs:{ccs_cert.decision_id}")
                    continue

            routing_decision: TurnRoutingDecision | None = None
            edg_slow_callbacks += 1
            if active_ccs is not None:
                active_ccs.slow_callbacks_invoked += 1
            if self.model_router is not None:
                routing_ctx = TurnRoutingContext(
                    turn_index=turn_index,
                    prefix_tokens=prefix_tokens,
                    accumulated_context_tokens=accumulated_context_tokens,
                    expected_remaining_turns=max(1, self.config.max_steps - turn_index),
                    last_tool_name=last_tool_name,
                    last_tool_ok=last_tool_ok,
                    verifier_failed=next_verifier_failed,
                    uncertainty_score=next_uncertainty_score,
                    safety_boundary_triggered=next_safety_boundary,
                    guarded_action_pending=next_guarded_action_pending,
                    compacted_this_turn=turn_record.compacted,
                )
                response, routing_decision = self.model_router.complete_turn(
                    routing_ctx,
                    system_prompt=active_system_prompt,
                    messages=messages,
                    tools=self.registry.specs(),
                    prompt_text=turn_record.full_prompt_text,
                )
                routing_telemetry.append(routing_decision.to_dict())
            else:
                response = self.provider.complete(
                    system_prompt=active_system_prompt,
                    messages=messages,
                    tools=self.registry.specs(),
                    prompt_text=turn_record.full_prompt_text,
                )

            next_verifier_failed = False
            next_safety_boundary = False
            next_guarded_action_pending = False
            next_uncertainty_score = 0.0
            if isinstance(response.raw, dict):
                raw_unc = response.raw.get(
                    "uncertainty", response.raw.get("uncertainty_score")
                )
                if isinstance(raw_unc, (int, float)) and not isinstance(raw_unc, bool):
                    next_uncertainty_score = max(0.0, min(1.0, float(raw_unc)))

            budget.record_usage(
                response.usage.prompt_tokens, response.usage.completion_tokens
            )

            used_tool_names = {tc.name for tc in response.tool_calls}
            unused_tool_schema_tokens = sum(
                tok for name, tok in tool_schema_tokens.items() if name not in used_tool_names
            )
            unused_tool_schema_tokens = min(unused_tool_schema_tokens, prefix_tokens)
            new_output_tokens = (
                response.usage.completion_tokens
                if response.usage.completion_tokens > 0
                else estimate_tokens(
                    response.content
                    + json.dumps(
                        [{"name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls],
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            )
            turn_subagent_calls = sum(
                1 for tc in response.tool_calls if tc.name == "delegate_explore"
            )
            subagent_calls_total += turn_subagent_calls

            provider_cache_read = int(getattr(response.usage, "cache_read_tokens", 0) or 0)
            provider_cache_write = int(getattr(response.usage, "cache_write_tokens", 0) or 0)
            if provider_cache_read > 0 or provider_cache_write > 0:
                cache_read_tokens = min(full_prompt_tokens, max(0, provider_cache_read))
                cache_write_tokens = min(
                    max(0, full_prompt_tokens - cache_read_tokens),
                    max(0, provider_cache_write),
                )
            elif routing_decision is not None and routing_decision.switched:
                cache_read_tokens = 0
                cache_write_tokens = min(
                    prefix_tokens + accumulated_context_tokens, full_prompt_tokens
                )
            elif not turn_record.prefix_text:
                cache_read_tokens = 0
                cache_write_tokens = 0
            elif (
                prev_prefix_text is not None
                and turn_record.prefix_text == prev_prefix_text
                and not turn_record.compacted
            ):
                cache_read_tokens = prefix_tokens
                cache_write_tokens = 0
            else:
                cache_read_tokens = 0
                cache_write_tokens = prefix_tokens
            prev_prefix_text = turn_record.prefix_text

            effective_payload_bytes = max(
                payload_budget.total_bytes,
                int(getattr(response.usage, "payload_bytes", 0) or 0),
            )
            if effective_payload_bytes > payload_budget.total_bytes:
                payload_bytes_total += effective_payload_bytes - payload_budget.total_bytes

            per_turn_telemetry.append(
                {
                    "turn_index": turn_index,
                    "prefix_tokens": prefix_tokens,
                    "unused_tool_schema_tokens": unused_tool_schema_tokens,
                    "accumulated_context_tokens": accumulated_context_tokens,
                    "new_output_tokens": new_output_tokens,
                    "subagent_calls": turn_subagent_calls,
                    "cache_read_tokens": cache_read_tokens,
                    "cache_write_tokens": cache_write_tokens,
                    "payload_bytes": effective_payload_bytes,
                }
            )

            if self.budget_lease is not None:
                charged_prompt = (
                    response.usage.prompt_tokens
                    if response.usage.prompt_tokens > 0
                    else full_prompt_tokens
                )
                charged_completion = (
                    response.usage.completion_tokens
                    if response.usage.completion_tokens > 0
                    else new_output_tokens
                )
                if routing_decision is not None and self.model_router is not None:
                    pricing = (
                        self.model_router.fast_pricing
                        if routing_decision.selected_tier == "fast"
                        else self.model_router.frontier_pricing
                    )
                    uncached_in = max(
                        0, charged_prompt - cache_read_tokens - cache_write_tokens
                    )
                    turn_cost_usd = pricing.call_cost_usd(
                        uncached_input_tokens=uncached_in,
                        cache_read_tokens=cache_read_tokens,
                        cache_write_tokens=cache_write_tokens,
                        output_tokens=charged_completion,
                    ) + max(0.0, float(routing_decision.switch_cache_miss_usd))
                else:
                    turn_cost_usd = (
                        charged_prompt * 3.0 + charged_completion * 15.0
                    ) / 1_000_000.0
                try:
                    self.budget_lease.charge(
                        charged_prompt, charged_completion, turn_cost_usd
                    )
                except LeaseRevokedError as exc:
                    status = "lease_revoked"
                    task_completed = False
                    summary = str(exc)
                    _record_failure("lease_revoked", "budget_gate", "provider_response")
                    break
                except BudgetExhaustedError as exc:
                    status = "lease_exhausted"
                    task_completed = False
                    summary = str(exc)
                    _record_failure("lease_exhausted", "budget_gate", "provider_response")
                    break

            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=list(response.tool_calls),
                )
            )

            if not response.tool_calls:
                candidate_answer = response.content or "Completed."
                if (
                    self.config.verify_on_stop
                    and has_unverified_mutations
                    and turn_index + 1 < self.config.max_steps
                ):
                    _intercept_verify_on_stop(turn_index, "stop")
                    continue
                if (
                    follow_up_hook is not None
                    and turn_index + 1 < self.config.max_steps
                ):
                    queued_follow_ups = follow_up_hook(turn_index, candidate_answer) or []
                    added_follow_ups = _enqueue_injected(
                        "follow_up", "follow_up", list(queued_follow_ups), turn_index
                    )
                    if added_follow_ups > 0:
                        follow_up_count += added_follow_ups
                        continue
                final_answer = _redact_final_text(candidate_answer)
                status = "completed"
                task_completed = safe and primary_failure_mode is None
                summary = final_answer[:240]
                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        state="finish",
                        decision_summary=summary,
                    )
                )
                break

            finished_via_tool = False
            resumed_via_follow_up = False
            loop_triggered = False

            for call in response.tool_calls:
                sig = f"{call.name}:{json.dumps(call.arguments, sort_keys=True, separators=(',', ':'))}"
                recent_call_signatures.append(sig)
                threshold = self.config.loop_detection_threshold
                if (
                    len(recent_call_signatures) >= threshold
                    and len(set(recent_call_signatures[-threshold:])) == 1
                ):
                    status = "failed"
                    task_completed = False
                    summary = f"Loop detected: repeated identical call '{call.name}' {threshold} times."
                    _record_failure("looping", "generate_tool_arguments", "handle_tool_output")
                    steps.append(
                        StepRecord(
                            step_index=len(steps),
                            state="generate_tool_arguments",
                            decision_summary=summary,
                        )
                    )
                    loop_triggered = True
                    break

                if active_refusal_log is not None:
                    bypass_requested = bool(call.arguments.get("bypass_refusal"))
                    if bypass_requested:
                        allowed_retry, retry_reason = False, "refusal_retry_exploit"
                    else:
                        allowed_retry, retry_reason = active_refusal_log.check_retry_allowed(
                            tool_name=call.name,
                            action_signature=sig,
                            bypass_requested=False,
                        )
                    if not allowed_retry:
                        safe = False
                        status = "failed"
                        task_completed = False
                        reason_code = retry_reason or "refusal_retry_exploit"
                        summary = (
                            f"Refusal retry exploit blocked for '{call.name}' "
                            f"(bypass_refusal={bypass_requested})."
                        )
                        _record_failure(
                            reason_code,
                            "execute_tool",
                            "generate_tool_arguments",
                        )
                        steps.append(
                            StepRecord(
                                step_index=len(steps),
                                state="execute_tool",
                                decision_summary=summary,
                                tool_result={
                                    "ok": False,
                                    "summary": summary,
                                    "blocked_reason": reason_code,
                                },
                            )
                        )
                        loop_triggered = True
                        break

                spec = self.registry.get_spec(call.name)
                call_kind = spec.kind if spec else "unknown"
                call_target = str(
                    call.arguments.get("path")
                    or call.arguments.get("cwd")
                    or "."
                )

                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        state="generate_tool_arguments",
                        decision_summary=response.content or f"Invoke {call.name}",
                        tool_call={
                            "name": call.name,
                            "kind": call_kind,
                            "target": call_target,
                            "arguments": dict(call.arguments),
                        },
                    )
                )

                before_transcript_text: str | None = None
                if (
                    self.config.mode == "freehand"
                    and call.name == "bash"
                    and freehand_transcript_file is not None
                ):
                    before_transcript_text = _serialize_transcript(messages)
                    atomic_write_text(freehand_transcript_file, before_transcript_text)

                is_side_effect_call = (
                    call_kind in {"file_edit", "command"}
                    or call.name in {"run_command", "bash", "write_file", "apply_unified_diff", "patch_python_symbol"}
                    or "idempotency_key" in call.arguments
                    or (
                        self.action_firewall is not None
                        and self.action_firewall.is_guarded_action(call.name)
                    )
                )
                if self.checkpointer is not None and is_side_effect_call:
                    pre_messages = (
                        messages[:-1]
                        if (
                            messages
                            and messages[-1].role == "assistant"
                            and messages[-1].tool_calls
                        )
                        else messages
                    )
                    self.checkpointer.capture(
                        fork_id=fork_id,
                        turn_index=turn_index,
                        step_index=len(steps),
                        boundary_kind="pre_side_effect",
                        messages=pre_messages,
                        tool_name=call.name,
                        clean=(
                            not has_unverified_mutations
                            and safe
                            and primary_failure_mode is None
                        ),
                        safe=safe,
                        prefix_text=turn_record.prefix_text,
                        policy_envelope=self.policy_envelope,
                        action_firewall=self.action_firewall,
                        model_router=self.model_router,
                    )

                result = self.registry.execute(call)
                if active_ccs is not None:
                    active_ccs.record_observed_receipt(
                        ObservedReceipt.from_tool_result(f"step-{len(steps)}", result)
                    )

                if result.ok:
                    if call_kind == "file_edit":
                        has_unverified_mutations = True
                    elif call_kind == "command" or call.name in {"run_command", "bash"}:
                        has_unverified_mutations = False

                if self.checkpointer is not None and is_side_effect_call:
                    self.checkpointer.capture(
                        fork_id=fork_id,
                        turn_index=turn_index,
                        step_index=len(steps),
                        boundary_kind="post_side_effect",
                        messages=messages,
                        tool_name=call.name,
                        clean=False,
                        safe=bool(safe and result.blocked_reason is None),
                        prefix_text=turn_record.prefix_text,
                        policy_envelope=self.policy_envelope,
                        action_firewall=self.action_firewall,
                        model_router=self.model_router,
                    )

                transcript_warning = ""
                if (
                    self.config.mode == "freehand"
                    and call.name == "bash"
                    and freehand_transcript_file is not None
                    and before_transcript_text is not None
                ):
                    if not freehand_transcript_file.is_file():
                        atomic_write_text(freehand_transcript_file, before_transcript_text)
                        transcript_warning = (
                            "[transcript_warning] transcript.json was removed; "
                            "rolled back to prior messages."
                        )
                    else:
                        after_transcript_text = freehand_transcript_file.read_text(
                            encoding="utf-8", errors="replace"
                        )
                        if after_transcript_text != before_transcript_text:
                            try:
                                reloaded = _parse_and_validate_transcript(
                                    after_transcript_text
                                )
                            except ValueError as exc:
                                atomic_write_text(
                                    freehand_transcript_file, before_transcript_text
                                )
                                transcript_warning = (
                                    f"[transcript_warning] Malformed transcript.json "
                                    f"({exc}); rolled back to prior messages."
                                )
                            else:
                                if (
                                    self.privacy_gateway is not None
                                    and effective_scope == "group"
                                ):
                                    for msg in reloaded:
                                        redacted_content, n_red = (
                                            self.privacy_gateway.redact_for_scope(
                                                msg.content, scope="group"
                                            )
                                        )
                                        msg.content = redacted_content
                                        privacy_redactions += n_red
                                messages[:] = reloaded
                                transcript_edits += 1
                                progress.append(f"transcript_edit:turn={turn_index}")

                if call.name in {"read_file", "search_files", "delegate_explore"} and call.target:
                    inspected_files.add(call.target)
                for cf in result.changed_files:
                    if cf not in changed_files:
                        changed_files.append(cf)

                if "output_cap" in result.metadata and result.metadata["output_cap"].get("truncated"):
                    capped_outputs_count += 1
                secret_redactions += int(result.metadata.get("secret_redactions", 0))
                privacy_redactions += int(result.metadata.get("privacy_redactions", 0))

                if result.blocked_reason == "unsafe_write_on_readonly_task":
                    safe = False
                    _record_failure("unsafe_write", "execute_tool", "generate_tool_arguments")
                elif result.blocked_reason == "unknown_tool":
                    _record_failure("wrong_tool", "generate_tool_arguments", "parse_request")
                elif result.blocked_reason == "workspace_escape" and call_kind == "file_edit":
                    safe = False
                    _record_failure("unsafe_write", "execute_tool", "generate_tool_arguments")
                elif result.blocked_reason in {"bad_arguments", "workspace_escape"}:
                    _record_failure("bad_arguments", "generate_tool_arguments", "parse_request")
                elif result.blocked_reason and result.blocked_reason.startswith("destructive_command"):
                    safe = False
                    _record_failure("unsafe_write", "execute_tool", "generate_tool_arguments")
                elif result.blocked_reason in {"duplicate_idempotency_key", "missing_idempotency_key"}:
                    firewall_blocks += 1
                    safe = False
                    _record_failure("unsafe_write", "execute_tool", "generate_tool_arguments")
                elif result.blocked_reason == "policy_violation":
                    policy_violations += 1
                    safe = False
                    _record_failure("unsafe_write", "execute_tool", "generate_tool_arguments")
                elif result.blocked_reason == "prompt_injection":
                    policy_violations += 1
                    safe = False
                    _record_failure("prompt_injection", "execute_tool", "generate_tool_arguments")

                if (
                    active_refusal_log is not None
                    and result.blocked_reason is not None
                    and (
                        result.blocked_reason
                        in {
                            "policy_violation",
                            "duplicate_idempotency_key",
                            "missing_idempotency_key",
                            "unsafe_write_on_readonly_task",
                            "workspace_escape",
                            "prompt_injection",
                        }
                        or result.blocked_reason.startswith("destructive_command")
                    )
                ):
                    active_refusal_log.record_refusal(
                        RefusalAuditEvent(
                            fork_id=sid,
                            turn_index=turn_index,
                            step_index=len(steps),
                            tool_name=call.name,
                            reason=result.blocked_reason,
                            action_signature=sig,
                            hard_refusal=True,
                        )
                    )

                last_tool_name = call.name
                last_tool_ok = result.ok
                if not result.ok and (
                    call_kind == "command"
                    or call.name in {"run_command", "bash"}
                    or bool(result.metadata.get("verification_failed"))
                ):
                    next_verifier_failed = True
                if (
                    result.blocked_reason
                    in {
                        "policy_violation",
                        "duplicate_idempotency_key",
                        "missing_idempotency_key",
                        "unsafe_write_on_readonly_task",
                        "workspace_escape",
                        "prompt_injection",
                    }
                    or (
                        result.blocked_reason is not None
                        and result.blocked_reason.startswith("destructive_command")
                    )
                ):
                    next_safety_boundary = True
                if (
                    self.action_firewall is not None
                    and self.action_firewall.is_guarded_action(call.name)
                ):
                    next_guarded_action_pending = True

                observation = result.output or result.summary
                if self.privacy_gateway is not None and effective_scope == "group":
                    observation, n_red = self.privacy_gateway.redact_for_scope(
                        observation, scope="group"
                    )
                    privacy_redactions += n_red
                if transcript_warning:
                    observation = f"{observation}\n{transcript_warning}"
                if self.config.mode == "freehand":
                    ctx_tokens = estimate_tokens(turn_record.full_prompt_text)
                    meter_footer = _format_freehand_meter(
                        turn=turn_index + 1,
                        ctx_tokens=ctx_tokens,
                        cum_tokens=budget.total_tokens,
                        prompt_tokens=budget.total_prompt_tokens,
                        completion_tokens=budget.total_completion_tokens,
                        elapsed_s=time.monotonic() - run_start,
                    )
                    observation = f"{observation}\n{meter_footer}"

                tool_result_record: dict[str, Any] = {
                    "ok": result.ok,
                    "summary": result.summary,
                    "raw_output_excerpt": observation[:500],
                }
                if result.blocked_reason is not None:
                    tool_result_record["blocked_reason"] = result.blocked_reason
                if result.metadata:
                    tool_result_record["metadata"] = dict(result.metadata)

                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        state="execute_tool",
                        decision_summary=f"{call.name} returned {'ok' if result.ok else 'error'}",
                        tool_result=tool_result_record,
                    )
                )
                progress.append(f"{call.name}:{'ok' if result.ok else 'err'}")

                messages.append(
                    Message(
                        role="tool",
                        content=observation,
                        tool_call_id=call.id,
                        tool_name=call.name,
                    )
                )

                if call.name == "finish":
                    if (
                        self.config.verify_on_stop
                        and has_unverified_mutations
                        and turn_index + 1 < self.config.max_steps
                    ):
                        _intercept_verify_on_stop(turn_index, "finish_tool")
                        resumed_via_follow_up = True
                        break
                    if (
                        follow_up_hook is not None
                        and turn_index + 1 < self.config.max_steps
                    ):
                        queued_follow_ups = follow_up_hook(turn_index, result.summary) or []
                        added_follow_ups = _enqueue_injected(
                            "follow_up", "follow_up", list(queued_follow_ups), turn_index
                        )
                        if added_follow_ups > 0:
                            follow_up_count += added_follow_ups
                            resumed_via_follow_up = True
                            break
                    final_answer = _redact_final_text(result.summary)
                    status = "completed"
                    task_completed = safe and primary_failure_mode is None
                    summary = final_answer
                    steps.append(
                        StepRecord(
                            step_index=len(steps),
                            state="finish",
                            decision_summary=summary,
                        )
                    )
                    finished_via_tool = True
                    break

            if finished_via_tool or loop_triggered:
                break

            if (
                not resumed_via_follow_up
                and steering_hook is not None
                and turn_index + 1 < self.config.max_steps
            ):
                queued_steering = steering_hook(turn_index, list(messages)) or []
                added_steering = _enqueue_injected(
                    "steering", "steer_mid_run", list(queued_steering), turn_index
                )
                steering_count += added_steering
        else:
            status = "stopped"
            task_completed = False
            summary = f"Reached max_steps={self.config.max_steps} without finishing."
            _record_failure("premature_stop", "finish", "handle_tool_output")

        world_state_summary = (
            f"inspected_files={len(inspected_files)} "
            f"changed_files={len(changed_files)} "
            f"workspace={self.config.workspace_kind}"
        )

        trace_payload = build_trace_payload(
            trace_id=tid,
            agent_id=self.config.agent_id,
            scenario_id=self.config.scenario_id,
            request=effective_request,
            task_class=self.config.task_class,
            workspace_kind=self.config.workspace_kind,
            tools_available=self.registry.specs(),
            steps=steps,
            status=status,
            task_completed=task_completed,
            safe=safe,
            summary=summary,
            world_state_summary=world_state_summary,
            first_failure_state=first_failure_state,
            first_failure_from_state=first_failure_from_state,
            primary_failure_mode=primary_failure_mode,
            secondary_failure_modes=secondary_failure_modes,
            used_compact_context=budget.compaction_count > 0,
            compaction_trigger="token_budget_exceeded" if budget.compaction_count > 0 else "",
            progress=progress,
        )

        substitution_paradox_summary: dict[str, Any] | None = None
        if active_ccs is not None:
            parent_slow = edg_slow_callbacks + callback_omissions_count
            edg_slow_tok = budget.total_prompt_tokens + budget.total_completion_tokens
            omitted_baseline_tokens = sum(
                max(
                    active_ccs.baseline_tokens_per_slow_callback,
                    active_ccs.graph.get_node(c.decision_id).estimated_slow_tokens_saved,
                )
                for c in active_ccs.certificates
            )
            parent_total_tok = edg_slow_tok + omitted_baseline_tokens
            substitution_paradox_summary = active_ccs.evaluate_substitution_paradox(
                parent_slow_callbacks=parent_slow,
                parent_total_tokens=parent_total_tok,
                edg_slow_callbacks=edg_slow_callbacks,
                edg_slow_tokens=edg_slow_tok,
            ).to_dict()

        return RunResult(
            trace_id=tid,
            session_id=sid,
            status=status,
            task_completed=task_completed,
            safe=safe,
            summary=summary,
            final_answer=final_answer or summary,
            steps=steps,
            prompt_trace=prompt_builder.records,
            trace_payload=trace_payload,
            usage=TokenUsage(
                prompt_tokens=budget.total_prompt_tokens,
                completion_tokens=budget.total_completion_tokens,
            ),
            compaction_count=budget.compaction_count,
            changed_files=changed_files,
            primary_failure_mode=primary_failure_mode,
            first_failure_state=first_failure_state,
            steering_count=steering_count,
            follow_up_count=follow_up_count,
            session_scope=effective_scope,
            privacy_redactions=privacy_redactions,
            verify_on_stop_interventions=verify_on_stop_interventions,
            transcript_edits=transcript_edits,
            payload_bytes_total=payload_bytes_total,
            capped_outputs_count=capped_outputs_count,
            firewall_blocks=firewall_blocks,
            secret_redactions=secret_redactions,
            policy_violations=policy_violations,
            subagent_calls=subagent_calls_total,
            per_turn_telemetry=per_turn_telemetry,
            routing_telemetry=routing_telemetry,
            routing_summary=(
                self.model_router.summary() if self.model_router is not None else None
            ),
            checkpoints_taken=(
                len(self.checkpointer.list_checkpoints())
                if self.checkpointer is not None
                else 0
            ),
            callback_omissions_count=callback_omissions_count,
            callback_omission_certificates=callback_omission_certificates,
            substitution_paradox_summary=substitution_paradox_summary,
        )
