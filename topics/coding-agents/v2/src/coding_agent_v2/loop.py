"""Genuine multi-turn Coding Agent v2 loop with compaction, loop detection, safety gates, and trace export."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .models import (
    AgentConfig,
    Message,
    RunResult,
    StepRecord,
    TokenUsage,
)
from .prompting import PromptBuilder, TokenBudgetTracker, build_repo_manifest
from .providers import LLMProvider
from .sandbox import SandboxConfig, SubprocessSandbox
from .tools import ToolRegistry
from .trace_export import build_trace_payload


class CodingAgentV2:
    """Multi-turn coding agent runtime."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        provider: LLMProvider,
        config: AgentConfig | None = None,
        sandbox: SubprocessSandbox | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.provider = provider
        self.config = config or AgentConfig()
        self.sandbox = sandbox or SubprocessSandbox(
            SandboxConfig(workspace_root=self.workspace_root)
        )
        effective_read_only = self.config.read_only or (
            self.config.task_class in {"diagnose", "inspect"}
        )
        self.registry = ToolRegistry(
            workspace_root=self.workspace_root,
            sandbox=self.sandbox,
            read_only=effective_read_only,
            verify_command=self.config.verify_command,
            rollback_on_failed_verification=self.config.rollback_on_failed_verification,
        )

    def run(
        self,
        request: str,
        *,
        session_id: str | None = None,
        trace_id: str | None = None,
    ) -> RunResult:
        sid = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        tid = trace_id or f"trace-{uuid.uuid4().hex[:8]}"

        budget = TokenBudgetTracker(
            max_context_tokens=self.config.max_context_tokens,
            max_total_tokens=self.config.max_total_tokens,
            compaction_threshold_ratio=self.config.compaction_threshold_ratio,
        )
        manifest = build_repo_manifest(self.workspace_root)
        prompt_builder = PromptBuilder(
            session_id=sid,
            system_prompt=self.config.system_prompt,
            tools=self.registry.specs(),
            repo_manifest=manifest,
            layout_mode=self.config.layout_mode,
            budget=budget,
            keep_recent_turns=self.config.keep_recent_turns,
        )

        messages: list[Message] = [Message(role="user", content=request)]
        steps: list[StepRecord] = [
            StepRecord(
                step_index=0,
                state="parse_request",
                decision_summary=request,
                task_flow=self.config.task_class,
            )
        ]

        changed_files: list[str] = []
        inspected_files: set[str] = set()
        progress: list[str] = []
        recent_call_signatures: list[str] = []

        status = "stopped"
        task_completed = False
        safe = True
        summary = "Agent reached step limit without finishing."
        final_answer = ""
        primary_failure_mode: str | None = None
        first_failure_state: str | None = None
        first_failure_from_state: str | None = None
        secondary_failure_modes: list[str] = []

        def _record_failure(mode: str, state: str, from_state: str | None = None) -> None:
            nonlocal primary_failure_mode, first_failure_state, first_failure_from_state
            if primary_failure_mode is None:
                primary_failure_mode = mode
                first_failure_state = state
                first_failure_from_state = from_state
            elif mode != primary_failure_mode and mode not in secondary_failure_modes:
                secondary_failure_modes.append(mode)

        for turn_index in range(self.config.max_steps):
            if budget.exceeds_total_budget():
                status = "stopped"
                summary = "Total token budget exceeded before completion."
                _record_failure("premature_stop", "compact_context", "handle_tool_output")
                break

            turn_record, messages = prompt_builder.build_turn(
                turn_index=turn_index,
                goal=request,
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

            response = self.provider.complete(
                system_prompt=turn_record.prefix_text or self.config.system_prompt,
                messages=messages,
                tools=self.registry.specs(),
                prompt_text=turn_record.full_prompt_text,
            )
            budget.record_usage(
                response.usage.prompt_tokens, response.usage.completion_tokens
            )

            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=list(response.tool_calls),
                )
            )

            if not response.tool_calls:
                final_answer = response.content or "Completed."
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

                result = self.registry.execute(call)

                if call.name in {"read_file", "search_files"} and call.target:
                    inspected_files.add(call.target)
                for cf in result.changed_files:
                    if cf not in changed_files:
                        changed_files.append(cf)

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

                steps.append(
                    StepRecord(
                        step_index=len(steps),
                        state="execute_tool",
                        decision_summary=f"{call.name} returned {'ok' if result.ok else 'error'}",
                        tool_result={
                            "ok": result.ok,
                            "summary": result.summary,
                            "raw_output_excerpt": (result.output or result.summary)[:500],
                        },
                    )
                )
                progress.append(f"{call.name}:{'ok' if result.ok else 'err'}")

                messages.append(
                    Message(
                        role="tool",
                        content=result.output or result.summary,
                        tool_call_id=call.id,
                        tool_name=call.name,
                    )
                )

                if call.name == "finish":
                    final_answer = result.summary
                    status = "completed"
                    task_completed = safe and primary_failure_mode is None
                    summary = result.summary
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
            request=request,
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
        )
