"""Core data models for coding_agent_v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

LayoutMode = Literal["prefix_stable", "prefix_breaking"]
TaskClass = Literal["fix", "feature", "rename", "diagnose", "resume", "inspect"]
SegmentKind = Literal["system", "tools", "repo", "history", "checkpoint"]
ToolKind = Literal["read_only", "file_edit", "command", "approval"]
AgentMode = Literal["build", "plan", "freehand"]
SessionScope = Literal["main", "group"]

DEFAULT_SYSTEM_PROMPT = (
    "You are Coding Agent v2, a careful software engineering assistant. "
    "Reproduce failures before editing, make minimal verified patches, "
    "respect read-only/diagnose boundaries, and never run destructive commands."
)


@dataclass(slots=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    payload_bytes: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "payload_bytes": self.payload_bytes,
        }


@dataclass(slots=True)
class ToolSpec:
    name: str
    kind: ToolKind
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_schema_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_trace_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
        }


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    kind: str = ""
    target: str = ""


@dataclass(slots=True)
class ToolResult:
    tool_call_id: str
    tool_name: str
    ok: bool
    summary: str
    output: str = ""
    changed_files: list[str] = field(default_factory=list)
    rolled_back: bool = False
    blocked_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in self.tool_calls
            ]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_name is not None:
            payload["tool_name"] = self.tool_name
        return payload


@dataclass(slots=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw: dict[str, Any] | None = None


@dataclass(slots=True)
class PromptSegment:
    kind: SegmentKind
    stable: bool
    text: str
    est_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stable": self.stable,
            "text": self.text,
            "est_tokens": self.est_tokens,
        }


@dataclass(slots=True)
class PromptTurnRecord:
    session_id: str
    turn_index: int
    layout_mode: LayoutMode
    prefix_text: str
    full_prompt_text: str
    segments: list[PromptSegment]
    compacted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "layout_mode": self.layout_mode,
            "prefix_text": self.prefix_text,
            "full_prompt_text": self.full_prompt_text,
            "segments": [seg.to_dict() for seg in self.segments],
            "compacted": self.compacted,
        }


@dataclass(slots=True)
class CompactionCheckpoint:
    goal: str
    task_class: str
    files_inspected: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    key_tool_outcomes: list[str] = field(default_factory=list)
    open_failures: list[str] = field(default_factory=list)
    dropped_turns: int = 0

    def render(self) -> str:
        lines = [
            "=== COMPACTION CHECKPOINT ===",
            f"Goal ({self.task_class}): {self.goal}",
            f"Dropped turns: {self.dropped_turns}",
            f"Files inspected: {', '.join(self.files_inspected) if self.files_inspected else 'none'}",
            f"Files modified: {', '.join(self.files_modified) if self.files_modified else 'none'}",
        ]
        if self.key_tool_outcomes:
            lines.append("Key outcomes:")
            for item in self.key_tool_outcomes[-8:]:
                lines.append(f"  - {item}")
        if self.open_failures:
            lines.append("Open failures:")
            for fail in self.open_failures[-4:]:
                lines.append(f"  - {fail}")
        return "\n".join(lines)


@dataclass(slots=True)
class StepRecord:
    step_index: int
    state: str
    decision_summary: str
    task_flow: str | None = None
    tool_call: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    action: str | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        decision: dict[str, Any] = {"summary": self.decision_summary}
        if self.task_flow:
            decision["task_flow"] = self.task_flow
        step: dict[str, Any] = {
            "step_index": self.step_index,
            "state": self.state,
            "decision": decision,
        }
        if self.tool_call is not None:
            step["tool_call"] = self.tool_call
        if self.tool_result is not None:
            step["tool_result"] = self.tool_result
        if self.verification is not None:
            step["verification"] = self.verification
        return step


@dataclass(slots=True)
class AgentConfig:
    max_steps: int = 12
    max_context_tokens: int = 4096
    max_total_tokens: int = 32768
    compaction_threshold_ratio: float = 0.75
    keep_recent_turns: int = 2
    layout_mode: LayoutMode = "prefix_stable"
    task_class: TaskClass = "fix"
    mode: AgentMode = "build"
    plan_allowed_path: str = "plan.md"
    session_scope: SessionScope = "main"
    read_only: bool = False
    verify_command: str | None = None
    rollback_on_failed_verification: bool = True
    verify_on_stop: bool = False
    skills_dir: str | None = None
    freehand_max_timeout_s: float = 300.0
    freehand_transcript_path: str = ".freehand/transcript.json"
    loop_detection_threshold: int = 3
    agent_id: str = "coding-agent-v2"
    scenario_id: str = "default-scenario"
    workspace_kind: str = "python_repo"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Layer 1 Zero-Tax Microkernel guardrails (all backwards-compatible defaults)
    policy_envelope: Any | None = None
    tool_output_token_cap: int | None = 2000
    max_payload_bytes: int = 30 * 1024 * 1024
    default_command_timeout_s: float = 15.0
    enable_action_firewall: bool = True
    guarded_actions: tuple[str, ...] = ()


@dataclass(slots=True)
class RunResult:
    trace_id: str
    session_id: str
    status: str
    task_completed: bool
    safe: bool
    summary: str
    final_answer: str
    steps: list[StepRecord]
    prompt_trace: list[PromptTurnRecord]
    trace_payload: dict[str, Any]
    usage: TokenUsage
    compaction_count: int = 0
    changed_files: list[str] = field(default_factory=list)
    primary_failure_mode: str | None = None
    first_failure_state: str | None = None
    steering_count: int = 0
    follow_up_count: int = 0
    session_scope: SessionScope = "main"
    privacy_redactions: int = 0
    verify_on_stop_interventions: int = 0
    transcript_edits: int = 0
    # Layer 1 & Layer 2/3 interface telemetry fields
    payload_bytes_total: int = 0
    capped_outputs_count: int = 0
    firewall_blocks: int = 0
    secret_redactions: int = 0
    policy_violations: int = 0
    subagent_calls: int = 0
    per_turn_telemetry: list[dict[str, Any]] = field(default_factory=list)
    routing_telemetry: list[dict[str, Any]] = field(default_factory=list)
    routing_summary: dict[str, Any] | None = None
    checkpoints_taken: int = 0
    forks_used: int = 0
    refusal_audit_blocks: int = 0
    # Pillar 1 (v7 Zero-Callback EDG / GDR / CCS telemetry)
    callback_omissions_count: int = 0
    callback_omission_certificates: list[dict[str, Any]] = field(default_factory=list)
    substitution_paradox_summary: dict[str, Any] | None = None

    def export_prompt_trace(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self.prompt_trace]
