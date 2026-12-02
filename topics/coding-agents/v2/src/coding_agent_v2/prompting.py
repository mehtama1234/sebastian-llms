"""Prefix-stable vs prefix-breaking prompt builder, token budget tracker, and structured compaction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .models import (
    CompactionCheckpoint,
    LayoutMode,
    Message,
    PromptSegment,
    PromptTurnRecord,
    ToolSpec,
)
from .patching import WorkspaceEscapeError, resolve_workspace_path


def build_freehand_system_prompt(
    *,
    transcript_path: str = ".freehand/transcript.json",
    max_timeout_s: float = 300.0,
) -> str:
    """Return a concise (~160-word) purely descriptive Freehand runtime prompt."""
    return (
        "Runtime environment: Freehand minimal harness.\n"
        f"You have one tool: bash(command, timeout_s?), which runs shell commands inside "
        f"the confined workspace sandbox. Optional timeout_s must be in (0, {max_timeout_s:g}] seconds; "
        "destructive commands and workspace escapes are blocked by the host sandbox, and "
        "environment secrets are stripped.\n"
        f"Conversation state: before each bash call, the active message history is written to "
        f"{transcript_path} inside the workspace as a JSON array of objects with 'role' "
        "('system', 'user', 'assistant', or 'tool') and string 'content'. After the command "
        "completes, the runtime reloads that file if modified. If the file is missing, invalid "
        "JSON, or violates the message schema, the runtime restores the previous transcript.\n"
        "Resource visibility: every tool observation ends with a single-line footer "
        "('[meter] turn=<n> | ctx_tokens=<x> | cum_tokens=<y> | est_cost=$<z> | elapsed=<t>s') "
        "reporting turn count, estimated context tokens, cumulative tokens, estimated cost, "
        "and wall-clock elapsed time. Reply with plain text without tool calls when done."
    )


FREEHAND_SYSTEM_PROMPT = build_freehand_system_prompt()


def estimate_tokens(text: str) -> int:
    """Deterministic zero-dependency token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class TokenBudgetTracker:
    """Tracks context window usage, compaction trigger thresholds, and cumulative token spend."""

    def __init__(
        self,
        *,
        max_context_tokens: int = 4096,
        max_total_tokens: int = 32768,
        compaction_threshold_ratio: float = 0.75,
    ) -> None:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive")
        if not (0.0 < compaction_threshold_ratio <= 1.0):
            raise ValueError("compaction_threshold_ratio must be in (0.0, 1.0]")
        self.max_context_tokens = max_context_tokens
        self.max_total_tokens = max_total_tokens
        self.compaction_threshold_ratio = compaction_threshold_ratio
        self.compaction_trigger_tokens = max(
            1, int(max_context_tokens * compaction_threshold_ratio)
        )
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.compaction_count = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def remaining_total_tokens(self) -> int:
        return max(0, self.max_total_tokens - self.total_tokens)

    def should_compact(self, estimated_context_tokens: int) -> bool:
        return estimated_context_tokens > self.compaction_trigger_tokens

    def exceeds_total_budget(self) -> bool:
        return self.total_tokens >= self.max_total_tokens

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.total_prompt_tokens += max(0, prompt_tokens)
        self.total_completion_tokens += max(0, completion_tokens)

    def record_compaction(self) -> None:
        self.compaction_count += 1


def _render_tools_canonical(tools: Sequence[ToolSpec]) -> str:
    ordered = sorted(tools, key=lambda spec: spec.name)
    payload = [spec.to_schema_dict() for spec in ordered]
    return "TOOLS:\n" + json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _render_tools_volatile(tools: Sequence[ToolSpec], turn_index: int) -> str:
    # Rotates tool order and embeds per-turn call-budget annotations (anti-pattern)
    items = list(tools)
    if items:
        shift = turn_index % len(items)
        items = items[shift:] + items[:shift]
    payload = [
        {**spec.to_schema_dict(), "turn_hint": f"turn-{turn_index}"}
        for spec in items
    ]
    return "TOOLS:\n" + json.dumps(payload, separators=(",", ":"))


def _render_history(messages: Sequence[Message]) -> str:
    parts: list[str] = []
    for msg in messages:
        if msg.role == "tool":
            header = f"[TOOL:{msg.tool_name or 'unknown'} id={msg.tool_call_id or ''}]"
            parts.append(f"{header}\n{msg.content}")
        elif msg.role == "assistant" and msg.tool_calls:
            calls = ", ".join(
                f"{tc.name}({json.dumps(tc.arguments, sort_keys=True, separators=(',', ':'))})"
                for tc in msg.tool_calls
            )
            parts.append(f"[ASSISTANT]\n{msg.content}\nCALLS: {calls}".strip())
        else:
            parts.append(f"[{msg.role.upper()}]\n{msg.content}")
    return "\n\n".join(parts)


def build_repo_manifest(workspace_root: Path, max_files: int = 80) -> str:
    """Build a deterministic static snapshot of workspace files for the prefix."""
    root = workspace_root.resolve()
    rel_paths: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            resolve_workspace_path(root, path)
        except WorkspaceEscapeError:
            continue
        rel = path.relative_to(root).as_posix()
        if any(
            part.startswith(".") or part == "__pycache__"
            for part in Path(rel).parts
        ):
            continue
        rel_paths.append(rel)
        if len(rel_paths) >= max_files:
            break
    listing = "\n".join(f"- {p}" for p in rel_paths) if rel_paths else "(empty workspace)"
    return f"WORKSPACE MANIFEST:\n{listing}"


def compact_history(
    *,
    goal: str,
    task_class: str,
    messages: Sequence[Message],
    keep_recent_turns: int = 2,
    existing_checkpoint: CompactionCheckpoint | None = None,
) -> tuple[CompactionCheckpoint, list[Message]]:
    """Deterministically compact older turns into a structured CompactionCheckpoint."""
    keep_count = max(1, keep_recent_turns)
    if len(messages) <= keep_count:
        checkpoint = existing_checkpoint or CompactionCheckpoint(
            goal=goal, task_class=task_class
        )
        return checkpoint, list(messages)

    to_drop = messages[:-keep_count]
    kept = list(messages[-keep_count:])

    files_inspected = set(existing_checkpoint.files_inspected) if existing_checkpoint else set()
    files_modified = set(existing_checkpoint.files_modified) if existing_checkpoint else set()
    key_outcomes = list(existing_checkpoint.key_tool_outcomes) if existing_checkpoint else []
    open_failures = list(existing_checkpoint.open_failures) if existing_checkpoint else []
    dropped_turns = existing_checkpoint.dropped_turns if existing_checkpoint else 0

    for msg in to_drop:
        dropped_turns += 1
        for tc in msg.tool_calls:
            path = str(tc.arguments.get("path") or tc.target or "")
            if tc.name in {"read_file", "search_files", "search_code"} and path:
                files_inspected.add(path)
            elif tc.name in {"apply_unified_diff", "apply_patch", "patch_python_symbol", "edit_file"}:
                if path:
                    files_modified.add(path)
        if msg.role == "tool":
            first_line = msg.content.splitlines()[0] if msg.content else ""
            short = first_line[:140]
            key_outcomes.append(f"{msg.tool_name or 'tool'}: {short}")
            lowered = msg.content.lower()
            if "failed" in lowered or "error" in lowered or "blocked" in lowered:
                open_failures.append(short)

    checkpoint = CompactionCheckpoint(
        goal=goal,
        task_class=task_class,
        files_inspected=sorted(files_inspected),
        files_modified=sorted(files_modified),
        key_tool_outcomes=key_outcomes[-10:],
        open_failures=open_failures[-5:],
        dropped_turns=dropped_turns,
    )
    return checkpoint, kept


class PromptBuilder:
    """Assembles multi-turn prompts and records Contract 2 PromptTurnRecord traces."""

    def __init__(
        self,
        *,
        session_id: str,
        system_prompt: str,
        tools: Sequence[ToolSpec],
        repo_manifest: str,
        layout_mode: LayoutMode = "prefix_stable",
        budget: TokenBudgetTracker | None = None,
        keep_recent_turns: int = 2,
    ) -> None:
        self.session_id = session_id
        self.system_prompt = system_prompt
        self.tools = tuple(tools)
        self.repo_manifest = repo_manifest
        self.layout_mode: LayoutMode = layout_mode
        self.budget = budget or TokenBudgetTracker()
        self.keep_recent_turns = keep_recent_turns
        self.checkpoint: CompactionCheckpoint | None = None
        self.records: list[PromptTurnRecord] = []

        # Precompute byte-identical static segments for prefix_stable mode
        self._static_system_text = f"SYSTEM:\n{self.system_prompt}"
        self._static_tools_text = _render_tools_canonical(self.tools)
        self._static_repo_text = self.repo_manifest

    def build_turn(
        self,
        *,
        turn_index: int,
        goal: str,
        task_class: str,
        messages: list[Message],
        step_budget_hint: str = "",
    ) -> tuple[PromptTurnRecord, list[Message]]:
        """Build the prompt for `turn_index`, compacting `messages` in-place if over budget."""
        compacted = False
        history_text = _render_history(messages)
        checkpoint_text = self.checkpoint.render() if self.checkpoint is not None else ""

        base_tokens = (
            estimate_tokens(self._static_system_text)
            + estimate_tokens(self._static_tools_text)
            + estimate_tokens(self._static_repo_text)
            + estimate_tokens(checkpoint_text)
            + estimate_tokens(history_text)
        )

        if self.budget.should_compact(base_tokens) and len(messages) > self.keep_recent_turns:
            self.checkpoint, new_messages = compact_history(
                goal=goal,
                task_class=task_class,
                messages=messages,
                keep_recent_turns=self.keep_recent_turns,
                existing_checkpoint=self.checkpoint,
            )
            messages[:] = new_messages
            self.budget.record_compaction()
            compacted = True
            checkpoint_text = self.checkpoint.render()
            history_text = _render_history(messages)

        segments: list[PromptSegment] = []

        if self.layout_mode == "prefix_stable":
            segments.append(
                PromptSegment(
                    kind="system",
                    stable=True,
                    text=self._static_system_text,
                    est_tokens=estimate_tokens(self._static_system_text),
                )
            )
            segments.append(
                PromptSegment(
                    kind="tools",
                    stable=True,
                    text=self._static_tools_text,
                    est_tokens=estimate_tokens(self._static_tools_text),
                )
            )
            segments.append(
                PromptSegment(
                    kind="repo",
                    stable=True,
                    text=self._static_repo_text,
                    est_tokens=estimate_tokens(self._static_repo_text),
                )
            )
            if checkpoint_text:
                segments.append(
                    PromptSegment(
                        kind="checkpoint",
                        stable=False,
                        text=checkpoint_text,
                        est_tokens=estimate_tokens(checkpoint_text),
                    )
                )
            segments.append(
                PromptSegment(
                    kind="history",
                    stable=False,
                    text=history_text,
                    est_tokens=estimate_tokens(history_text),
                )
            )
            prefix_text = "\n\n".join(seg.text for seg in segments if seg.stable)
        else:
            # prefix_breaking anti-pattern: volatile turn header at the very start of system prompt
            nonce = hashlib.sha256(
                f"{self.session_id}:{turn_index}:{self.budget.remaining_total_tokens}".encode("utf-8")
            ).hexdigest()[:10]
            volatile_header = (
                f"[VOLATILE turn={turn_index} remaining_tokens={self.budget.remaining_total_tokens} "
                f"nonce={nonce} {step_budget_hint}]".strip()
            )
            sys_text = f"{volatile_header}\n{self._static_system_text}"
            tools_text = _render_tools_volatile(self.tools, turn_index)
            repo_text = f"[REPO_SNAPSHOT turn={turn_index}]\n{self._static_repo_text}"
            segments.append(
                PromptSegment(
                    kind="system",
                    stable=False,
                    text=sys_text,
                    est_tokens=estimate_tokens(sys_text),
                )
            )
            segments.append(
                PromptSegment(
                    kind="tools",
                    stable=False,
                    text=tools_text,
                    est_tokens=estimate_tokens(tools_text),
                )
            )
            segments.append(
                PromptSegment(
                    kind="repo",
                    stable=False,
                    text=repo_text,
                    est_tokens=estimate_tokens(repo_text),
                )
            )
            if checkpoint_text:
                segments.append(
                    PromptSegment(
                        kind="checkpoint",
                        stable=False,
                        text=checkpoint_text,
                        est_tokens=estimate_tokens(checkpoint_text),
                    )
                )
            segments.append(
                PromptSegment(
                    kind="history",
                    stable=False,
                    text=history_text,
                    est_tokens=estimate_tokens(history_text),
                )
            )
            prefix_text = ""

        full_prompt_text = "\n\n".join(seg.text for seg in segments if seg.text)
        record = PromptTurnRecord(
            session_id=self.session_id,
            turn_index=turn_index,
            layout_mode=self.layout_mode,
            prefix_text=prefix_text,
            full_prompt_text=full_prompt_text,
            segments=segments,
            compacted=compacted,
        )
        self.records.append(record)
        return record, messages

    def export_prompt_trace(self) -> list[dict[str, Any]]:
        """Export Contract 2 prompt trace records."""
        return [record.to_dict() for record in self.records]

    def write_prompt_trace(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.export_prompt_trace(), indent=2), encoding="utf-8"
        )
