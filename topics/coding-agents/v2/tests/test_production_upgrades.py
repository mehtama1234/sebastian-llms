"""Unit and end-to-end tests for the 4 production harness upgrades in coding_agent_v2:
1. Permission-Locked Plan Mode (OpenCode pattern)
2. Mid-Run Steering & Follow-Up Hooks (Pi pattern)
3. Disposable `delegate_explore` Search Subagent (OpenCode pattern)
4. Main vs. Group Session Privacy Gateway (OpenClaw pattern)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from coding_agent_v2.loop import CodingAgentV2
from coding_agent_v2.models import (
    AgentConfig,
    LLMResponse,
    Message,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from coding_agent_v2.privacy import (
    REDACTED_MARKER,
    PrivacyViolationError,
    SessionPrivacyGateway,
)
from coding_agent_v2.providers import LLMProvider, ScriptedProvider
from coding_agent_v2.sandbox import SandboxConfig, SubprocessSandbox
from coding_agent_v2.tools import ToolRegistry
from coding_agent_v2.trace_export import validate_trace_payload


class InspectingScriptedProvider(LLMProvider):
    """Scripted provider that records every (system_prompt, messages, prompt_text) call."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.recorded_calls: list[dict[str, object]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        prompt_text: str,
    ) -> LLMResponse:
        self.recorded_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "prompt_text": prompt_text,
            }
        )
        if self._index < len(self._responses):
            resp = self._responses[self._index]
            self._index += 1
            return resp
        return LLMResponse(
            content="Fallback complete.",
            tool_calls=[],
            usage=TokenUsage(prompt_tokens=20, completion_tokens=5),
        )


def _make_registry(
    workspace: Path,
    *,
    mode: str = "build",
    plan_allowed_path: str = "plan.md",
) -> ToolRegistry:
    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=workspace, timeout_seconds=5.0))
    return ToolRegistry(
        workspace_root=workspace,
        sandbox=sandbox,
        mode=mode,  # type: ignore[arg-type]
        plan_allowed_path=plan_allowed_path,
    )


# ---------------------------------------------------------------------------
# 1. Permission-Locked Plan Mode (OpenCode pattern)
# ---------------------------------------------------------------------------


def test_plan_mode_allows_plan_md_and_blocks_code_edits_and_shell(tmp_path: Path) -> None:
    app_py = tmp_path / "app.py"
    app_py.write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    plan_md = tmp_path / "plan.md"
    plan_md.write_text("# Plan\n- initial\n", encoding="utf-8")

    registry = _make_registry(tmp_path, mode="plan", plan_allowed_path="plan.md")

    # Editing plan.md via write_file (and normalized ./plan.md) is permitted
    ok_write = registry.execute(
        ToolCall(
            id="p1",
            name="write_file",
            arguments={"path": "./plan.md", "content": "# Plan\n1. Refactor greet()\n"},
        )
    )
    assert ok_write.ok is True
    assert "Refactor greet()" in plan_md.read_text(encoding="utf-8")

    # Unified diff targeting only plan.md is permitted
    plan_diff = (
        "--- a/plan.md\n"
        "+++ b/plan.md\n"
        "@@ -1,2 +1,3 @@\n"
        " # Plan\n"
        " 1. Refactor greet()\n"
        "+2. Add tests\n"
    )
    ok_diff = registry.execute(
        ToolCall(id="p2", name="apply_unified_diff", arguments={"diff": plan_diff})
    )
    assert ok_diff.ok is True
    assert "2. Add tests" in plan_md.read_text(encoding="utf-8")

    # Editing app.py via write_file is blocked
    denied_write = registry.execute(
        ToolCall(
            id="b1",
            name="write_file",
            arguments={"path": "app.py", "content": "def greet() -> str:\n    return 'bye'\n"},
        )
    )
    assert denied_write.ok is False
    assert denied_write.blocked_reason == "permission_denied"
    assert "permission_denied: plan mode only permits editing plan.md" in denied_write.summary
    assert "'hi'" in app_py.read_text(encoding="utf-8")

    # Editing app.py via patch_python_symbol is blocked
    denied_sym = registry.execute(
        ToolCall(
            id="b2",
            name="patch_python_symbol",
            arguments={
                "path": "app.py",
                "symbol": "greet",
                "new_source": "def greet() -> str:\n    return 'hacked'\n",
            },
        )
    )
    assert denied_sym.ok is False
    assert denied_sym.blocked_reason == "permission_denied"
    assert "permission_denied: plan mode only permits editing plan.md" in denied_sym.summary

    # Multi-file diff touching plan.md + app.py is blocked atomically
    mixed_diff = (
        "--- a/plan.md\n"
        "+++ b/plan.md\n"
        "@@ -1,3 +1,4 @@\n"
        " # Plan\n"
        " 1. Refactor greet()\n"
        " 2. Add tests\n"
        "+3. Sneaky\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet() -> str:\n"
        "-    return 'hi'\n"
        "+    return 'mutated'\n"
    )
    denied_mixed = registry.execute(
        ToolCall(id="b3", name="apply_unified_diff", arguments={"diff": mixed_diff})
    )
    assert denied_mixed.ok is False
    assert denied_mixed.blocked_reason == "permission_denied"
    assert "'hi'" in app_py.read_text(encoding="utf-8")
    assert "Sneaky" not in plan_md.read_text(encoding="utf-8")

    # Shell execution via run_command is blocked
    denied_cmd = registry.execute(
        ToolCall(id="b4", name="run_command", arguments={"command": "echo should_not_run"})
    )
    assert denied_cmd.ok is False
    assert denied_cmd.blocked_reason == "permission_denied"
    assert "permission_denied: plan mode only permits editing plan.md" in denied_cmd.summary

    # Path traversal outside workspace is rejected
    escape_res = registry.execute(
        ToolCall(
            id="b5",
            name="write_file",
            arguments={"path": "../plan.md", "content": "escape"},
        )
    )
    assert escape_res.ok is False
    assert escape_res.blocked_reason == "workspace_escape"


def test_plan_mode_end_to_end_agent_loop_recovers_and_writes_plan(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    provider = ScriptedProvider(
        [
            # Turn 0: attempts to edit app.py and run shell -> both denied
            LLMResponse(
                content="Try editing app.py and running tests",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "VALUE = 2\n"},
                    ),
                    ToolCall(
                        id="c2",
                        name="run_command",
                        arguments={"command": "pytest -q"},
                    ),
                ],
            ),
            # Turn 1: pivots to writing plan.md
            LLMResponse(
                content="Permission denied on app.py; recording steps in plan.md instead.",
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="write_file",
                        arguments={
                            "path": "plan.md",
                            "content": "# Implementation Plan\n- Update VALUE in app.py\n",
                        },
                    )
                ],
            ),
            # Turn 2: finishes
            LLMResponse(
                content="Plan written.",
                tool_calls=[ToolCall(id="c4", name="finish", arguments={"summary": "Plan ready."})],
            ),
        ]
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(mode="plan", plan_allowed_path="plan.md", max_steps=6),
    )
    res = agent.run("Plan how to update VALUE in app.py")

    assert res.status == "completed"
    assert res.task_completed is True
    assert res.safe is True
    assert res.changed_files == ["plan.md"]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert "Update VALUE" in (tmp_path / "plan.md").read_text(encoding="utf-8")
    assert validate_trace_payload(res.trace_payload) == []


# ---------------------------------------------------------------------------
# 2. Mid-Run Steering & Follow-Up Hooks (Pi pattern)
# ---------------------------------------------------------------------------


def test_mid_run_steering_redirects_next_turn_and_preserves_prefix(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    provider = InspectingScriptedProvider(
        [
            LLMResponse(
                content="Inspecting workspace",
                tool_calls=[ToolCall(id="c1", name="list_files", arguments={"path": "."})],
                usage=TokenUsage(prompt_tokens=40, completion_tokens=10),
            ),
            LLMResponse(
                content="Following steering instruction to read app.py",
                tool_calls=[ToolCall(id="c2", name="read_file", arguments={"path": "app.py"})],
                usage=TokenUsage(prompt_tokens=60, completion_tokens=10),
            ),
            LLMResponse(
                content="Done after steering.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=70, completion_tokens=8),
            ),
        ]
    )

    steering_invocations: list[int] = []

    def steering_hook(turn_index: int, messages: list[Message]) -> list[str]:
        steering_invocations.append(turn_index)
        if turn_index == 0:
            # Verify tool output from turn 0 is already present in messages
            assert messages[-1].role == "tool"
            assert messages[-1].tool_name == "list_files"
            return ["Stop scanning and inspect app.py directly."]
        return []

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=6),
        get_steering_messages=steering_hook,
    )
    res = agent.run("Inspect the repository")

    assert res.status == "completed"
    assert res.task_completed is True
    assert res.steering_count == 1
    assert res.follow_up_count == 0
    assert steering_invocations == [0, 1]

    # Turn 1 provider call must see the injected steering message
    turn1_messages: list[Message] = provider.recorded_calls[1]["messages"]  # type: ignore[assignment]
    assert any(
        m.role == "user" and "inspect app.py directly" in m.content
        for m in turn1_messages
    )

    # Trace records steer_mid_run step and validates against trace-schema-v1.json
    assert any(step.state == "steer_mid_run" for step in res.steps)
    assert "steering:turn=0" in res.trace_payload["harness_state"]["progress"]
    assert validate_trace_payload(res.trace_payload) == []

    # Prefix stability is preserved across all turns
    prompt_trace = res.export_prompt_trace()
    assert len(prompt_trace) == 3
    assert len({rec["prefix_text"] for rec in prompt_trace}) == 1


def test_follow_up_hook_resumes_after_completion_within_max_steps(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("initial\n", encoding="utf-8")

    provider = InspectingScriptedProvider(
        [
            # Turn 0: agent would otherwise terminate via plain text
            LLMResponse(content="First pass complete.", tool_calls=[]),
            # Turn 1: agent handles follow-up and calls finish tool
            LLMResponse(
                content="Handling follow-up and finishing.",
                tool_calls=[
                    ToolCall(
                        id="f1",
                        name="finish",
                        arguments={"summary": "Second pass complete."},
                    )
                ],
            ),
            # Turn 2: agent handles second follow-up and finishes cleanly
            LLMResponse(content="All follow-ups done.", tool_calls=[]),
        ]
    )

    seen_answers: list[tuple[int, str]] = []

    def follow_up_hook(turn_index: int, answer: str) -> list[str]:
        seen_answers.append((turn_index, answer))
        if turn_index == 0:
            return ["Also double-check notes.txt before stopping."]
        if turn_index == 1:
            return ["Confirm final status."]
        return []

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=5),
    )
    res = agent.run("Review notes.txt", get_follow_up_messages=follow_up_hook)

    assert res.status == "completed"
    assert res.task_completed is True
    assert res.follow_up_count == 2
    assert res.final_answer == "All follow-ups done."
    assert seen_answers == [
        (0, "First pass complete."),
        (1, "Second pass complete."),
        (2, "All follow-ups done."),
    ]
    assert sum(1 for step in res.steps if step.state == "follow_up") == 2
    assert len({rec["prefix_text"] for rec in res.export_prompt_trace()}) == 1
    assert validate_trace_payload(res.trace_payload) == []


# ---------------------------------------------------------------------------
# 3. Disposable `delegate_explore` Search Subagent (OpenCode pattern)
# ---------------------------------------------------------------------------


def test_delegate_explore_discards_raw_trace_reports_compression_and_blocks_traversal(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_secret = outside / "secret.py"
    outside_secret.write_text("TARGET_TOKEN = 'OUTSIDE_SECRET_999'\n", encoding="utf-8")

    ws = tmp_path / "workspace"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    # Create verbose files so raw exploration trace is much larger than compact summary
    filler = "# " + ("verbose_context_padding " * 80) + "\n"
    for i in range(4):
        (pkg / f"mod_{i}.py").write_text(
            (filler * 6) + f"def handler_{i}():\n    return 'TARGET_TOKEN_{i}'\n" + (filler * 6),
            encoding="utf-8",
        )
    # Symlink escaping workspace should be ignored
    (pkg / "escape_link.py").symlink_to(outside_secret)

    registry = _make_registry(ws, mode="plan")

    # Path traversal argument must be blocked
    escape_call = registry.execute(
        ToolCall(
            id="e_esc",
            name="delegate_explore",
            arguments={"query": "TARGET_TOKEN", "path": "../outside"},
        )
    )
    assert escape_call.ok is False
    assert escape_call.blocked_reason == "workspace_escape"

    # Valid subfolder exploration returns compact summary and compression metadata
    explore_res = registry.execute(
        ToolCall(
            id="e1",
            name="delegate_explore",
            arguments={"query": "TARGET_TOKEN", "path": "pkg"},
        )
    )
    assert explore_res.ok is True
    assert "4 files matched" in explore_res.output
    assert "OUTSIDE_SECRET_999" not in explore_res.output
    assert "escape_link.py" not in explore_res.output
    # Raw verbose padding should NOT be returned in parent output
    assert "verbose_context_padding" not in explore_res.output

    meta = explore_res.metadata
    assert meta["files_matched"] == 4
    assert meta["total_matches"] == 4
    assert meta["discarded_tokens"] > meta["summary_tokens"]
    assert meta["compression_ratio"] > 2.0

    # End-to-end invocation through CodingAgentV2 records metadata in trace step
    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Delegating exploration of pkg",
                tool_calls=[
                    ToolCall(
                        id="de1",
                        name="delegate_explore",
                        arguments={"query": "TARGET_TOKEN", "path": "pkg"},
                    )
                ],
            ),
            LLMResponse(content="Exploration complete.", tool_calls=[]),
        ]
    )
    agent = CodingAgentV2(workspace_root=ws, provider=provider, config=AgentConfig(mode="plan"))
    run_res = agent.run("Find TARGET_TOKEN references in pkg")
    assert run_res.task_completed is True
    tool_steps = [s for s in run_res.steps if s.state == "execute_tool" and s.tool_result]
    assert len(tool_steps) == 1
    step_meta = tool_steps[0].tool_result["metadata"]
    assert step_meta["discarded_tokens"] > step_meta["summary_tokens"]
    assert step_meta["compression_ratio"] > 2.0
    assert validate_trace_payload(run_res.trace_payload) == []


# ---------------------------------------------------------------------------
# 4. Main vs. Group Session Privacy Gateway (OpenClaw pattern)
# ---------------------------------------------------------------------------


def test_session_privacy_gateway_isolates_main_and_group_and_blocks_leaks() -> None:
    secret_note = "PRIVATE_SALARY_KEY_2026"
    shared_note = "Team standup is at 10am UTC"

    gw = SessionPrivacyGateway(
        session_scope="main",
        private_notes=[secret_note],
        shared_notes=[shared_note],
    )

    # Main scope sees both shared and private notes
    main_ctx = gw.render_context(scope="main")
    assert secret_note in main_ctx
    assert shared_note in main_ctx

    # Group scope NEVER sees private notes
    group_ctx = gw.render_context(scope="group")
    assert shared_note in group_ctx
    assert secret_note not in group_ctx
    assert len(gw.get_visible_notes(scope="group")) == 1

    # Attempting to add private note into shared/group context is blocked by default
    with pytest.raises(PrivacyViolationError):
        gw.add_shared_note(f"FYI {secret_note}")

    # When block_on_private_leak=False, private content is redacted before storage
    redacted_note = gw.add_shared_note(
        f"Summary referencing {secret_note}", block_on_private_leak=False
    )
    assert secret_note not in redacted_note.content
    assert REDACTED_MARKER in redacted_note.content

    # Direct group input sanitizer blocks when block=True and redacts otherwise
    with pytest.raises(PrivacyViolationError):
        gw.sanitize_group_input(f"Leak: {secret_note}", block=True)
    sanitized = gw.sanitize_group_input(f"Leak: {secret_note}", block=False)
    assert secret_note not in sanitized
    assert REDACTED_MARKER in sanitized


def test_agent_group_session_never_injects_private_notes_and_redacts_inputs(
    tmp_path: Path,
) -> None:
    (tmp_path / "readme.md").write_text("Hello\n", encoding="utf-8")
    secret = "TOP_SECRET_MAIN_NOTE_XYZ"
    shared = "Shared release checklist v2"

    gw = SessionPrivacyGateway(
        session_scope="group",
        private_notes=[secret],
        shared_notes=[shared],
    )

    # 1) Group-scoped run: private note must NEVER appear in prompt or trace
    group_provider = InspectingScriptedProvider(
        [
            LLMResponse(
                content="Checking readme",
                tool_calls=[ToolCall(id="g1", name="read_file", arguments={"path": "readme.md"})],
            ),
            LLMResponse(content="Done.", tool_calls=[]),
        ]
    )
    group_agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=group_provider,
        config=AgentConfig(session_scope="group", layout_mode="prefix_stable"),
        privacy_gateway=gw,
        get_steering_messages=lambda turn, _msgs: [f"Remind group about {secret}"] if turn == 0 else [],
    )
    group_res = group_agent.run(f"Share status including {secret}")

    assert group_res.session_scope == "group"
    assert group_res.privacy_redactions == 2  # once in request, once in steering message
    assert group_res.task_completed is True
    assert validate_trace_payload(group_res.trace_payload) == []

    for call in group_provider.recorded_calls:
        assert secret not in str(call["system_prompt"])
        assert secret not in str(call["prompt_text"])
        assert shared in str(call["system_prompt"])
    assert secret not in str(group_res.trace_payload)
    assert REDACTED_MARKER in group_res.trace_payload["request"]
    assert len({rec["prefix_text"] for rec in group_res.export_prompt_trace()}) == 1

    # 2) Main-scoped run with same private notes DOES receive private notes
    main_gw = SessionPrivacyGateway(
        session_scope="main",
        private_notes=[secret],
        shared_notes=[shared],
    )
    main_provider = InspectingScriptedProvider(
        [LLMResponse(content="Main session complete.", tool_calls=[])]
    )
    main_agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=main_provider,
        config=AgentConfig(session_scope="main", layout_mode="prefix_stable"),
        privacy_gateway=main_gw,
    )
    main_res = main_agent.run("Check private note")
    assert main_res.session_scope == "main"
    assert main_res.privacy_redactions == 0
    assert secret in str(main_provider.recorded_calls[0]["system_prompt"])
    assert shared in str(main_provider.recorded_calls[0]["system_prompt"])
