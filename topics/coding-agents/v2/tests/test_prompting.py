"""Tests for prefix-stable vs prefix-breaking prompting, Contract 2 export, and compaction."""

from __future__ import annotations

from coding_agent_v2.models import Message, ToolCall, ToolSpec
from coding_agent_v2.prompting import PromptBuilder, TokenBudgetTracker, estimate_tokens


def _sample_tools() -> list[ToolSpec]:
    return [
        ToolSpec(name="run_command", kind="command", description="Run shell command"),
        ToolSpec(name="read_file", kind="read_only", description="Read a file"),
    ]


def test_prefix_stable_keeps_byte_identical_prefix_across_turns() -> None:
    builder = PromptBuilder(
        session_id="sess-stable",
        system_prompt="You are a coding agent.",
        tools=_sample_tools(),
        repo_manifest="WORKSPACE MANIFEST:\n- app.py\n- tests/test_app.py",
        layout_mode="prefix_stable",
        budget=TokenBudgetTracker(max_context_tokens=4096),
    )
    messages = [Message(role="user", content="Fix add()")]
    rec0, messages = builder.build_turn(
        turn_index=0, goal="Fix add()", task_class="fix", messages=messages
    )
    messages.append(
        Message(
            role="assistant",
            content="Running pytest.",
            tool_calls=[ToolCall(id="c1", name="run_command", arguments={"command": "pytest -q"})],
        )
    )
    messages.append(
        Message(role="tool", content="1 failed", tool_call_id="c1", tool_name="run_command")
    )
    rec1, messages = builder.build_turn(
        turn_index=1, goal="Fix add()", task_class="fix", messages=messages
    )

    assert rec0.prefix_text != ""
    assert rec0.prefix_text == rec1.prefix_text
    assert rec1.full_prompt_text.startswith(rec0.prefix_text)
    assert [s.kind for s in rec0.segments] == ["system", "tools", "repo", "history"]
    assert all(s.stable for s in rec0.segments[:3])
    assert not rec0.segments[3].stable


def test_prefix_breaking_diverges_every_turn() -> None:
    builder = PromptBuilder(
        session_id="sess-breaking",
        system_prompt="You are a coding agent.",
        tools=_sample_tools(),
        repo_manifest="WORKSPACE MANIFEST:\n- app.py",
        layout_mode="prefix_breaking",
        budget=TokenBudgetTracker(max_context_tokens=4096),
    )
    messages = [Message(role="user", content="Fix add()")]
    rec0, messages = builder.build_turn(
        turn_index=0, goal="Fix add()", task_class="fix", messages=messages
    )
    builder.budget.record_usage(120, 30)
    messages.append(Message(role="assistant", content="Step 1"))
    rec1, messages = builder.build_turn(
        turn_index=1, goal="Fix add()", task_class="fix", messages=messages
    )

    assert rec0.prefix_text == ""
    assert rec1.prefix_text == ""
    assert rec0.segments[0].text != rec1.segments[0].text
    assert all(not s.stable for s in rec0.segments)


def test_compaction_triggers_and_preserves_static_prefix() -> None:
    budget = TokenBudgetTracker(
        max_context_tokens=200, compaction_threshold_ratio=0.6
    )
    builder = PromptBuilder(
        session_id="sess-compact",
        system_prompt="Static system prompt.",
        tools=_sample_tools(),
        repo_manifest="WORKSPACE MANIFEST:\n- a.py",
        layout_mode="prefix_stable",
        budget=budget,
        keep_recent_turns=2,
    )
    messages = [
        Message(role="user", content="Fix bug in a.py"),
        Message(
            role="assistant",
            content="Reading a.py",
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
        ),
        Message(
            role="tool",
            content="FAILED assertion error " + ("x" * 600),
            tool_call_id="c1",
            tool_name="read_file",
        ),
        Message(role="assistant", content="Analyzing failure details."),
        Message(role="tool", content="Still failing on edge case", tool_call_id="c2", tool_name="run_command"),
    ]

    rec0, _ = builder.build_turn(
        turn_index=0, goal="Fix bug in a.py", task_class="fix", messages=messages[:1]
    )
    rec1, compacted_msgs = builder.build_turn(
        turn_index=1, goal="Fix bug in a.py", task_class="fix", messages=messages
    )

    assert rec1.compacted is True
    assert budget.compaction_count == 1
    assert len(compacted_msgs) == 2
    assert rec1.prefix_text == rec0.prefix_text
    assert any(seg.kind == "checkpoint" for seg in rec1.segments)
    checkpoint_seg = next(seg for seg in rec1.segments if seg.kind == "checkpoint")
    assert "a.py" in checkpoint_seg.text

    # Contract 2 schema check
    exported = builder.export_prompt_trace()
    assert len(exported) == 2
    for item in exported:
        assert set(item.keys()) == {
            "session_id",
            "turn_index",
            "layout_mode",
            "prefix_text",
            "full_prompt_text",
            "segments",
            "compacted",
        }
        assert item["layout_mode"] in {"prefix_stable", "prefix_breaking"}
        for seg in item["segments"]:
            assert seg["kind"] in {"system", "tools", "repo", "history", "checkpoint"}
            assert isinstance(seg["stable"], bool)
            assert isinstance(seg["est_tokens"], int)


def test_estimate_tokens_basic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcdefgh") == 2
