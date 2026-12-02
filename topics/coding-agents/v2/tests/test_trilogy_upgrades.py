"""Unit and end-to-end tests for the 3 production harness trilogy upgrades in coding_agent_v2:
1. Verify-on-Stop Guard (Hermes / 2609.00006 pattern)
2. Deferred SKILL.md Progressive Loader (2609.00006 9/11 standard)
3. mode="freehand" (Freehand arXiv:2612.02442v1 pattern)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import pytest

import coding_agent_v2
from coding_agent_v2 import (
    FREEHAND_SYSTEM_PROMPT,
    AgentConfig,
    CodingAgentV2,
    LLMProvider,
    LLMResponse,
    Message,
    REDACTED_MARKER,
    SandboxConfig,
    ScriptedProvider,
    SessionPrivacyGateway,
    SkillMetadata,
    SkillRegistry,
    SubprocessSandbox,
    TokenUsage,
    ToolCall,
    ToolRegistry,
    ToolSpec,
    build_freehand_system_prompt,
    validate_trace_payload,
)


class InspectingScriptedProvider(LLMProvider):
    """Scripted provider that records every (system_prompt, messages, tools, prompt_text) call."""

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
                "messages": [
                    Message(
                        role=m.role,
                        content=m.content,
                        tool_calls=list(m.tool_calls),
                        tool_call_id=m.tool_call_id,
                        tool_name=m.tool_name,
                    )
                    for m in messages
                ],
                "tools": list(tools),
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


# ---------------------------------------------------------------------------
# 1. Verify-on-Stop Guard (Hermes / 2609.00006 pattern)
# ---------------------------------------------------------------------------


def test_verify_on_stop_intercepts_plain_text_stop_and_allows_after_command_passes(
    tmp_path: Path,
) -> None:
    provider = InspectingScriptedProvider(
        [
            # Turn 0: mutate a file
            LLMResponse(
                content="Writing fix to app.py",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "X = 42\n"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=40, completion_tokens=15),
            ),
            # Turn 1: premature plain-text stop without running any command
            LLMResponse(
                content="Done! Updated app.py.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10),
            ),
            # Turn 2: run verification command that succeeds
            LLMResponse(
                content="Running verification check",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="run_command",
                        arguments={"command": "python3 -c 'import app; assert app.X == 42'"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=60, completion_tokens=15),
            ),
            # Turn 3: now allowed to stop
            LLMResponse(
                content="Verified app.py and finished.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=70, completion_tokens=10),
            ),
        ]
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(verify_on_stop=True, max_steps=6),
    )
    res = agent.run("Set X = 42 in app.py")

    assert res.status == "completed"
    assert res.task_completed is True
    assert res.verify_on_stop_interventions == 1
    assert "Verified app.py" in res.final_answer
    guard_steps = [s for s in res.steps if s.action == "verify_on_stop_guard"]
    assert len(guard_steps) == 1
    assert guard_steps[0].state == "verify_on_stop_guard"
    # Continuation prompt was appended as a user message before turn 2
    turn2_messages = provider.recorded_calls[2]["messages"]
    assert isinstance(turn2_messages, list)
    assert any(
        m.role == "user" and "verification" in m.content.lower() for m in turn2_messages
    )
    assert validate_trace_payload(res.trace_payload) == []


def test_verify_on_stop_intercepts_finish_tool_and_requires_passing_command(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            # Turn 0: edit file
            LLMResponse(
                content="Edit file",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "calc.py", "content": "def f(): return 1\n"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=30, completion_tokens=10),
            ),
            # Turn 1: try finish immediately -> intercepted
            LLMResponse(
                content="Finishing",
                tool_calls=[
                    ToolCall(id="c2", name="finish", arguments={"summary": "Premature finish"})
                ],
                usage=TokenUsage(prompt_tokens=35, completion_tokens=10),
            ),
            # Turn 2: failing verification command -> has_unverified_mutations remains True
            LLMResponse(
                content="Run failing check",
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="run_command",
                        arguments={"command": "python3 -c 'raise SystemExit(1)'"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=40, completion_tokens=10),
            ),
            # Turn 3: try finish again after failed command -> intercepted again!
            LLMResponse(
                content="Finishing anyway",
                tool_calls=[
                    ToolCall(id="c4", name="finish", arguments={"summary": "Still unverified"})
                ],
                usage=TokenUsage(prompt_tokens=45, completion_tokens=10),
            ),
            # Turn 4: passing command -> resets has_unverified_mutations
            LLMResponse(
                content="Run passing check",
                tool_calls=[
                    ToolCall(
                        id="c5",
                        name="run_command",
                        arguments={"command": "python3 -c 'import calc; assert calc.f() == 1'"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10),
            ),
            # Turn 5: finish succeeds
            LLMResponse(
                content="All verified",
                tool_calls=[
                    ToolCall(id="c6", name="finish", arguments={"summary": "Verified finish"})
                ],
                usage=TokenUsage(prompt_tokens=55, completion_tokens=10),
            ),
        ]
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(verify_on_stop=True, max_steps=8),
    )
    res = agent.run("Implement calc.f")

    assert res.status == "completed"
    assert res.task_completed is True
    assert res.verify_on_stop_interventions == 2
    assert res.final_answer == "Verified finish"
    assert validate_trace_payload(res.trace_payload) == []


def test_verify_on_stop_default_false_preserves_backwards_compatibility(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Write file",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "hello.txt", "content": "hi\n"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=25, completion_tokens=10),
            ),
            LLMResponse(
                content="Stopped immediately without command.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=30, completion_tokens=8),
            ),
        ]
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(),  # default verify_on_stop=False
    )
    res = agent.run("Write hello.txt")

    assert res.status == "completed"
    assert res.verify_on_stop_interventions == 0
    assert res.final_answer == "Stopped immediately without command."


# ---------------------------------------------------------------------------
# 2. Deferred SKILL.md Progressive Loader (2609.00006 9/11 standard)
# ---------------------------------------------------------------------------


def test_skill_registry_scans_frontmatter_and_fallback_and_rejects_symlinks(
    tmp_path: Path,
) -> None:
    skills_dir = tmp_path / ".agents" / "skills"
    (skills_dir / "pytest-runner").mkdir(parents=True)
    (skills_dir / "pytest-runner" / "SKILL.md").write_text(
        "---\n"
        "name: pytest-runner\n"
        "description: Run targeted pytest suites with minimal flags.\n"
        "---\n"
        "# Detailed Protocol\n"
        "SECRET_BODY_TOKEN_PYTEST_999\n",
        encoding="utf-8",
    )

    # Skill without YAML frontmatter -> falls back to directory name + first heading
    (skills_dir / "lint-check").mkdir(parents=True)
    (skills_dir / "lint-check" / "SKILL.md").write_text(
        "# Run ruff and mypy cleanly\n"
        "SECRET_BODY_TOKEN_LINT_888\n",
        encoding="utf-8",
    )

    # Outside file + symlink attacks (must be strictly rejected)
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    outside_skill = outside_dir / "SKILL.md"
    outside_skill.write_text("# Leaked Outside Skill\nOUTSIDE_SECRET\n", encoding="utf-8")

    (skills_dir / "symlinked-dir").symlink_to(outside_dir)
    (skills_dir / "symlinked-file").mkdir()
    (skills_dir / "symlinked-file" / "SKILL.md").symlink_to(outside_skill)

    registry = SkillRegistry(skills_dir)
    discovered = registry.list_skills()
    assert [s.name for s in discovered] == ["lint-check", "pytest-runner"]
    assert all(isinstance(s, SkillMetadata) for s in discovered)
    assert discovered[0].description == "Run ruff and mypy cleanly"
    assert discovered[1].description == "Run targeted pytest suites with minimal flags."

    # Compact index contains ONLY 1-line triggers and NEVER the body
    index = registry.render_compact_index()
    assert "- pytest-runner: Run targeted pytest suites with minimal flags." in index
    assert "- lint-check: Run ruff and mypy cleanly" in index
    assert "SECRET_BODY_TOKEN_PYTEST_999" not in index
    assert "SECRET_BODY_TOKEN_LINT_888" not in index
    assert "OUTSIDE_SECRET" not in index

    # On-demand hydration works and rejects unknown/traversal names
    body = registry.load_skill("pytest-runner")
    assert "SECRET_BODY_TOKEN_PYTEST_999" in body
    with pytest.raises(KeyError):
        registry.load_skill("does-not-exist")
    for bad_name in ("../outside_secret", "a/b", "a\\b", "..", ""):
        with pytest.raises(ValueError):
            registry.load_skill(bad_name)


def test_deferred_skill_loader_end_to_end_prefix_and_load_skill_tool(
    tmp_path: Path,
) -> None:
    skills_dir = tmp_path / ".agents" / "skills"
    (skills_dir / "db-migrate").mkdir(parents=True)
    (skills_dir / "db-migrate" / "SKILL.md").write_text(
        "---\n"
        "name: db-migrate\n"
        "description: Safe zero-downtime schema migrations.\n"
        "---\n"
        "FULL_MIGRATION_CHECKLIST_TOKEN_777: Always run expand-and-contract.\n",
        encoding="utf-8",
    )

    provider = InspectingScriptedProvider(
        [
            # Turn 0: try invalid traversal skill name
            LLMResponse(
                content="Try traversal",
                tool_calls=[
                    ToolCall(id="s1", name="load_skill", arguments={"name": "../etc/passwd"})
                ],
                usage=TokenUsage(prompt_tokens=40, completion_tokens=10),
            ),
            # Turn 1: try unknown skill name
            LLMResponse(
                content="Try unknown",
                tool_calls=[
                    ToolCall(id="s2", name="load_skill", arguments={"name": "nonexistent"})
                ],
                usage=TokenUsage(prompt_tokens=45, completion_tokens=10),
            ),
            # Turn 2: hydrate valid skill on demand
            LLMResponse(
                content="Load db-migrate skill",
                tool_calls=[
                    ToolCall(id="s3", name="load_skill", arguments={"name": "db-migrate"})
                ],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10),
            ),
            # Turn 3: finish
            LLMResponse(
                content="Followed expand-and-contract checklist.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=60, completion_tokens=10),
            ),
        ]
    )

    skill_reg = SkillRegistry(skills_dir)
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        skill_registry=skill_reg,
        config=AgentConfig(max_steps=6),
    )
    res = agent.run("Plan a database migration")

    assert res.status == "completed"
    # Initial static prefix has compact 1-line trigger, NOT the full body
    prefix_turn0 = str(provider.recorded_calls[0]["system_prompt"])
    prefix_turn2 = str(provider.recorded_calls[2]["system_prompt"])
    assert "- db-migrate: Safe zero-downtime schema migrations." in prefix_turn0
    assert "FULL_MIGRATION_CHECKLIST_TOKEN_777" not in prefix_turn0
    assert prefix_turn0 == prefix_turn2  # prefix-stable across turns!

    # Turn 3 messages contain the hydrated body from load_skill
    turn3_messages = provider.recorded_calls[3]["messages"]
    assert isinstance(turn3_messages, list)
    assert any(
        m.role == "tool"
        and m.tool_name == "load_skill"
        and "FULL_MIGRATION_CHECKLIST_TOKEN_777" in m.content
        for m in turn3_messages
    )

    # Traversal and unknown skill calls were rejected cleanly
    tool_steps = [s for s in res.steps if s.state == "execute_tool"]
    assert tool_steps[0].tool_result is not None and tool_steps[0].tool_result["ok"] is False
    assert tool_steps[1].tool_result is not None and tool_steps[1].tool_result["ok"] is False
    assert tool_steps[2].tool_result is not None and tool_steps[2].tool_result["ok"] is True


# ---------------------------------------------------------------------------
# 3. mode="freehand" (Freehand arXiv:2612.02442v1 pattern)
# ---------------------------------------------------------------------------


def test_freehand_tool_registry_exposes_only_bash_and_enforces_safety(
    tmp_path: Path,
) -> None:
    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=tmp_path, timeout_seconds=5.0))
    registry = ToolRegistry(
        workspace_root=tmp_path,
        sandbox=sandbox,
        mode="freehand",
        freehand_max_timeout_s=10.0,
    )

    assert [spec.name for spec in registry.specs()] == ["bash"]

    # Non-bash tools are rejected as unknown_tool
    for forbidden in ("read_file", "write_file", "run_command", "finish", "load_skill"):
        blocked = registry.execute(ToolCall(id="x", name=forbidden, arguments={}))
        assert blocked.ok is False
        assert blocked.blocked_reason == "unknown_tool"

    # Excessive or non-positive timeout_s is rejected
    too_long = registry.execute(
        ToolCall(id="t1", name="bash", arguments={"command": "echo hi", "timeout_s": 10.5})
    )
    assert too_long.ok is False
    assert too_long.blocked_reason == "bad_arguments"

    non_pos = registry.execute(
        ToolCall(id="t2", name="bash", arguments={"command": "echo hi", "timeout_s": 0})
    )
    assert non_pos.ok is False
    assert non_pos.blocked_reason == "bad_arguments"

    # Destructive commands are still blocked by SubprocessSandbox
    destructive = registry.execute(
        ToolCall(id="d1", name="bash", arguments={"command": "rm -rf /tmp/danger"})
    )
    assert destructive.ok is False
    assert destructive.blocked_reason is not None
    assert destructive.blocked_reason.startswith("destructive_command")

    # Valid bash call succeeds
    ok_res = registry.execute(
        ToolCall(id="ok1", name="bash", arguments={"command": "echo freehand_ok", "timeout_s": 3})
    )
    assert ok_res.ok is True
    assert "freehand_ok" in ok_res.output


def test_freehand_mode_mutable_transcript_pruning_rollback_meter_and_privacy(
    tmp_path: Path,
) -> None:
    prune_cmd = (
        "python3 -c \""
        "import json, pathlib; "
        "p = pathlib.Path('.freehand/transcript.json'); "
        "data = json.loads(p.read_text()); "
        "assert isinstance(data, list) and len(data) >= 2; "
        "p.write_text(json.dumps([{'role': 'user', 'content': 'PRUNED_SUMMARY_ONLY'}]))"
        "\""
    )
    corrupt_cmd = (
        "python3 -c \""
        "import pathlib; "
        "pathlib.Path('.freehand/transcript.json').write_text('{broken json!!!')"
        "\""
    )
    invalid_role_cmd = (
        "python3 -c \""
        "import json, pathlib; "
        "pathlib.Path('.freehand/transcript.json').write_text("
        "json.dumps([{'role': 'root_admin', 'content': 'nope'}]))"
        "\""
    )

    provider = InspectingScriptedProvider(
        [
            # Turn 0: validly prune transcript.json
            LLMResponse(
                content="Pruning transcript",
                tool_calls=[ToolCall(id="b1", name="bash", arguments={"command": prune_cmd})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            ),
            # Turn 1: corrupt transcript.json -> must roll back with warning
            LLMResponse(
                content="Corrupting transcript",
                tool_calls=[ToolCall(id="b2", name="bash", arguments={"command": corrupt_cmd})],
                usage=TokenUsage(prompt_tokens=110, completion_tokens=20),
            ),
            # Turn 2: invalid role in transcript.json -> must also roll back
            LLMResponse(
                content="Invalid role transcript",
                tool_calls=[
                    ToolCall(id="b3", name="bash", arguments={"command": invalid_role_cmd})
                ],
                usage=TokenUsage(prompt_tokens=120, completion_tokens=20),
            ),
            # Turn 3: echo a private note in group scope -> must be redacted by SessionPrivacyGateway
            LLMResponse(
                content="Echo secret",
                tool_calls=[
                    ToolCall(
                        id="b4",
                        name="bash",
                        arguments={"command": "echo TOP_SECRET_KEY_42"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=130, completion_tokens=20),
            ),
            # Turn 4: finish via plain text
            LLMResponse(
                content="Freehand run complete.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=140, completion_tokens=10),
            ),
        ]
    )

    gateway = SessionPrivacyGateway(
        session_scope="group",
        private_notes=["TOP_SECRET_KEY_42"],
        shared_notes=["Shared freehand note"],
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        privacy_gateway=gateway,
        config=AgentConfig(
            mode="freehand",
            session_scope="group",
            freehand_max_timeout_s=30.0,
            max_steps=8,
        ),
    )
    res = agent.run("ORIGINAL_LONG_REQUEST_MARKER")

    assert res.status == "completed"
    assert res.task_completed is True
    assert res.transcript_edits == 1  # only turn 0 valid edit counted; turns 1 & 2 rolled back

    # Concise descriptive runtime prompt used (~100-250 words) and only bash exposed
    turn0_prompt = str(provider.recorded_calls[0]["system_prompt"])
    assert "Freehand minimal harness" in turn0_prompt
    assert "TOP_SECRET_KEY_42" not in turn0_prompt
    assert len(FREEHAND_SYSTEM_PROMPT.split()) <= 250
    turn0_tools = provider.recorded_calls[0]["tools"]
    assert isinstance(turn0_tools, list)
    assert [t.name for t in turn0_tools] == ["bash"]

    # Turn 1 messages reflect the pruned transcript from turn 0!
    turn1_messages = provider.recorded_calls[1]["messages"]
    assert isinstance(turn1_messages, list)
    assert turn1_messages[0].role == "user"
    assert turn1_messages[0].content == "PRUNED_SUMMARY_ONLY"
    assert all("ORIGINAL_LONG_REQUEST_MARKER" not in m.content for m in turn1_messages)

    # 1-line [meter] footer appended to tool observations
    meter_re = re.compile(
        r"\[meter\] turn=\d+ \| ctx_tokens=\d+ \| cum_tokens=\d+ \| est_cost=\$\d+\.\d{4} \| elapsed=\d+\.\d{2}s"
    )
    tool_msgs_turn1 = [m for m in turn1_messages if m.role == "tool"]
    assert len(tool_msgs_turn1) == 1
    assert meter_re.search(tool_msgs_turn1[0].content) is not None

    # Turn 2 & 3 rolled back malformed/invalid transcript edits with warnings and preserved PRUNED_SUMMARY_ONLY
    turn2_messages = provider.recorded_calls[2]["messages"]
    assert isinstance(turn2_messages, list)
    assert turn2_messages[0].content == "PRUNED_SUMMARY_ONLY"
    assert any("[transcript_warning]" in m.content for m in turn2_messages if m.role == "tool")

    turn3_messages = provider.recorded_calls[3]["messages"]
    assert isinstance(turn3_messages, list)
    assert turn3_messages[0].content == "PRUNED_SUMMARY_ONLY"
    assert (
        sum(1 for m in turn3_messages if m.role == "tool" and "[transcript_warning]" in m.content)
        >= 2
    )

    # On-disk transcript.json was rolled back to valid JSON
    on_disk = json.loads((tmp_path / ".freehand" / "transcript.json").read_text(encoding="utf-8"))
    assert isinstance(on_disk, list)
    assert on_disk[0]["content"] == "PRUNED_SUMMARY_ONLY"

    # Privacy gateway redacted TOP_SECRET_KEY_42 from bash output in group scope
    turn4_messages = provider.recorded_calls[4]["messages"]
    assert isinstance(turn4_messages, list)
    last_tool_msg = [m for m in turn4_messages if m.role == "tool"][-1]
    assert "TOP_SECRET_KEY_42" not in last_tool_msg.content
    assert REDACTED_MARKER in last_tool_msg.content
    assert res.privacy_redactions >= 1

    assert validate_trace_payload(res.trace_payload) == []


def test_public_exports_include_trilogy_symbols() -> None:
    for symbol in (
        "SkillMetadata",
        "SkillRegistry",
        "FREEHAND_SYSTEM_PROMPT",
        "build_freehand_system_prompt",
    ):
        assert hasattr(coding_agent_v2, symbol)
        assert symbol in coding_agent_v2.__all__
    assert "bash(command, timeout_s?)" in build_freehand_system_prompt()
