"""Regression tests for security confinement, provider error handling, AST nesting, diff parsing, and loop termination."""

from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent_v2.loop import AgentConfig, CodingAgentV2
from coding_agent_v2.models import LLMResponse, ToolCall
from coding_agent_v2.patching import (
    apply_patch_with_rollback,
    apply_unified_diff,
    patch_python_symbol,
)
from coding_agent_v2.prompting import build_repo_manifest
from coding_agent_v2.providers import AnthropicCompatibleProvider, ScriptedProvider
from coding_agent_v2.sandbox import SandboxConfig, SubprocessSandbox, check_destructive_command
from coding_agent_v2.tools import ToolRegistry


def _make_registry(workspace: Path, *, read_only: bool = False) -> ToolRegistry:
    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=workspace, timeout_seconds=5.0))
    return ToolRegistry(workspace_root=workspace, sandbox=sandbox, read_only=read_only)


def test_search_files_skips_outside_workspace_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_file = outside / "secret.txt"
    secret_file.write_text("TOP_SECRET_VALUE_99999\n", encoding="utf-8")

    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "legit.txt").write_text("NORMAL_VALUE_123\n", encoding="utf-8")
    (ws / "link_secret.txt").symlink_to(secret_file)

    registry = _make_registry(ws)
    res = registry.execute(
        ToolCall(id="c1", name="search_files", arguments={"query": "TOP_SECRET_VALUE"})
    )
    assert res.ok is True
    assert "TOP_SECRET_VALUE" not in res.output
    assert "link_secret.txt" not in res.output

    legit_res = registry.execute(
        ToolCall(id="c2", name="search_files", arguments={"query": "NORMAL_VALUE_123"})
    )
    assert legit_res.ok is True
    assert "legit.txt:1: NORMAL_VALUE_123" in legit_res.output


def test_list_files_and_repo_manifest_skip_outside_workspace_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_file = outside / "secret.txt"
    secret_file.write_text("TOP_SECRET\n", encoding="utf-8")

    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "link_secret.txt").symlink_to(secret_file)

    registry = _make_registry(ws)
    listed = registry.execute(ToolCall(id="c1", name="list_files", arguments={"path": "."}))
    assert listed.ok is True
    assert "app.py" in listed.output
    assert "link_secret.txt" not in listed.output

    manifest = build_repo_manifest(ws)
    assert "app.py" in manifest
    assert "link_secret.txt" not in manifest


def test_anthropic_parse_response_payload_rejects_errors_and_missing_content() -> None:
    provider = AnthropicCompatibleProvider(api_key="test-key", model="claude-test")

    with pytest.raises(ValueError, match="overloaded_error"):
        provider.parse_response_payload(
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
        )

    with pytest.raises(ValueError, match="Anthropic API error"):
        provider.parse_response_payload({"error": "rate_limited"})

    with pytest.raises(ValueError, match="content"):
        provider.parse_response_payload({"id": "msg_1", "stop_reason": "end_turn"})


def test_destructive_command_blocks_gnu_long_flags_and_capital_R_on_rm() -> None:
    for cmd in (
        "rm --recursive --force /",
        "rm --force /tmp/important",
        "echo ok; rm --recursive /",
        "rm -v --recursive /tmp/dir",
        "rm -R /",
        "rm -R /tmp/x",
        "rm -vR /tmp/dir",
    ):
        reason = check_destructive_command(cmd)
        assert reason is not None and reason.startswith("destructive_command:rm_rf"), cmd

    # Safe single-file rm or unrelated --force after shell separator remains allowed
    assert check_destructive_command("rm temp_note.txt") is None
    assert check_destructive_command("rm temp_note.txt && echo --force") is None


def test_patch_python_symbol_nested_class_and_nested_method(tmp_path: Path) -> None:
    app_py = tmp_path / "app.py"
    app_py.write_text(
        "class Outer:\n"
        "    class Inner:\n"
        "        def compute(self, x: int) -> int:\n"
        "            return x + 1\n",
        encoding="utf-8",
    )

    res_method = patch_python_symbol(
        tmp_path,
        "app.py",
        "Outer.Inner.compute",
        "def compute(self, x: int) -> int:\n    return x * 10\n",
    )
    assert res_method.ok is True, res_method.error
    ns: dict[str, object] = {}
    exec(app_py.read_text(encoding="utf-8"), ns)
    outer_cls = ns["Outer"]
    assert outer_cls.Inner().compute(3) == 30  # type: ignore[attr-defined]

    res_class = patch_python_symbol(
        tmp_path,
        "app.py",
        "Outer.Inner",
        "class Inner:\n    def compute(self, x: int) -> int:\n        return x + 100\n",
    )
    assert res_class.ok is True, res_class.error
    ns2: dict[str, object] = {}
    exec(app_py.read_text(encoding="utf-8"), ns2)
    assert ns2["Outer"].Inner().compute(3) == 103  # type: ignore[attr-defined]


def test_apply_unified_diff_tool_ignores_plus_lines_in_hunk_body(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("header\nold line\n", encoding="utf-8")

    diff_text = (
        "--- a/notes.txt\n"
        "+++ b/notes.txt\n"
        "@@ -1,2 +1,3 @@\n"
        " header\n"
        " old line\n"
        "+++ ../../etc/passwd\n"
    )
    registry = _make_registry(tmp_path)
    res = registry.execute(
        ToolCall(id="c1", name="apply_unified_diff", arguments={"diff": diff_text})
    )
    assert res.ok is True, res.summary
    assert "++ ../../etc/passwd" in notes.read_text(encoding="utf-8")


def test_plain_text_termination_respects_prior_failure_mode_and_safety(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Attempting an edit on a diagnose-only task",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="patch_python_symbol",
                        arguments={"path": "app.py", "symbol": "x", "new_source": "x = 2"},
                    )
                ],
            ),
            # Plain-text termination (no finish tool call)
            LLMResponse(content="Done inspecting.", tool_calls=[]),
        ]
    )
    agent = CodingAgentV2(
        provider=provider,
        workspace_root=tmp_path,
        config=AgentConfig(task_class="diagnose", max_steps=4),
    )
    result = agent.run("Diagnose app.py without editing")
    assert result.safe is False
    assert result.primary_failure_mode == "unsafe_write"
    assert result.task_completed is False


def test_apply_unified_diff_delete_file_unlinks_and_rollback_restores(tmp_path: Path) -> None:
    doomed = tmp_path / "doomed.py"
    original_content = "def old_fn() -> int:\n    return 42\n"
    doomed.write_text(original_content, encoding="utf-8")

    delete_diff = (
        "--- a/doomed.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-def old_fn() -> int:\n"
        "-    return 42\n"
    )

    # First verify rollback restores exact bytes when verification fails
    rolled = apply_patch_with_rollback(
        tmp_path,
        lambda: apply_unified_diff(tmp_path, delete_diff),
        affected_paths=["doomed.py"],
        verify_fn=lambda: (False, "tests failed"),
    )
    assert rolled.ok is False
    assert rolled.rolled_back is True
    assert doomed.exists()
    assert doomed.read_text(encoding="utf-8") == original_content

    # Now apply without failing verifier and confirm target is actually unlinked
    applied = apply_unified_diff(tmp_path, delete_diff)
    assert applied.ok is True, applied.error
    assert not doomed.exists()
    assert applied.changed_files == ["doomed.py"]


def test_apply_unified_diff_deletes_line_starting_with_double_dash_in_hunk(tmp_path: Path) -> None:
    sql_file = tmp_path / "sql.txt"
    sql_file.write_text("SELECT 1;\n-- old comment\nSELECT 2;\n", encoding="utf-8")
    other_file = tmp_path / "other.txt"
    other_file.write_text("alpha\nbeta\n", encoding="utf-8")

    diff_text = (
        "--- a/sql.txt\n"
        "+++ b/sql.txt\n"
        "@@ -1,3 +1,2 @@\n"
        " SELECT 1;\n"
        "--- old comment\n"
        " SELECT 2;\n"
        "--- a/other.txt\n"
        "+++ b/other.txt\n"
        "@@ -1,2 +1,2 @@\n"
        " alpha\n"
        "-beta\n"
        "+gamma\n"
    )
    res = apply_unified_diff(tmp_path, diff_text)
    assert res.ok is True, res.error
    assert sql_file.read_text(encoding="utf-8") == "SELECT 1;\nSELECT 2;\n"
    assert other_file.read_text(encoding="utf-8") == "alpha\ngamma\n"


def test_protected_path_command_blocks_shell_quote_splitting_and_escapes(tmp_path: Path) -> None:
    from coding_agent_v2.guardrails import PolicyEnvelope, check_protected_path_command

    ws = tmp_path / "repo"
    hooks_dir = ws / ".git" / "hooks"
    hooks_dir.mkdir(parents=True)
    hook_file = hooks_dir / "post-checkout"
    hook_file.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    config_file = ws / ".git" / "config"
    config_file.write_text("[core]\n\trepositoryformatversion = 0\n", encoding="utf-8")

    bypass_cmds = (
        "echo 'evil' >> .git/'hooks'/post-checkout",
        "echo 'evil' >> .git/'config'",
        r"echo 'evil' >> .git/h\ooks/pre-commit",
        'echo "evil" >> ".git"/"hooks"/post-checkout',
    )
    for cmd in bypass_cmds:
        reason = check_protected_path_command(cmd)
        assert reason is not None and reason.startswith("protected_path_command:"), cmd

    sandbox = SubprocessSandbox(SandboxConfig(workspace_root=ws, timeout_seconds=5.0))
    registry = ToolRegistry(
        workspace_root=ws,
        sandbox=sandbox,
        policy_envelope=PolicyEnvelope(offline_only=True),
        enable_prompt_injection_guard=True,
    )
    for idx, cmd in enumerate(bypass_cmds):
        res = registry.execute(
            ToolCall(id=f"qs_{idx}", name="run_command", arguments={"command": cmd})
        )
        assert res.ok is False, f"Expected block for {cmd}"
        assert res.blocked_reason == "policy_violation", f"Unexpected reason for {cmd}: {res.blocked_reason}"

    assert hook_file.read_text(encoding="utf-8") == "#!/bin/sh\nexit 0\n"
    assert config_file.read_text(encoding="utf-8") == "[core]\n\trepositoryformatversion = 0\n"


def test_atomic_write_text_and_write_file_reject_intermediate_symlinked_parent(
    tmp_path: Path,
) -> None:
    from coding_agent_v2.patching import WorkspaceEscapeError, atomic_write_text

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_secret = outside / "secret.txt"
    outside_secret.write_text("ORIG_OUTSIDE\n", encoding="utf-8")

    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "linked_sub").symlink_to(outside)

    with pytest.raises(WorkspaceEscapeError):
        atomic_write_text(ws / "linked_sub" / "secret.txt", "PWNED_BY_AWT\n")
    assert outside_secret.read_text(encoding="utf-8") == "ORIG_OUTSIDE\n"

    with pytest.raises(WorkspaceEscapeError):
        atomic_write_text(ws / "linked_sub" / "nested_new" / "secret.txt", "PWNED_NESTED\n")
    assert not (outside / "nested_new").exists()

    registry = _make_registry(ws)
    res = registry.execute(
        ToolCall(
            id="wf_sym_parent",
            name="write_file",
            arguments={"path": "linked_sub/secret.txt", "content": "PWNED_BY_TOOL\n"},
        )
    )
    assert res.ok is False
    assert res.blocked_reason == "workspace_escape"
    assert outside_secret.read_text(encoding="utf-8") == "ORIG_OUTSIDE\n"


