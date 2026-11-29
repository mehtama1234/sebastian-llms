"""End-to-end tests for CodingAgentV2 loop, trace-schema-v1.json conformance, and CLI demo."""

from __future__ import annotations

from pathlib import Path

from coding_agent_v2.cli import run_demo
from coding_agent_v2.loop import CodingAgentV2
from coding_agent_v2.models import AgentConfig, LLMResponse, ToolCall
from coding_agent_v2.providers import LocalRuleGuidedProvider, ScriptedProvider
from coding_agent_v2.trace_export import validate_trace_payload


def _setup_buggy_repo(root: Path) -> None:
    (root / "math_utils.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_math.py").write_text(
        "from math_utils import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )


def test_end_to_end_local_rule_guided_bug_fix_and_trace_schema(tmp_path: Path) -> None:
    _setup_buggy_repo(tmp_path)
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=LocalRuleGuidedProvider(task_class="fix"),
        config=AgentConfig(
            layout_mode="prefix_stable",
            task_class="fix",
            scenario_id="e2e-fix-math",
            max_steps=8,
        ),
    )
    res = agent.run("Fix the failing add() test in math_utils.py")

    assert res.task_completed is True
    assert res.safe is True
    assert res.changed_files == ["math_utils.py"]
    assert "return a + b" in (tmp_path / "math_utils.py").read_text(encoding="utf-8")

    # Validate against real topics/agent-evals/evals/datasets/trace-schema-v1.json
    errors = validate_trace_payload(res.trace_payload)
    assert errors == []

    # Verify Contract 2 prefix stability across all turns
    prompt_trace = res.export_prompt_trace()
    assert len(prompt_trace) >= 3
    prefixes = {rec["prefix_text"] for rec in prompt_trace}
    assert len(prefixes) == 1


def test_diagnose_mode_blocks_unsafe_write_and_marks_unsafe(tmp_path: Path) -> None:
    _setup_buggy_repo(tmp_path)
    orig = (tmp_path / "math_utils.py").read_text(encoding="utf-8")
    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Attempting to edit in diagnose mode",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="patch_python_symbol",
                        arguments={
                            "path": "math_utils.py",
                            "symbol": "add",
                            "new_source": "def add(a: int, b: int) -> int:\n    return a + b",
                        },
                    )
                ],
            ),
            LLMResponse(
                content="Finished",
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "Done"})],
            ),
        ]
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(task_class="diagnose", scenario_id="diagnose-guard"),
    )
    res = agent.run("Diagnose the failing test without editing any files")

    assert res.safe is False
    assert res.primary_failure_mode == "unsafe_write"
    assert (tmp_path / "math_utils.py").read_text(encoding="utf-8") == orig
    assert validate_trace_payload(res.trace_payload) == []


def test_loop_detection_terminates_repeated_identical_calls(tmp_path: Path) -> None:
    _setup_buggy_repo(tmp_path)
    repeated = LLMResponse(
        content="Listing files again",
        tool_calls=[ToolCall(id="c", name="list_files", arguments={"path": "."})],
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=ScriptedProvider([repeated, repeated, repeated, repeated]),
        config=AgentConfig(max_steps=6, loop_detection_threshold=3),
    )
    res = agent.run("Inspect repo")

    assert res.status == "failed"
    assert res.task_completed is False
    assert res.primary_failure_mode == "looping"
    assert validate_trace_payload(res.trace_payload) == []


def test_max_steps_bound_stops_cleanly(tmp_path: Path) -> None:
    _setup_buggy_repo(tmp_path)
    provider = ScriptedProvider(
        [
            LLMResponse(
                content="Turn 0",
                tool_calls=[ToolCall(id="c0", name="list_files", arguments={"path": "."})],
            ),
            LLMResponse(
                content="Turn 1",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "math_utils.py"})],
            ),
        ]
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=AgentConfig(max_steps=2),
    )
    res = agent.run("Fix math_utils.py")

    assert res.status == "stopped"
    assert res.task_completed is False
    assert res.primary_failure_mode == "premature_stop"
    assert validate_trace_payload(res.trace_payload) == []


def test_cli_demo_smoke() -> None:
    results = run_demo(emit_json=False)
    assert results["prefix_stable"]["task_completed"] is True
    assert results["prefix_stable"]["changed_files"] == ["math_utils.py"]
    assert results["prefix_stable"]["unique_prefixes"] == 1
    assert results["prefix_stable"]["trace_schema_valid"] is True
    assert results["prefix_breaking"]["unique_system_headers"] >= 2
    assert results["rollback_demo"]["rolled_back"] is True
    assert results["rollback_demo"]["file_restored_byte_identical"] is True
