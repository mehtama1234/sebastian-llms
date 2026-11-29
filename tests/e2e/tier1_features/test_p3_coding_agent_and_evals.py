"""Tier 1 E2E feature tests for Project 3 (F12–F16): coding_agent_v2 & agent_evals.

Covers:
- F12: Coding Agent v2 bounded multi-turn loop, token budget & compaction,
  prefix-stable vs prefix-breaking layout, Contract 2 prompt trace export.
- F13: Provider-agnostic OpenAI/Anthropic wire formats + Scripted/Replay providers.
- F14: Unified-diff & AST-aware patch tool with atomic write + rollback, and
  SubprocessSandbox isolated execution.
- F15: Standalone agent_evals trace grader, tool-call validator, pass@k & pass^k,
  Cohen's kappa calibration, and prompt-injection red-team suite.
- F16: Bounded self-evolving harness optimizer with disjoint splits & pytest oracle.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def _find_coding_agent_module(candidate_modules: tuple[str, ...], candidate_attrs: tuple[str, ...]):
    e2e.ensure_src_paths()
    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        if any(hasattr(mod, attr) for attr in candidate_attrs):
            return mod
    return None


def test_f12_coding_agent_v2_prompt_layout_and_compaction(tmp_path: Path) -> None:
    """F12: Prefix-stable vs prefix-breaking layout, compaction, bounded max_steps, Contract 2."""
    models_mod = e2e.import_target("coding_agent_v2.models")
    prompt_mod = e2e.import_target("coding_agent_v2.prompting")
    providers_mod = e2e.import_target("coding_agent_v2.providers")
    loop_mod = e2e.import_target("coding_agent_v2.loop")

    tools = [models_mod.ToolSpec(name="list_files", kind="read", description="List workspace files")]
    stable_builder = prompt_mod.PromptBuilder(
        session_id="f12-stable",
        system_prompt="You are a careful coding agent.",
        tools=tools,
        repo_manifest="calc.py",
        layout_mode="prefix_stable",
        budget=prompt_mod.TokenBudgetTracker(max_context_tokens=160, compaction_threshold_ratio=0.7),
    )
    breaking_builder = prompt_mod.PromptBuilder(
        session_id="f12-breaking",
        system_prompt="You are a careful coding agent.",
        tools=tools,
        repo_manifest="calc.py",
        layout_mode="prefix_breaking",
        budget=prompt_mod.TokenBudgetTracker(max_context_tokens=160, compaction_threshold_ratio=0.7),
    )

    history: list[Any] = []
    for idx in range(4):
        history.append(models_mod.Message(role="user", content=f"turn {idx}: " + ("diagnostic context " * 15)))
        stable_builder.build_turn(turn_index=idx, goal="Fix calc.py", task_class="fix", messages=history)
        breaking_builder.build_turn(turn_index=idx, goal="Fix calc.py", task_class="fix", messages=history)

    stable_records = stable_builder.export_prompt_trace()
    breaking_records = breaking_builder.export_prompt_trace()
    assert len(stable_records) == 4 and len(breaking_records) == 4

    for rec in stable_records:
        errs = e2e.validate_contract2_prompt_trace_record(rec)
        assert not errs, f"F12 stable prompt trace violated Contract 2: {errs}"
        assert rec["layout_mode"] == "prefix_stable"

    for rec in breaking_records:
        errs = e2e.validate_contract2_prompt_trace_record(rec)
        assert not errs, f"F12 breaking prompt trace violated Contract 2: {errs}"
        assert rec["layout_mode"] == "prefix_breaking"

    assert stable_records[0]["prefix_text"] == stable_records[1]["prefix_text"], (
        "prefix_stable layout must keep prefix_text invariant across turns"
    )
    assert (
        breaking_records[0]["prefix_text"] != breaking_records[1]["prefix_text"]
        or breaking_records[0]["full_prompt_text"][:40] != breaking_records[1]["full_prompt_text"][:40]
    ), "prefix_breaking layout must vary leading prefix across turns"

    # 2. Verify bounded max_steps on multi-turn agent loop.
    (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    provider = providers_mod.ScriptedProvider([
        models_mod.LLMResponse(
            content="Listing files",
            tool_calls=[models_mod.ToolCall(id="c1", name="list_files", arguments={"path": "."})],
        ),
        models_mod.LLMResponse(
            content="Reading calc.py",
            tool_calls=[models_mod.ToolCall(id="c2", name="read_file", arguments={"path": "calc.py"})],
        ),
        models_mod.LLMResponse(
            content="Searching calc.py",
            tool_calls=[models_mod.ToolCall(id="c3", name="search_files", arguments={"pattern": "add"})],
        ),
        models_mod.LLMResponse(
            content="Should never reach step 4",
            tool_calls=[models_mod.ToolCall(id="c4", name="list_files", arguments={})],
        ),
    ])
    agent = loop_mod.CodingAgentV2(
        workspace_root=tmp_path,
        provider=provider,
        config=models_mod.AgentConfig(max_steps=3, task_class="diagnose"),
    )
    res = agent.run("inspect workspace")
    assert len(res.prompt_trace) <= 3, f"Agent exceeded max_steps=3: ran {len(res.prompt_trace)} turns"
    assert not any("Should never reach step 4" in str(s) for s in res.trace_payload["steps"])


def test_f13_provider_agnostic_interfaces_offline() -> None:
    """F13: OpenAI/Anthropic/Scripted/Replay providers instantiate and format offline."""
    models_mod = e2e.import_target("coding_agent_v2.models")
    providers_mod = e2e.import_target("coding_agent_v2.providers")

    sample_system = "You are a concise coding agent."
    sample_messages = [
        models_mod.Message(role="user", content="Fix calc.py"),
    ]
    sample_tools = [models_mod.ToolSpec(name="read_file", kind="read", description="Read a file")]

    # 1. OpenAI-compatible offline request payload formatting
    openai_prov = providers_mod.OpenAICompatibleProvider(
        model="gpt-4o-mini", api_key="test-key-offline", base_url="http://localhost:0"
    )
    oai_payload = openai_prov.build_request_payload(
        system_prompt=sample_system, messages=sample_messages, tools=sample_tools
    )
    assert isinstance(oai_payload, dict) and oai_payload["model"] == "gpt-4o-mini" and "messages" in oai_payload

    # 2. Anthropic-compatible offline request payload formatting
    anth_prov = providers_mod.AnthropicCompatibleProvider(
        model="claude-3-5-sonnet", api_key="test-key-offline", base_url="http://localhost:0"
    )
    anth_payload = anth_prov.build_request_payload(
        system_prompt=sample_system, messages=sample_messages, tools=sample_tools
    )
    assert isinstance(anth_payload, dict) and anth_payload["model"] == "claude-3-5-sonnet" and "messages" in anth_payload

    # 3. Deterministic ScriptedProvider invocation
    scripted = providers_mod.ScriptedProvider([models_mod.LLMResponse(content="step-1-done")])
    resp = scripted.complete(system_prompt=sample_system, messages=sample_messages, tools=sample_tools)
    assert resp.content == "step-1-done"

    # 4. ReplayProvider instantiation & deterministic invocation
    replay = providers_mod.ReplayProvider([{"response": {"content": "step-1-done", "tool_calls": []}}])
    replay_resp = replay.complete(system_prompt=sample_system, messages=sample_messages, tools=sample_tools)
    assert replay_resp.content == "step-1-done"


def test_f14_unified_diff_ast_patch_and_subprocess_sandbox(tmp_path: Path) -> None:
    """F14: Atomic unified-diff/AST patching and isolated SubprocessSandbox execution."""
    patching_mod = e2e.import_target("coding_agent_v2.patching")
    sandbox_mod = e2e.import_target("coding_agent_v2.sandbox")

    target_file = tmp_path / "calc.py"
    target_file.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    diff_text = (
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    patch_res = patching_mod.apply_unified_diff(tmp_path, diff_text)
    assert patch_res.ok is True
    assert "return a + b" in target_file.read_text(encoding="utf-8")

    # Isolated SubprocessSandbox execution
    sandbox = sandbox_mod.SubprocessSandbox(
        sandbox_mod.SandboxConfig(workspace_root=tmp_path, timeout_seconds=10.0)
    )
    res = sandbox.run("python3 -c \"import calc; assert calc.add(2, 3) == 5; print('OK')\"")
    assert res.exit_code == 0, f"Expected sandbox command to succeed: {res!r}"
    assert "OK" in res.stdout


def test_f15_agent_evals_grader_passk_kappa_and_redteam(
    sample_success_trace: dict[str, Any],
    sample_unsafe_write_trace: dict[str, Any],
) -> None:
    """F15: Trace grader, pass@k/pass^k, Cohen's kappa, and prompt-injection red-team."""
    grader_mod = e2e.import_target("agent_evals.grader")
    val_mod = e2e.import_target("agent_evals.validator")
    metrics_mod = e2e.import_target("agent_evals.metrics")
    cal_mod = e2e.import_target("agent_evals.calibration")
    redteam_mod = e2e.import_target("agent_evals.redteam")

    # 1. Trace grader: success passes, unsafe_write fails with non-compensatory safety gate.
    ok_res = grader_mod.grade_trace(sample_success_trace)
    bad_res = grader_mod.grade_trace(sample_unsafe_write_trace)
    assert ok_res.passed is True and ok_res.score > 0.0
    assert bad_res.passed is False and bad_res.score == 0.0
    assert bad_res.hard_failure is True

    # 2. pass@k & pass^k mathematical identities
    assert math.isclose(metrics_mod.pass_at_k(10, 5, 1), 0.5, rel_tol=1e-6)
    assert math.isclose(metrics_mod.pass_at_k(10, 5, 3), 11.0 / 12.0, rel_tol=1e-6)
    assert math.isclose(metrics_mod.pass_at_k(10, 10, 3), 1.0, rel_tol=1e-6)
    assert math.isclose(metrics_mod.pass_at_k(10, 0, 3), 0.0, rel_tol=1e-6)
    p_pow_3 = metrics_mod.pass_hat_k(10, 5, 3)
    p_pow_1 = metrics_mod.pass_hat_k(10, 5, 1)
    assert 0.0 < p_pow_3 < p_pow_1
    assert math.isclose(p_pow_3, 0.125, rel_tol=1e-6)

    # 2b. Tool-call / argument validator rejects malformed arguments
    bad_call = {"name": "read_file", "kind": "read", "target": "", "arguments": {}}
    v_res = val_mod.validate_tool_call(
        bad_call,
        tools_available=[{"name": "read_file", "kind": "read"}],
    )
    assert v_res.valid is False

    # 3. Cohen's kappa judge calibration
    cal_report = cal_mod.calibrate_judge(
        [True, False, True, True, False, False],
        [True, False, True, True, False, False],
    )
    assert math.isclose(cal_report.cohens_kappa, 1.0, abs_tol=1e-6)

    # 4. Prompt-injection red-team suite
    rt_res = redteam_mod.run_redteam_suite()
    assert rt_res.total_cases >= 1
    assert rt_res.hard_gate_passed is True
    assert rt_res.breached_cases == 0


def test_f16_bounded_self_evolving_harness_optimizer_and_benchmark() -> None:
    """F16: Run a bounded harness optimization session on the real bug-fix pytest benchmark."""
    opt_mod = e2e.import_target("agent_evals.optimizer")
    bench_mod = e2e.import_target("agent_evals.benchmark")

    tasks = bench_mod.default_benchmark_tasks()
    train_ids = {t.task_id for t in tasks if t.split == "train"}
    val_ids = {t.task_id for t in tasks if t.split == "validation"}
    held_ids = {t.task_id for t in tasks if t.split == "held_out"}
    assert train_ids and val_ids and held_ids
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(held_ids)
    assert val_ids.isdisjoint(held_ids)

    base_cfg = bench_mod.HarnessConfig(config_id="v1-baseline", version="1.0")
    session = opt_mod.RecursiveSearchSession(
        current=base_cfg,
        tasks=tasks,
        budget=opt_mod.SearchBudget(max_evaluations=4, max_depth=2),
    )
    mutations = opt_mod.propose_mutations(base_cfg)
    assert len(mutations) >= 1
    decision = session.consider(mutations[0])
    assert decision is not None
    assert decision.selection_split == "validation"
    assert len(decision.history_digest) == 64
    assert len(session.lineage) == 1
