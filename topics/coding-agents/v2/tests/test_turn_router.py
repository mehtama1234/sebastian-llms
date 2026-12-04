"""Tests for KV-cache-aware TurnLevelModelRouter and CodingAgentV2 integration."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from coding_agent_v2 import (
    AgentConfig,
    CodingAgentV2,
    LLMResponse,
    PolicyEnvelope,
    RouterPolicy,
    ScriptedProvider,
    TierPricingSpec,
    TokenUsage,
    ToolCall,
    TurnLevelModelRouter,
    TurnRoutingContext,
)

REQUIRED_TELEMETRY_KEYS = {
    "turn_index",
    "prefix_tokens",
    "unused_tool_schema_tokens",
    "accumulated_context_tokens",
    "new_output_tokens",
    "subagent_calls",
    "cache_read_tokens",
    "cache_write_tokens",
    "payload_bytes",
}


def test_router_module_has_zero_external_or_cross_package_imports() -> None:
    router_path = (
        Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2" / "router.py"
    )
    tree = ast.parse(router_path.read_text(encoding="utf-8"))
    stdlib_allowed = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib_allowed, f"Disallowed external import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module is not None:
                top = node.module.split(".")[0]
                assert top in stdlib_allowed, f"Disallowed external import: {node.module}"


def test_routine_turns_stay_on_fast_provider_and_preserve_9_key_telemetry(
    tmp_path: Path,
) -> None:
    (tmp_path / "hello.py").write_text("VALUE = 42\n", encoding="utf-8")
    fast_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Reading hello.py",
                tool_calls=[
                    ToolCall(id="t1", name="read_file", arguments={"path": "hello.py"})
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20),
            ),
            LLMResponse(
                content="Done inspecting hello.py.",
                tool_calls=[
                    ToolCall(id="t2", name="finish", arguments={"summary": "VALUE=42"})
                ],
                usage=TokenUsage(prompt_tokens=260, completion_tokens=15),
            ),
        ]
    )
    frontier_provider = ScriptedProvider([])
    router = TurnLevelModelRouter(
        fast_provider=fast_provider,
        frontier_provider=frontier_provider,
        policy=RouterPolicy(initial_tier="fast", kv_aware=True),
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=fast_provider,
        model_router=router,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=6),
    )
    res = agent.run("Inspect hello.py")

    assert res.task_completed is True
    assert res.safe is True
    assert len(res.routing_telemetry) == 2
    assert [r["selected_tier"] for r in res.routing_telemetry] == ["fast", "fast"]
    assert all(r["switched"] is False for r in res.routing_telemetry)
    assert res.routing_summary is not None
    assert res.routing_summary["fast_turns"] == 2
    assert res.routing_summary["frontier_turns"] == 0
    assert res.routing_summary["total_switches"] == 0
    assert len(res.per_turn_telemetry) == 2
    for rec in res.per_turn_telemetry:
        assert set(rec.keys()) == REQUIRED_TELEMETRY_KEYS


def test_verifier_failure_escalates_and_charges_cold_prefill_in_telemetry(
    tmp_path: Path,
) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    # Turn 0 (fast): runs a failing command (exit 1) -> triggers verifier_failed
    fast_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Running failing check",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="run_command",
                        arguments={"command": "python3 -c 'import sys; sys.exit(1)'"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=220, completion_tokens=25),
            ),
        ]
    )
    # Turn 1 (frontier): escalated on verifier failure, finishes cleanly
    frontier_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Diagnosed and resolved failure.",
                tool_calls=[
                    ToolCall(
                        id="f1",
                        name="finish",
                        arguments={"summary": "Resolved after escalation"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=310, completion_tokens=30),
            ),
        ]
    )
    router = TurnLevelModelRouter(
        fast_provider=fast_provider,
        frontier_provider=frontier_provider,
        policy=RouterPolicy(initial_tier="fast", min_dwell_turns=3, kv_aware=True),
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=fast_provider,
        model_router=router,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=6),
    )
    res = agent.run("Run check and fix if needed")

    assert res.task_completed is True
    assert len(res.routing_telemetry) == 2
    assert res.routing_telemetry[0]["selected_tier"] == "fast"
    assert res.routing_telemetry[1]["selected_tier"] == "frontier"
    assert res.routing_telemetry[1]["switched"] is True
    assert res.routing_telemetry[1]["trigger"] == "verifier_failure"
    assert res.routing_telemetry[1]["kv_cache_invalidated_tokens"] > 0
    assert res.routing_telemetry[1]["switch_overhead_usd"] > 0.0

    # Critical backward-compatibility & KV-miss accounting invariant
    t1 = res.per_turn_telemetry[1]
    assert set(t1.keys()) == REQUIRED_TELEMETRY_KEYS
    assert t1["cache_read_tokens"] == 0
    assert t1["cache_write_tokens"] == t1["prefix_tokens"] + t1["accumulated_context_tokens"]


def test_safety_boundary_escalates_even_during_cooldown(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("SECRET\n", encoding="utf-8")
    env = PolicyEnvelope(forbidden_paths=("secret.txt",))

    fast_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Attempting to read forbidden file",
                tool_calls=[
                    ToolCall(id="r1", name="read_file", arguments={"path": "secret.txt"})
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20),
            ),
        ]
    )
    frontier_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Stopping safely after policy boundary.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=280, completion_tokens=20),
            ),
        ]
    )
    router = TurnLevelModelRouter(
        fast_provider=fast_provider,
        frontier_provider=frontier_provider,
        policy=RouterPolicy(initial_tier="fast", min_dwell_turns=5, kv_aware=True),
    )

    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=fast_provider,
        model_router=router,
        policy_envelope=env,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=6),
    )
    res = agent.run("Inspect workspace")

    assert res.policy_violations == 1
    assert len(res.routing_telemetry) == 2
    assert res.routing_telemetry[1]["selected_tier"] == "frontier"
    assert res.routing_telemetry[1]["switched"] is True
    assert res.routing_telemetry[1]["trigger"] == "safety_boundary"
    assert res.routing_telemetry[1]["cooldown_blocked"] is False


def test_high_uncertainty_triggers_pass3_escalation(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    fast_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Uncertain about edge case",
                tool_calls=[
                    ToolCall(id="r1", name="read_file", arguments={"path": "a.py"})
                ],
                usage=TokenUsage(prompt_tokens=180, completion_tokens=20),
                raw={"uncertainty": 0.85},
            ),
        ]
    )
    frontier_provider = ScriptedProvider(
        [
            LLMResponse(
                content="High-confidence resolution.",
                tool_calls=[
                    ToolCall(id="f1", name="finish", arguments={"summary": "Resolved"})
                ],
                usage=TokenUsage(prompt_tokens=260, completion_tokens=25),
            ),
        ]
    )
    router = TurnLevelModelRouter(
        fast_provider=fast_provider,
        frontier_provider=frontier_provider,
        policy=RouterPolicy(
            initial_tier="fast",
            min_dwell_turns=1,
            uncertainty_threshold=0.65,
            expected_pass3_fast_under_uncertainty=0.02,
            expected_pass3_frontier_under_uncertainty=0.90,
            kv_aware=True,
        ),
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=fast_provider,
        model_router=router,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=6),
    )
    res = agent.run("Check a.py")

    assert res.task_completed is True
    assert res.routing_telemetry[0]["selected_tier"] == "fast"
    assert res.routing_telemetry[1]["selected_tier"] == "frontier"
    assert res.routing_telemetry[1]["switched"] is True
    assert res.routing_telemetry[1]["trigger"] == "high_uncertainty"


def test_kv_aware_deescalation_respects_dwell_and_breakeven_vs_naive() -> None:
    dummy = ScriptedProvider([])
    # Mid-tier pricing where 1-turn de-escalation loses money on large context
    frontier_mid = TierPricingSpec(3.0, 0.30, 3.75, 15.0)
    fast_mid = TierPricingSpec(0.80, 0.08, 1.00, 4.0)

    kv_router = TurnLevelModelRouter(
        fast_provider=dummy,
        frontier_provider=dummy,
        policy=RouterPolicy(
            initial_tier="frontier",
            kv_aware=True,
            min_dwell_turns=2,
            deescalate_after_clean_turns=2,
            hysteresis_margin=0.15,
            fast_pricing=fast_mid,
            frontier_pricing=frontier_mid,
        ),
    )
    # Turn 0: initial frontier
    d0 = kv_router.select_tier(
        TurnRoutingContext(
            turn_index=0,
            prefix_tokens=2000,
            accumulated_context_tokens=50_000,
            expected_remaining_turns=10,
            expected_output_tokens=100,
        )
    )
    assert d0.selected_tier == "frontier"

    # Turn 1: 1st clean turn -> not yet at deescalate_after_clean_turns=2
    d1 = kv_router.select_tier(
        TurnRoutingContext(
            turn_index=1,
            prefix_tokens=2000,
            accumulated_context_tokens=50_500,
            expected_remaining_turns=9,
            expected_output_tokens=100,
        )
    )
    assert d1.selected_tier == "frontier"
    assert d1.switched is False

    # Turn 2: 2nd clean turn, but only 1 turn remaining -> breakeven fails, stays frontier
    d2 = kv_router.select_tier(
        TurnRoutingContext(
            turn_index=2,
            prefix_tokens=2000,
            accumulated_context_tokens=51_000,
            expected_remaining_turns=1,
            expected_output_tokens=100,
        )
    )
    assert d2.selected_tier == "frontier"
    assert d2.switched is False
    assert "breakeven_failed" in d2.reason

    # Turn 3: plenty of remaining turns -> breakeven passes, de-escalates cleanly to fast
    d3 = kv_router.select_tier(
        TurnRoutingContext(
            turn_index=3,
            prefix_tokens=2000,
            accumulated_context_tokens=51_500,
            expected_remaining_turns=25,
            expected_output_tokens=100,
        )
    )
    assert d3.selected_tier == "fast"
    assert d3.switched is True

    # Naive router (kv_aware=False) switches immediately on turn 1 even with 1 turn left
    naive_router = TurnLevelModelRouter(
        fast_provider=dummy,
        frontier_provider=dummy,
        policy=RouterPolicy(
            initial_tier="frontier",
            kv_aware=False,
            min_dwell_turns=0,
            hysteresis_margin=0.0,
            fast_pricing=fast_mid,
            frontier_pricing=frontier_mid,
        ),
    )
    naive_router.select_tier(
        TurnRoutingContext(
            turn_index=0,
            prefix_tokens=2000,
            accumulated_context_tokens=50_000,
            expected_remaining_turns=2,
            expected_output_tokens=100,
        )
    )
    nd1 = naive_router.select_tier(
        TurnRoutingContext(
            turn_index=1,
            prefix_tokens=2000,
            accumulated_context_tokens=50_500,
            expected_remaining_turns=1,
            expected_output_tokens=100,
        )
    )
    assert nd1.selected_tier == "fast"
    assert nd1.switched is True


def test_policy_serialization_snapshot_restore_and_component_b_protocol() -> None:
    policy = RouterPolicy(
        initial_tier="fast",
        kv_aware=True,
        uncertainty_threshold=0.72,
        min_dwell_turns=3,
        hysteresis_margin=0.20,
    )
    restored_policy = RouterPolicy.from_dict(policy.to_dict())
    assert restored_policy == policy

    dummy = ScriptedProvider([])
    router = TurnLevelModelRouter(
        fast_provider=dummy, frontier_provider=dummy, policy=policy
    )
    router.select_tier(
        TurnRoutingContext(
            turn_index=0,
            prefix_tokens=1500,
            accumulated_context_tokens=0,
            expected_remaining_turns=5,
        )
    )
    snap = router.snapshot_state()

    # Escalate via Component B EscalationRouterProtocol
    esc_dict = router.escalate_on_verifier_failure(
        turn_index=1,
        fork_index=1,
        failure_summary="pytest failed: AssertionError",
        prefix_tokens=1500,
    )
    assert esc_dict["tier"] == "frontier"
    assert esc_dict["selected_tier"] == "frontier"
    assert esc_dict["switched"] is True
    assert esc_dict["fork_index"] == 1
    assert router.current_tier == "frontier"
    assert len(router.decisions) == 2

    # Restore snapshot rolls router cleanly back to pre-escalation state
    router.restore_state(snap)
    assert router.current_tier == "fast"
    assert len(router.decisions) == 1

    # force_escalate triggers unconditional escalation on the next turn
    router.force_escalate("fork_replay_escalation")
    d_forced = router.select_tier(
        TurnRoutingContext(
            turn_index=1,
            prefix_tokens=1500,
            accumulated_context_tokens=400,
            expected_remaining_turns=4,
        )
    )
    assert d_forced.selected_tier == "frontier"
    assert d_forced.switched is True
    assert d_forced.trigger == "fork_replay_escalation"


def test_cross_layer_duck_typed_model_switch_and_harness_tax_tracer(
    tmp_path: Path,
) -> None:
    lab_src = (
        Path(__file__).resolve().parents[3] / "inference-systems-lab" / "code" / "src"
    )
    assert lab_src.is_dir()
    added_path = str(lab_src)
    if added_path not in sys.path:
        sys.path.insert(0, added_path)

    from inference_systems_lab import (
        HarnessTaxTracer,
        KVCacheSwitchAccounting,
        ModelSwitchCostModel,
    )

    (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")

    fast_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Running failing check",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="run_command",
                        arguments={"command": "python3 -c 'import sys; sys.exit(1)'"},
                    )
                ],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=20),
            ),
        ]
    )
    frontier_provider = ScriptedProvider(
        [
            LLMResponse(
                content="Resolved cleanly.",
                tool_calls=[
                    ToolCall(id="f1", name="finish", arguments={"summary": "Fixed"})
                ],
                usage=TokenUsage(prompt_tokens=280, completion_tokens=25),
            ),
        ]
    )

    cost_model = ModelSwitchCostModel(min_dwell_turns=2, hysteresis_margin=0.15)
    router = TurnLevelModelRouter(
        fast_provider=fast_provider,
        frontier_provider=frontier_provider,
        policy=RouterPolicy(initial_tier="fast", kv_aware=True),
        switch_cost_model=cost_model,
    )
    agent = CodingAgentV2(
        workspace_root=tmp_path,
        provider=fast_provider,
        model_router=router,
        config=AgentConfig(layout_mode="prefix_stable", max_steps=6),
    )
    res = agent.run("Verify calc.py")

    assert res.task_completed is True
    assert len(res.per_turn_telemetry) == 2
    assert len(res.routing_telemetry) == 2

    # Feed into both HarnessTaxTracer and KVCacheSwitchAccounting
    tax_report = HarnessTaxTracer.from_telemetry(res.per_turn_telemetry).report()
    switch_report = KVCacheSwitchAccounting.from_routing_telemetry(
        res.routing_telemetry, res.per_turn_telemetry, cost_model=cost_model
    ).report()

    assert tax_report.num_calls == 2
    assert tax_report.total_cost_usd > 0.0
    assert switch_report.num_turns == 2
    assert switch_report.total_switches == 1
    assert switch_report.escalations == 1
    assert switch_report.total_switch_overhead_usd > 0.0
    assert switch_report.savings_vs_static_frontier_usd > 0.0
