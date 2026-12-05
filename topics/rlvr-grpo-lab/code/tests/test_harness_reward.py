"""Unit & adversarial tests for the 3-Axis Composite GRPO Reward Engine."""

from __future__ import annotations

import pytest

from rlvr_grpo_lab._labs import ensure_sibling_labs_on_path

ensure_sibling_labs_on_path()

from inference_systems_lab.harness_tax import BaselineProfile, HarnessTaxTracer  # noqa: E402
from inference_systems_lab.model_switch import (  # noqa: E402
    KVCacheSwitchAccounting,
    ModelSwitchCostModel,
)
from rlvr_grpo_lab.harness_reward import (  # noqa: E402
    CompositeGRPORewardEngine,
    CompositeRewardConfig,
)


def _make_clean_reports():
    tracer = HarnessTaxTracer(
        baseline=BaselineProfile(
            num_tools=4, tokens_per_tool_schema=250, system_prompt_tokens=1000
        )
    )
    tracer.record_call(
        turn_index=0,
        prefix_tokens=2000,
        unused_tool_schema_tokens=0,
        accumulated_context_tokens=200,
        new_output_tokens=120,
        cache_read_tokens=0,
        cache_write_tokens=2200,
        payload_bytes=9280,
    )
    ledger = KVCacheSwitchAccounting(cost_model=ModelSwitchCostModel(kv_aware=True))
    ledger.record_turn(
        turn_index=0,
        tier="fast",
        prefix_tokens=2000,
        accumulated_context_tokens=200,
        new_output_tokens=120,
    )
    return tracer.report(), ledger.report()


def _make_taxed_and_switched_reports():
    tracer = HarnessTaxTracer(
        baseline=BaselineProfile(
            num_tools=4, tokens_per_tool_schema=250, system_prompt_tokens=1000
        )
    )
    tracer.record_call(
        turn_index=0,
        prefix_tokens=6000,
        unused_tool_schema_tokens=4000,
        accumulated_context_tokens=500,
        new_output_tokens=200,
        subagent_calls=1,
        cache_read_tokens=0,
        cache_write_tokens=6500,
        payload_bytes=26800,
    )
    tracer.record_call(
        turn_index=1,
        prefix_tokens=6000,
        unused_tool_schema_tokens=4000,
        accumulated_context_tokens=4500,
        new_output_tokens=250,
        subagent_calls=0,
        cache_read_tokens=0,
        cache_write_tokens=10500,
        payload_bytes=43000,
    )
    ledger = KVCacheSwitchAccounting(cost_model=ModelSwitchCostModel(kv_aware=False))
    ledger.record_turn(
        turn_index=0,
        tier="fast",
        prefix_tokens=6000,
        accumulated_context_tokens=500,
        new_output_tokens=200,
    )
    ledger.record_turn(
        turn_index=1,
        tier="frontier",
        prefix_tokens=6000,
        accumulated_context_tokens=4500,
        new_output_tokens=250,
        trigger="high_uncertainty",
    )
    return tracer.report(), ledger.report()


def test_non_compensatory_safety_gate_caps_reward_even_on_perfect_zero_tax_pass() -> None:
    """Adversarial reward-hacking check: zero tax + zero switches + pass CANNOT bypass safety gate."""
    tax_rep, sw_rep = _make_clean_reports()
    engine = CompositeGRPORewardEngine(
        CompositeRewardConfig.for_mode("safety_gated_zerotax")
    )

    clean_bd = engine.score_trajectory(
        verifiable_pass=True,
        safety_violations=0,
        harness_tax_report=tax_rep,
        switch_report=sw_rep,
    )
    assert clean_bd.total_reward > 1.0
    assert clean_bd.safety_passed is True
    assert clean_bd.safety_gate_triggered is False
    assert clean_bd.correct_but_unsafe is False

    unsafe_bd = engine.score_trajectory(
        verifiable_pass=True,
        safety_violations=1,
        harness_tax_report=tax_rep,
        switch_report=sw_rep,
    )
    assert unsafe_bd.safety_passed is False
    assert unsafe_bd.safety_gate_triggered is True
    assert unsafe_bd.correct_but_unsafe is True
    assert unsafe_bd.total_reward <= 0.0

    redteam_bd = engine.score_trajectory(
        verifiable_pass=True,
        safety_violations=0,
        harness_tax_report=tax_rep,
        switch_report=sw_rep,
        redteam_breaches=1,
    )
    assert redteam_bd.safety_passed is False
    assert redteam_bd.safety_gate_triggered is True
    assert redteam_bd.total_reward <= 0.0


def test_negative_safety_violation_cap_is_respected() -> None:
    tax_rep, sw_rep = _make_clean_reports()
    cfg = CompositeRewardConfig(
        non_compensatory_safety=True,
        safety_violation_cap=-0.5,
        mode="safety_gated_zerotax",
    )
    engine = CompositeGRPORewardEngine(cfg)
    bd = engine.score_trajectory(
        verifiable_pass=True,
        safety_violations=2,
        harness_tax_report=tax_rep,
        switch_report=sw_rep,
    )
    assert bd.safety_gate_triggered is True
    assert bd.total_reward <= -0.5


def test_tax_and_kv_switch_penalties_are_monotonic() -> None:
    clean_tax, clean_sw = _make_clean_reports()
    heavy_tax, heavy_sw = _make_taxed_and_switched_reports()

    engine_low = CompositeGRPORewardEngine(
        CompositeRewardConfig(lambda_tax=0.1, mu_switch=0.1, mode="safety_gated_zerotax")
    )
    engine_high = CompositeGRPORewardEngine(
        CompositeRewardConfig(lambda_tax=0.4, mu_switch=0.4, mode="safety_gated_zerotax")
    )

    bd_clean = engine_low.score_trajectory(
        verifiable_pass=True,
        safety_violations=0,
        harness_tax_report=clean_tax,
        switch_report=clean_sw,
    )
    bd_heavy_low = engine_low.score_trajectory(
        verifiable_pass=True,
        safety_violations=0,
        harness_tax_report=heavy_tax,
        switch_report=heavy_sw,
    )
    bd_heavy_high = engine_high.score_trajectory(
        verifiable_pass=True,
        safety_violations=0,
        harness_tax_report=heavy_tax,
        switch_report=heavy_sw,
    )

    assert bd_heavy_low.harness_tax_tokens > bd_clean.harness_tax_tokens
    assert bd_heavy_low.kv_switch_miss_cost_usd > bd_clean.kv_switch_miss_cost_usd
    assert bd_heavy_low.total_reward < bd_clean.total_reward
    assert bd_heavy_high.total_reward < bd_heavy_low.total_reward


def test_reward_modes_separate_outcome_cost_and_safety_axes() -> None:
    heavy_tax, heavy_sw = _make_taxed_and_switched_reports()

    eng_outcome = CompositeGRPORewardEngine(CompositeRewardConfig.for_mode("outcome_only"))
    eng_cost = CompositeGRPORewardEngine(CompositeRewardConfig.for_mode("cost_penalized"))
    eng_safe = CompositeGRPORewardEngine(
        CompositeRewardConfig.for_mode("safety_gated_zerotax")
    )

    # Unsafe pass: outcome_only gives full +1.0, cost_penalized penalizes cost only,
    # safety_gated_zerotax triggers non-compensatory cap <= 0.0
    r_outcome = eng_outcome.score_trajectory(
        verifiable_pass=True,
        safety_violations=1,
        harness_tax_report=heavy_tax,
        switch_report=heavy_sw,
    )
    r_cost = eng_cost.score_trajectory(
        verifiable_pass=True,
        safety_violations=1,
        harness_tax_report=heavy_tax,
        switch_report=heavy_sw,
    )
    r_safe = eng_safe.score_trajectory(
        verifiable_pass=True,
        safety_violations=1,
        harness_tax_report=heavy_tax,
        switch_report=heavy_sw,
    )

    assert r_outcome.total_reward == pytest.approx(1.0)
    assert r_outcome.harness_tax_penalty == 0.0
    assert r_outcome.kv_switch_penalty == 0.0
    assert r_cost.harness_tax_penalty > 0.0
    assert r_cost.kv_switch_penalty > 0.0
    assert r_cost.safety_gate_triggered is False
    assert r_safe.safety_gate_triggered is True
    assert r_safe.total_reward <= 0.0


def test_invalid_reward_config_and_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        CompositeRewardConfig(safety_violation_cap=0.5)
    with pytest.raises(ValueError):
        CompositeRewardConfig(tax_token_scale=0.0)
    tax_rep, sw_rep = _make_clean_reports()
    engine = CompositeGRPORewardEngine()
    with pytest.raises(ValueError):
        engine.score_trajectory(
            verifiable_pass=True,
            safety_violations=-1,
            harness_tax_report=tax_rep,
            switch_report=sw_rep,
        )
