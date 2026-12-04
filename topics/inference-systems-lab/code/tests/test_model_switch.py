"""Tests for KV-cache-aware model-tier switch cost physics and session accounting."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from inference_systems_lab import (
    FAST_TIER_PRICING,
    FRONTIER_TIER_PRICING,
    KVCacheSwitchAccounting,
    ModelSwitchCostModel,
    ModelTierProfile,
    PricingModel,
)
from inference_systems_lab.cli import main as cli_main


def test_cold_prefill_cost_identity_and_positive_switch_overhead() -> None:
    model = ModelSwitchCostModel()
    est_up = model.estimate_switch_cost(
        from_tier="fast",
        to_tier="frontier",
        prefix_tokens=4000,
        accumulated_context_tokens=6000,
        expected_remaining_turns=5,
        target_warm_prefix_tokens=0,
    )
    assert est_up.prompt_tokens == 10_000
    assert est_up.kv_cache_invalidated_tokens == 10_000
    expected_cold_up = 10_000 * FRONTIER_TIER_PRICING.cache_write_cost_per_million / 1_000_000.0
    expected_overhead_up = (
        10_000
        * (
            FRONTIER_TIER_PRICING.cache_write_cost_per_million
            - FRONTIER_TIER_PRICING.cache_read_cost_per_million
        )
        / 1_000_000.0
    )
    assert math.isclose(est_up.cold_prefill_cost_usd, expected_cold_up, rel_tol=1e-12)
    assert math.isclose(est_up.switch_overhead_usd, expected_overhead_up, rel_tol=1e-12)
    assert est_up.switch_overhead_usd > 0.0
    assert est_up.net_savings_usd < 0.0
    assert est_up.breakeven_turns is None

    # Same-tier switch has zero invalidation and zero overhead
    est_same = model.estimate_switch_cost(
        from_tier="fast",
        to_tier="fast",
        prefix_tokens=4000,
        accumulated_context_tokens=6000,
        expected_remaining_turns=5,
    )
    assert est_same.kv_cache_invalidated_tokens == 0
    assert est_same.cold_prefill_cost_usd == 0.0
    assert est_same.switch_overhead_usd == 0.0
    assert est_same.net_savings_usd == 0.0
    assert est_same.breakeven_turns is None

    # Partial warm prefix on target reduces invalidated tokens and overhead proportionally
    est_partial = model.estimate_switch_cost(
        from_tier="frontier",
        to_tier="fast",
        prefix_tokens=4000,
        accumulated_context_tokens=6000,
        expected_remaining_turns=5,
        target_warm_prefix_tokens=4000,
    )
    assert est_partial.kv_cache_invalidated_tokens == 6000
    expected_overhead_down = (
        6000
        * (
            FAST_TIER_PRICING.cache_write_cost_per_million
            - FAST_TIER_PRICING.cache_read_cost_per_million
        )
        / 1_000_000.0
    )
    assert math.isclose(est_partial.switch_overhead_usd, expected_overhead_down, rel_tol=1e-12)
    assert est_partial.switch_overhead_usd > 0.0


def test_breakeven_turns_monotonic_with_context_growth() -> None:
    # Mid-tier vs. fast-tier pricing where fast cold cache-write ($1.00/M) exceeds
    # frontier warm cache-read ($0.30/M), so single-turn de-escalation loses money
    # and breakeven horizon increases monotonically as accumulated context grows.
    frontier_mid = PricingModel(
        uncached_input_cost_per_million=3.0,
        cache_read_cost_per_million=0.30,
        cache_write_cost_per_million=3.75,
        output_cost_per_million=15.0,
    )
    fast_mid = PricingModel(
        uncached_input_cost_per_million=0.80,
        cache_read_cost_per_million=0.08,
        cache_write_cost_per_million=1.00,
        output_cost_per_million=4.0,
    )
    model = ModelSwitchCostModel(
        fast_pricing=fast_mid,
        frontier_pricing=frontier_mid,
        default_tokens_per_turn=500,
        default_output_tokens_per_turn=100,
    )

    breakevens: list[int] = []
    for ctx in (2_000, 10_000, 30_000, 80_000):
        est = model.estimate_switch_cost(
            from_tier="frontier",
            to_tier="fast",
            prefix_tokens=2_000,
            accumulated_context_tokens=ctx,
            expected_remaining_turns=10,
        )
        assert est.breakeven_turns is not None
        breakevens.append(est.breakeven_turns)

    # Breakeven turns must be non-decreasing and strictly grow from small to large context
    assert breakevens == sorted(breakevens)
    assert breakevens[-1] > breakevens[0]

    # When expected_remaining_turns < breakeven_turns, de-escalation loses money
    large_est = model.estimate_switch_cost(
        from_tier="frontier",
        to_tier="fast",
        prefix_tokens=2_000,
        accumulated_context_tokens=80_000,
        expected_remaining_turns=1,
    )
    assert large_est.net_savings_usd < 0.0
    dec = model.evaluate_switch(
        current_tier="frontier",
        proposed_tier="fast",
        prefix_tokens=2_000,
        accumulated_context_tokens=80_000,
        expected_remaining_turns=1,
        turns_on_current_tier=5,
        trigger="clean_deescalation",
    )
    assert dec.should_switch is False
    assert dec.breakeven_passed is False
    assert dec.effective_tier == "frontier"


def test_cooldown_blocks_oscillation_and_safety_override_bypasses_cooldown() -> None:
    model = ModelSwitchCostModel(min_dwell_turns=3, hysteresis_margin=0.15)

    # Routine de-escalation blocked while dwell < min_dwell_turns
    blocked = model.evaluate_switch(
        current_tier="frontier",
        proposed_tier="fast",
        prefix_tokens=4000,
        accumulated_context_tokens=2000,
        expected_remaining_turns=8,
        turns_on_current_tier=1,
        trigger="clean_deescalation",
    )
    assert blocked.should_switch is False
    assert blocked.cooldown_blocked is True
    assert blocked.effective_tier == "frontier"

    # Once dwell >= min_dwell_turns and horizon savings beat hysteresis margin, switch passes
    allowed = model.evaluate_switch(
        current_tier="frontier",
        proposed_tier="fast",
        prefix_tokens=4000,
        accumulated_context_tokens=2000,
        expected_remaining_turns=8,
        turns_on_current_tier=3,
        trigger="clean_deescalation",
    )
    assert allowed.should_switch is True
    assert allowed.cooldown_blocked is False
    assert allowed.breakeven_passed is True
    assert allowed.effective_tier == "fast"

    # Safety override bypasses cooldown even at turns_on_current_tier == 0
    override = model.evaluate_switch(
        current_tier="fast",
        proposed_tier="frontier",
        prefix_tokens=4000,
        accumulated_context_tokens=2000,
        expected_remaining_turns=2,
        turns_on_current_tier=0,
        trigger="policy_violation",
        safety_override=True,
    )
    assert override.should_switch is True
    assert override.safety_override is True
    assert override.cooldown_blocked is False
    assert override.effective_tier == "frontier"


def test_pass3_escalation_economics() -> None:
    model = ModelSwitchCostModel(min_dwell_turns=1)

    # Huge Pass^3 collapse on fast (0.02 -> 0.90) makes frontier cheaper per Pass^3_safe
    justified = model.evaluate_switch(
        current_tier="fast",
        proposed_tier="frontier",
        prefix_tokens=2000,
        accumulated_context_tokens=1000,
        expected_remaining_turns=4,
        turns_on_current_tier=2,
        trigger="high_uncertainty",
        expected_pass3_fast=0.02,
        expected_pass3_frontier=0.90,
    )
    assert justified.should_switch is True
    assert justified.breakeven_passed is True
    assert justified.effective_tier == "frontier"

    # Tiny Pass^3 lift (0.80 -> 0.85) cannot justify frontier + cold-prefill cost
    rejected = model.evaluate_switch(
        current_tier="fast",
        proposed_tier="frontier",
        prefix_tokens=2000,
        accumulated_context_tokens=1000,
        expected_remaining_turns=4,
        turns_on_current_tier=2,
        trigger="mild_uncertainty",
        expected_pass3_fast=0.80,
        expected_pass3_frontier=0.85,
    )
    assert rejected.should_switch is False
    assert rejected.breakeven_passed is False
    assert rejected.effective_tier == "fast"


def test_naive_router_oscillation_loses_money_vs_kv_aware() -> None:
    # Under large context and short remaining horizon, naive switching pays cold-prefill
    # write surcharge repeatedly and costs strictly more than KV-aware routing.
    frontier_mid = PricingModel(
        uncached_input_cost_per_million=3.0,
        cache_read_cost_per_million=0.30,
        cache_write_cost_per_million=3.75,
        output_cost_per_million=15.0,
    )
    fast_mid = PricingModel(
        uncached_input_cost_per_million=0.80,
        cache_read_cost_per_million=0.08,
        cache_write_cost_per_million=1.00,
        output_cost_per_million=4.0,
    )
    kv_model = ModelSwitchCostModel(
        fast_pricing=fast_mid,
        frontier_pricing=frontier_mid,
        min_dwell_turns=2,
        hysteresis_margin=0.15,
        kv_aware=True,
    )
    naive_model = ModelSwitchCostModel(
        fast_pricing=fast_mid,
        frontier_pricing=frontier_mid,
        min_dwell_turns=0,
        hysteresis_margin=0.0,
        kv_aware=False,
    )

    def _run_oscillating_tail(model: ModelSwitchCostModel) -> float:
        ledger = KVCacheSwitchAccounting(cost_model=model)
        # Start on frontier after an escalation with large 60K context and 3 turns left
        current: str = "frontier"
        dwell = 1
        ctx = 60_000
        # Turn 0: on frontier
        ledger.record_turn(
            turn_index=0,
            tier="frontier",
            prefix_tokens=4000,
            accumulated_context_tokens=ctx,
            new_output_tokens=100,
        )
        # Turn 1: clean turn -> proposes de-escalation to fast with only 2 turns left
        dec1 = model.evaluate_switch(
            current_tier=current,  # type: ignore[arg-type]
            proposed_tier="fast",
            prefix_tokens=4000,
            accumulated_context_tokens=ctx + 500,
            expected_remaining_turns=2,
            turns_on_current_tier=dwell,
            trigger="clean_turn",
        )
        current = dec1.effective_tier
        ledger.record_turn(
            turn_index=1,
            tier=current,  # type: ignore[arg-type]
            prefix_tokens=4000,
            accumulated_context_tokens=ctx + 500,
            new_output_tokens=100,
        )
        # Turn 2: safety trigger escalates back to frontier
        dec2 = model.evaluate_switch(
            current_tier=current,  # type: ignore[arg-type]
            proposed_tier="frontier",
            prefix_tokens=4000,
            accumulated_context_tokens=ctx + 1000,
            expected_remaining_turns=1,
            turns_on_current_tier=1,
            trigger="verifier_failure",
            safety_override=True,
        )
        current = dec2.effective_tier
        ledger.record_turn(
            turn_index=2,
            tier=current,  # type: ignore[arg-type]
            prefix_tokens=4000,
            accumulated_context_tokens=ctx + 1000,
            new_output_tokens=100,
        )
        return ledger.report().total_cost_usd

    kv_cost = _run_oscillating_tail(kv_model)
    naive_cost = _run_oscillating_tail(naive_model)
    assert kv_cost < naive_cost


def test_kv_cache_switch_accounting_and_from_routing_telemetry() -> None:
    model = ModelSwitchCostModel()
    routing_telemetry = [
        {"turn_index": 0, "selected_tier": "fast", "trigger": "initial"},
        {"turn_index": 1, "selected_tier": "fast", "trigger": "routine"},
        {"turn_index": 2, "selected_tier": "frontier", "trigger": "verifier_failure"},
        {"turn_index": 3, "selected_tier": "frontier", "trigger": "cooldown_hold"},
        {"turn_index": 4, "selected_tier": "fast", "trigger": "clean_deescalation"},
    ]
    per_turn_telemetry = [
        {
            "turn_index": 0,
            "prefix_tokens": 2000,
            "accumulated_context_tokens": 0,
            "new_output_tokens": 200,
            "cache_read_tokens": 0,
            "cache_write_tokens": 2000,
        },
        {
            "turn_index": 1,
            "prefix_tokens": 2000,
            "accumulated_context_tokens": 600,
            "new_output_tokens": 200,
            "cache_read_tokens": 2000,
            "cache_write_tokens": 0,
        },
        {
            "turn_index": 2,
            "prefix_tokens": 2000,
            "accumulated_context_tokens": 1200,
            "new_output_tokens": 300,
            "cache_read_tokens": 0,
            "cache_write_tokens": 3200,
        },
        {
            "turn_index": 3,
            "prefix_tokens": 2000,
            "accumulated_context_tokens": 1800,
            "new_output_tokens": 250,
            "cache_read_tokens": 2000,
            "cache_write_tokens": 0,
        },
        {
            "turn_index": 4,
            "prefix_tokens": 2000,
            "accumulated_context_tokens": 2400,
            "new_output_tokens": 200,
            "cache_read_tokens": 0,
            "cache_write_tokens": 4400,
        },
    ]

    ledger = KVCacheSwitchAccounting.from_routing_telemetry(
        routing_telemetry, per_turn_telemetry, cost_model=model
    )
    report = ledger.report()
    assert report.num_turns == 5
    assert report.total_switches == 2
    assert report.escalations == 1
    assert report.deescalations == 1
    assert report.fast_turns == 3
    assert report.frontier_turns == 2
    assert math.isclose(report.fast_turn_share, 0.6, rel_tol=1e-12)
    assert report.kv_cache_invalidated_tokens_total == 3200 + 4400
    assert report.total_switch_overhead_usd > 0.0
    assert report.static_fast_equivalent_cost_usd < report.total_cost_usd
    assert report.total_cost_usd < report.static_frontier_equivalent_cost_usd
    assert report.savings_vs_static_frontier_usd > 0.0
    assert report.savings_vs_static_frontier_pct > 0.0
    assert len(report.to_dict()["per_turn_records"]) == 5


def test_validation_and_profile_serialization() -> None:
    profile = ModelTierProfile(
        tier="fast",
        model_name="haiku-class",
        pricing=FAST_TIER_PRICING,
        base_turn_success_prob=0.82,
        cache_ttl_turns=12,
    )
    d = profile.to_dict()
    assert d["tier"] == "fast"
    assert d["model_name"] == "haiku-class"

    with pytest.raises(ValueError):
        ModelTierProfile(tier="unknown", model_name="x", pricing=FAST_TIER_PRICING)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        ModelTierProfile(
            tier="fast",
            model_name="x",
            pricing=FAST_TIER_PRICING,
            base_turn_success_prob=1.5,
        )

    with pytest.raises(ValueError):
        KVCacheSwitchAccounting.from_routing_telemetry([{"selected_tier": "fast"}], [])


def test_cli_model_switch_subcommand(tmp_path: Path) -> None:
    json_out = tmp_path / "model_switch.json"
    md_out = tmp_path / "model_switch.md"
    rc = cli_main(
        [
            "model-switch",
            "--turns",
            "10",
            "--prefix-tokens",
            "3000",
            "--escalate-turn",
            "3",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert "kv_aware" in payload
    assert "naive_router" in payload
    assert payload["kv_aware"]["num_turns"] == 10
    assert payload["kv_aware"]["savings_vs_static_frontier_pct"] > 0.0
    assert "KV-Cache-Aware Model Switch Physics" in md_out.read_text(encoding="utf-8")
