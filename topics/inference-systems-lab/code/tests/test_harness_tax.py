"""Unit and physics verification tests for inference_systems_lab.harness_tax."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import inference_systems_lab as isl
from inference_systems_lab.cli import main
from inference_systems_lab.harness_tax import (
    BaselineProfile,
    CallAccountingRecord,
    CompactionBreakevenController,
    HarnessTaxTracer,
    PrefixToContextCrossover,
    PricingModel,
)
from inference_systems_lab.radix_cache import generate_coding_agent_workload


# ---------------------------------------------------------------------------
# 1. HarnessTaxTracer & Exact Algebraic Identities
# ---------------------------------------------------------------------------


def test_four_tool_baseline_yields_exact_unit_harness_tax_ratio() -> None:
    pricing = PricingModel()
    baseline = BaselineProfile(num_tools=4, tokens_per_tool_schema=250, system_prompt_tokens=1000)
    assert baseline.baseline_prefix_tokens == 2000

    tracer = HarnessTaxTracer(pricing=pricing, baseline=baseline)
    context = 0
    for turn in range(6):
        prompt = baseline.baseline_prefix_tokens + context
        cache_read = 0 if turn == 0 else prompt - 800
        cache_write = prompt if turn == 0 else 800
        tracer.record_call(
            turn_index=turn,
            prefix_tokens=baseline.baseline_prefix_tokens,
            unused_tool_schema_tokens=0,
            accumulated_context_tokens=context,
            new_output_tokens=250,
            subagent_calls=0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            payload_bytes=prompt * 4,
        )
        context += 800

    report = tracer.report()
    assert report.num_calls == 6
    assert report.harness_tax_ratio == pytest.approx(1.0, abs=1e-12)
    assert report.token_tax_ratio == pytest.approx(1.0, abs=1e-12)
    assert report.total_cost_usd == pytest.approx(report.baseline_4tool_cost_usd, abs=1e-12)
    assert report.unused_tool_schema_tokens == 0
    assert report.unused_schema_share == 0.0
    assert report.subagent_calls_total == 0

    # Exact cost decomposition identity
    summed = (
        report.uncached_input_cost_usd
        + report.cache_read_cost_usd
        + report.cache_write_cost_usd
        + report.output_cost_usd
    )
    assert summed == pytest.approx(report.total_cost_usd, abs=1e-12)

    # JSON serialization round-trip with plain primitives
    serialized = json.dumps(report.to_dict())
    parsed = json.loads(serialized)
    assert parsed["harness_tax_ratio"] == pytest.approx(1.0, abs=1e-12)


def test_adding_unused_tool_schemas_strictly_increases_harness_tax_ratio() -> None:
    pricing = PricingModel()
    baseline = BaselineProfile(num_tools=4, tokens_per_tool_schema=250, system_prompt_tokens=1000)

    # Heavy scaffold with 20 extra unused tools = 5,000 extra prefix tokens
    extra_schema_tokens = 20 * 250
    heavy_prefix = baseline.baseline_prefix_tokens + extra_schema_tokens

    tracer = HarnessTaxTracer(pricing=pricing, baseline=baseline)
    context = 0
    for turn in range(5):
        prompt = heavy_prefix + context
        cache_read = 0 if turn == 0 else prompt - 600
        cache_write = prompt if turn == 0 else 600
        tracer.record_call(
            turn_index=turn,
            prefix_tokens=heavy_prefix,
            unused_tool_schema_tokens=extra_schema_tokens,
            accumulated_context_tokens=context,
            new_output_tokens=200,
            subagent_calls=1 if turn == 2 else 0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            payload_bytes=prompt * 4,
        )
        context += 600

    report = tracer.report()
    assert report.harness_tax_ratio > 1.0
    assert report.token_tax_ratio > 1.0
    assert report.total_cost_usd > report.baseline_4tool_cost_usd
    assert report.unused_tool_schema_tokens == 5 * extra_schema_tokens
    assert 0.0 < report.unused_schema_share < 1.0
    assert report.subagent_calls_total == 1

    # Leaner 1-tool harness (e.g. Freehand) has harness_tax_ratio < 1.0
    lean_tracer = HarnessTaxTracer(pricing=pricing, baseline=baseline)
    lean_tracer.record_call(
        prefix_tokens=1250,
        unused_tool_schema_tokens=0,
        accumulated_context_tokens=400,
        new_output_tokens=200,
        cache_read_tokens=0,
        cache_write_tokens=1650,
        payload_bytes=6600,
    )
    lean_report = lean_tracer.report()
    assert lean_report.harness_tax_ratio < 1.0
    assert lean_report.token_tax_ratio < 1.0


def test_cache_read_vs_cache_write_vs_uncached_accounting() -> None:
    pricing = PricingModel(
        uncached_input_cost_per_million=4.0,
        cache_read_cost_per_million=0.40,
        cache_write_cost_per_million=5.0,
        output_cost_per_million=20.0,
    )
    assert pricing.cache_write_multiplier == pytest.approx(1.25)

    # Same 10,000 input tokens under three cache regimes
    def cost_for(read: int, write: int) -> float:
        t = HarnessTaxTracer(pricing=pricing)
        t.record_call(
            prefix_tokens=2000,
            accumulated_context_tokens=8000,
            new_output_tokens=0,
            cache_read_tokens=read,
            cache_write_tokens=write,
        )
        return t.report().total_cost_usd

    c_read = cost_for(read=10_000, write=0)
    c_uncached = cost_for(read=0, write=0)
    c_write = cost_for(read=0, write=10_000)

    assert c_read == pytest.approx(0.004)
    assert c_uncached == pytest.approx(0.040)
    assert c_write == pytest.approx(0.050)
    assert c_read < c_uncached < c_write


def test_call_accounting_record_validation_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="unused_tool_schema_tokens"):
        CallAccountingRecord(
            turn_index=0,
            prefix_tokens=1000,
            unused_tool_schema_tokens=1500,
            accumulated_context_tokens=0,
            new_output_tokens=100,
            subagent_calls=0,
            cache_read_tokens=0,
            cache_write_tokens=1000,
            payload_bytes=4000,
        )

    with pytest.raises(ValueError, match="cache_read_tokens"):
        CallAccountingRecord(
            turn_index=0,
            prefix_tokens=1000,
            unused_tool_schema_tokens=0,
            accumulated_context_tokens=500,
            new_output_tokens=100,
            subagent_calls=0,
            cache_read_tokens=1000,
            cache_write_tokens=600,
            payload_bytes=6000,
        )


def test_from_telemetry_and_from_prompt_traces_ingestion() -> None:
    # Plain Layer 1 RunResult.per_turn_telemetry dicts
    telemetry = [
        {
            "turn_index": 0,
            "prefix_tokens": 3000,
            "unused_tool_schema_tokens": 1000,
            "accumulated_context_tokens": 0,
            "new_output_tokens": 200,
            "subagent_calls": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 3000,
            "payload_bytes": 12_000,
        },
        {
            "turn_index": 1,
            "prefix_tokens": 3000,
            "unused_tool_schema_tokens": 1000,
            "accumulated_context_tokens": 1200,
            "new_output_tokens": 300,
            "subagent_calls": 2,
            "cache_read_tokens": 3000,
            "cache_write_tokens": 1200,
            "payload_bytes": 16_800,
        },
    ]
    report = HarnessTaxTracer.from_telemetry(telemetry).report()
    assert report.num_calls == 2
    assert report.payload_bytes_total == 28_800
    assert report.subagent_calls_total == 2
    assert report.cache_read_tokens == 3000
    assert report.cache_write_tokens == 4200
    assert report.uncached_input_tokens == 0
    assert report.harness_tax_ratio > 1.0

    # Contract 2 prompt traces via RadixTreeKVCache: prefix-stable beats prefix-breaking
    stable_traces = generate_coding_agent_workload(
        num_sessions=2, turns_per_session=4, layout_mode="prefix_stable", seed=7
    )
    breaking_traces = generate_coding_agent_workload(
        num_sessions=2, turns_per_session=4, layout_mode="prefix_breaking", seed=7
    )
    stable_report = HarnessTaxTracer.from_prompt_traces(stable_traces).report()
    breaking_report = HarnessTaxTracer.from_prompt_traces(breaking_traces).report()

    assert stable_report.num_calls == len(stable_traces)
    assert stable_report.cache_hit_rate > breaking_report.cache_hit_rate
    assert stable_report.total_cost_usd < breaking_report.total_cost_usd


# ---------------------------------------------------------------------------
# 2. PrefixToContextCrossover & 2K-Token Output Cap Savings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix", "growth", "c0", "expected_t", "expected_n_star"),
    [
        (10_000, 2_000, 0, 6, 11),
        (5_000, 3_000, 0, 3, 5),
        (6_000, 2_000, 2_000, 3, 5),
        (2_000, 1_000, 2_500, 1, 1),
    ],
)
def test_prefix_to_context_crossover_exact_n_star_and_t_cross(
    prefix: int, growth: int, c0: int, expected_t: int, expected_n_star: int
) -> None:
    calc = PrefixToContextCrossover()
    t_cross, n_star = calc.analytical_crossover(
        prefix_tokens=prefix,
        tokens_per_turn=growth,
        initial_context_tokens=c0,
    )
    assert t_cross == expected_t
    assert n_star == expected_n_star

    # Verify discrete inequality directly:
    # sum_{t=1}^{N*} C(t) >= N* * P  and  sum_{t=1}^{N*-1} C(t) < (N*-1) * P
    cum_at_n = sum(c0 + (t - 1) * growth for t in range(1, n_star + 1))
    assert cum_at_n >= n_star * prefix
    if n_star > 1:
        cum_prev = sum(c0 + (t - 1) * growth for t in range(1, n_star))
        assert cum_prev < (n_star - 1) * prefix

    # Verify turn-by-turn evaluation matches analytical N* and t_cross
    report = calc.evaluate(
        prefix_tokens=prefix,
        horizon_turns=max(20, n_star + 2),
        uncapped_tool_output_tokens=growth,
        tool_output_cap_tokens=growth,
        assistant_tokens_per_turn=0,
        initial_context_tokens=c0,
    )
    assert report.t_cross_uncapped == expected_t
    assert report.n_star_uncapped == expected_n_star
    assert report.total_tokens_saved == 0
    assert report.cost_savings_usd == pytest.approx(0.0)


def test_tool_output_cap_delays_crossover_and_savings_are_monotonic() -> None:
    calc = PrefixToContextCrossover()
    prefix = 12_000
    horizon = 25
    verbose_tool_output = 8_000

    rep_4k = calc.evaluate(
        prefix_tokens=prefix,
        horizon_turns=horizon,
        uncapped_tool_output_tokens=verbose_tool_output,
        tool_output_cap_tokens=4_000,
    )
    rep_2k = calc.evaluate(
        prefix_tokens=prefix,
        horizon_turns=horizon,
        uncapped_tool_output_tokens=verbose_tool_output,
        tool_output_cap_tokens=2_000,
    )
    rep_1k = calc.evaluate(
        prefix_tokens=prefix,
        horizon_turns=horizon,
        uncapped_tool_output_tokens=verbose_tool_output,
        tool_output_cap_tokens=1_000,
    )

    assert rep_2k.n_star_uncapped is not None and rep_2k.n_star_capped is not None
    assert rep_2k.n_star_capped > rep_2k.n_star_uncapped
    assert rep_2k.total_tokens_saved > 0
    assert rep_2k.cost_savings_usd > 0.0
    assert 0.0 < rep_2k.savings_pct < 100.0

    # Strict monotonicity as cap tightens: 4K -> 2K -> 1K
    assert 0 < rep_4k.total_tokens_saved < rep_2k.total_tokens_saved < rep_1k.total_tokens_saved
    assert 0.0 < rep_4k.cost_savings_usd < rep_2k.cost_savings_usd < rep_1k.cost_savings_usd
    assert rep_4k.n_star_capped <= rep_2k.n_star_capped <= rep_1k.n_star_capped

    # Variable per-turn tool outputs work and serialize cleanly
    seq_rep = calc.evaluate(
        prefix_tokens=4_000,
        horizon_turns=6,
        uncapped_tool_output_tokens=[500, 9000, 1200, 7500, 400, 6000],
        tool_output_cap_tokens=2_000,
    )
    assert seq_rep.total_tokens_saved > 0
    assert json.loads(json.dumps(seq_rep.to_dict()))["total_tokens_saved"] == seq_rep.total_tokens_saved


# ---------------------------------------------------------------------------
# 3. CompactionBreakevenController (Both Regimes + Exact Consistency)
# ---------------------------------------------------------------------------


def test_early_compaction_increases_cost_and_late_compaction_saves_cost() -> None:
    controller = CompactionBreakevenController(
        pricing=PricingModel(),
        cache_write_multiplier=1.25,
        compaction_extra_turns=2,
        residual_context_ratio=0.20,
        summary_generation_output_tokens=400,
    )

    # Regime 1: Early compaction (small context, few remaining turns) -> INCREASES cost
    early_dec = controller.should_compact(
        current_context_tokens=4_000,
        remaining_expected_turns=6,
        prefix_tokens=2_000,
        tokens_per_turn=1_000,
        output_tokens_per_turn=300,
    )
    assert early_dec.should_compact is False
    assert early_dec.net_cost_delta_usd > 0.0
    assert early_dec.compacted_remaining_cost_usd > early_dec.monotonic_remaining_cost_usd

    # Regime 2: Late / long-horizon compaction (large context, many remaining turns) -> SAVES cost
    late_dec = controller.should_compact(
        current_context_tokens=60_000,
        remaining_expected_turns=25,
        prefix_tokens=2_000,
        tokens_per_turn=1_000,
        output_tokens_per_turn=300,
    )
    assert late_dec.should_compact is True
    assert late_dec.net_cost_delta_usd < 0.0
    assert late_dec.breakeven_remaining_turns is not None
    assert late_dec.breakeven_remaining_turns <= 25

    # Exact breakeven boundary verification: R*-1 rejects, R* approves
    r_star = late_dec.breakeven_remaining_turns
    assert r_star > 1
    below = controller.should_compact(
        current_context_tokens=60_000,
        remaining_expected_turns=r_star - 1,
        prefix_tokens=2_000,
        tokens_per_turn=1_000,
        output_tokens_per_turn=300,
    )
    at_star = controller.should_compact(
        current_context_tokens=60_000,
        remaining_expected_turns=r_star,
        prefix_tokens=2_000,
        tokens_per_turn=1_000,
        output_tokens_per_turn=300,
    )
    assert below.should_compact is False
    assert below.net_cost_delta_usd >= 0.0
    assert at_star.should_compact is True
    assert at_star.net_cost_delta_usd < 0.0


def test_evaluate_early_compaction_penalty_matches_should_compact_exactly() -> None:
    controller = CompactionBreakevenController(
        pricing=PricingModel(),
        cache_write_multiplier=1.25,
        compaction_extra_turns=2,
        residual_context_ratio=0.20,
        summary_generation_output_tokens=400,
    )

    # Short/medium horizon where early compaction strictly hurts
    short_report = controller.evaluate_early_compaction_penalty(
        total_turns=16,
        early_compact_turn=5,
        prefix_tokens=2_000,
        tokens_per_turn=1_000,
        output_tokens_per_turn=300,
    )
    assert short_report.early_compaction_increases_cost is True
    assert short_report.early_vs_monotonic_penalty_usd > 0.0
    assert short_report.early_compaction_total_turns == 18
    assert short_report.early_compaction_cache_write_tokens > short_report.monotonic_cache_write_tokens

    # Exact algebraic match between full-session delta and should_compact delta
    dec_at_5 = controller.should_compact(
        current_context_tokens=(5 - 1) * 1_000,
        remaining_expected_turns=16 - 5 + 1,
        prefix_tokens=2_000,
        tokens_per_turn=1_000,
        output_tokens_per_turn=300,
    )
    assert short_report.early_vs_monotonic_penalty_usd == pytest.approx(
        dec_at_5.net_cost_delta_usd, abs=1e-12
    )

    # Long horizon where early compaction at turn 3 hurts, while breakeven controller
    # waits until context is large enough and beats both monotonic & early compaction
    long_report = controller.evaluate_early_compaction_penalty(
        total_turns=80,
        early_compact_turn=3,
        prefix_tokens=2_000,
        tokens_per_turn=2_000,
        output_tokens_per_turn=300,
    )
    assert long_report.early_compaction_increases_cost is True
    assert long_report.breakeven_compacted_at_turn is not None
    assert long_report.breakeven_compacted_at_turn > 3
    assert long_report.breakeven_compaction_cost_usd < long_report.monotonic_cost_usd
    assert long_report.monotonic_cost_usd < long_report.early_compaction_cost_usd
    assert math.isfinite(long_report.early_vs_breakeven_penalty_usd)
    assert long_report.early_vs_breakeven_penalty_usd > 0.0


# ---------------------------------------------------------------------------
# 4. CLI harness-tax Subcommand & Package Exports
# ---------------------------------------------------------------------------


def test_cli_harness_tax_subcommand_and_exports(tmp_path: Path) -> None:
    # All new symbols exported at package top level
    for name in (
        "PricingModel",
        "BaselineProfile",
        "CallAccountingRecord",
        "HarnessTaxReport",
        "HarnessTaxTracer",
        "CrossoverReport",
        "PrefixToContextCrossover",
        "CompactionDecision",
        "EarlyCompactionPenaltyReport",
        "CompactionBreakevenController",
    ):
        assert hasattr(isl, name), f"Missing top-level export: {name}"
        assert name in isl.__all__

    json_out = tmp_path / "harness_tax.json"
    md_out = tmp_path / "harness_tax.md"
    rc = main(
        [
            "harness-tax",
            "--turns",
            "18",
            "--prefix-tokens",
            "4500",
            "--unused-schema-tokens",
            "2500",
            "--uncapped-tool-tokens",
            "8000",
            "--cap-tokens",
            "2000",
            "--early-compact-turn",
            "5",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert set(data.keys()) == {
        "harness_tax",
        "prefix_to_context_crossover",
        "compaction_breakeven",
    }
    assert data["harness_tax"]["harness_tax_ratio"] > 1.0
    assert data["prefix_to_context_crossover"]["total_tokens_saved"] > 0
    assert data["compaction_breakeven"]["early_compaction_increases_cost"] is True
    assert "Harness-Tax & KV-Cache Cost Physics" in md_out.read_text(encoding="utf-8")
