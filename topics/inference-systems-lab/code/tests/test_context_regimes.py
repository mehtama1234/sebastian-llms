"""Unit and integration tests for inference_systems_lab.context_regimes."""

from __future__ import annotations

import dataclasses

import pytest

import inference_systems_lab as isl
from inference_systems_lab.context_regimes import (
    ALL_REGIMES,
    BreakevenReport,
    ContextRegimeConfig,
    RegimeBenchmarkResult,
    compare_context_regimes,
    find_sawtooth_breakeven_horizon,
    render_context_regimes_markdown,
    simulate_context_regime,
)


def test_long_horizon_regime_ordering_and_accounting() -> None:
    cfg = ContextRegimeConfig(
        num_turns=48,
        system_prompt_tokens=2000,
        tokens_per_turn=1000,
        context_window_tokens=32_000,
        compaction_threshold_tokens=25_600,
        compaction_summary_tokens=1200,
        compaction_tail_turns=2,
        subtask_turns=8,
        handoff_summary_tokens=1200,
    )
    report = compare_context_regimes(cfg)
    assert isinstance(report, BreakevenReport)
    assert set(report.results.keys()) == set(ALL_REGIMES)

    mono = report.results["monotonic_append"]
    comp = report.results["threshold_compaction"]
    saw = report.results["freehand_sawtooth"]

    # Exact accounting identity: cached + uncached == cumulative_input for every regime
    for res in (mono, comp, saw):
        assert isinstance(res, RegimeBenchmarkResult)
        assert res.cached_tokens + res.uncached_prefill_tokens == res.cumulative_input_tokens
        assert res.effective_ttft_ms > 0.0
        assert res.estimated_cost_usd > 0.0
        assert len(res.per_turn_context_tokens) == cfg.num_turns

    # monotonic_append: highest prefix hit rate (zero resets), but highest peak & cumulative tokens
    assert mono.prefix_resets == 0
    assert mono.prefix_hit_rate > comp.prefix_hit_rate
    assert mono.prefix_hit_rate > saw.prefix_hit_rate
    assert mono.peak_context_tokens == cfg.system_prompt_tokens + cfg.num_turns * cfg.tokens_per_turn
    expected_mono_cum = (
        cfg.num_turns * cfg.system_prompt_tokens
        + cfg.tokens_per_turn * cfg.num_turns * (cfg.num_turns + 1) // 2
    )
    assert mono.cumulative_input_tokens == expected_mono_cum
    assert mono.peak_context_tokens > comp.peak_context_tokens > saw.peak_context_tokens
    assert mono.cumulative_input_tokens > comp.cumulative_input_tokens > saw.cumulative_input_tokens

    # freehand_sawtooth: caps peak context far below monotonic and lowers cost on 48-turn horizon
    expected_saw_peak = (
        cfg.system_prompt_tokens
        + cfg.handoff_summary_tokens
        + cfg.subtask_turns * cfg.tokens_per_turn
    )
    assert saw.peak_context_tokens == expected_saw_peak
    assert saw.prefix_resets == (cfg.num_turns - 1) // cfg.subtask_turns
    assert saw.estimated_cost_usd < mono.estimated_cost_usd
    assert saw.estimated_cost_usd < comp.estimated_cost_usd
    assert report.sawtooth_vs_monotonic_peak_ratio < 0.30
    assert report.sawtooth_vs_monotonic_cost_ratio < 0.65

    # Verify sawtooth drops on every subtask_turns boundary
    for reset_turn in range(cfg.subtask_turns, cfg.num_turns, cfg.subtask_turns):
        assert saw.per_turn_context_tokens[reset_turn] < saw.per_turn_context_tokens[reset_turn - 1]


def test_threshold_compaction_triggers_only_at_threshold() -> None:
    # Below threshold: 2000 + 20 * 1000 = 22,000 <= 25,600 -> zero compactions, matches monotonic
    short_cfg = ContextRegimeConfig(
        num_turns=20,
        system_prompt_tokens=2000,
        tokens_per_turn=1000,
        compaction_threshold_tokens=25_600,
        compaction_summary_tokens=1200,
        compaction_tail_turns=2,
    )
    mono_short = simulate_context_regime("monotonic_append", short_cfg)
    comp_short = simulate_context_regime("threshold_compaction", short_cfg)
    assert comp_short.prefix_resets == 0
    assert comp_short.peak_context_tokens == mono_short.peak_context_tokens
    assert comp_short.cumulative_input_tokens == mono_short.cumulative_input_tokens
    assert comp_short.cached_tokens == mono_short.cached_tokens
    assert comp_short.estimated_cost_usd == pytest.approx(mono_short.estimated_cost_usd)

    # Just past threshold: turn 23 (0-indexed) would reach 26,000 > 25,600 -> exactly 1 compaction
    cross_cfg = dataclasses.replace(short_cfg, num_turns=24)
    comp_cross = simulate_context_regime("threshold_compaction", cross_cfg)
    assert comp_cross.prefix_resets == 1
    assert comp_cross.peak_context_tokens <= cross_cfg.compaction_threshold_tokens
    # Context drops on turn index 23 (compaction turn)
    assert comp_cross.per_turn_context_tokens[23] < comp_cross.per_turn_context_tokens[22]
    assert comp_cross.per_turn_context_tokens[23] == (
        cross_cfg.system_prompt_tokens
        + cross_cfg.compaction_summary_tokens
        + (cross_cfg.compaction_tail_turns + 1) * cross_cfg.tokens_per_turn
    )


def test_find_sawtooth_breakeven_horizon_exact_and_deterministic() -> None:
    cfg = ContextRegimeConfig(
        num_turns=60,
        system_prompt_tokens=2000,
        tokens_per_turn=1000,
        subtask_turns=8,
        handoff_summary_tokens=1500,
    )
    rep1 = find_sawtooth_breakeven_horizon(cfg, max_turns=60)
    rep2 = find_sawtooth_breakeven_horizon(cfg, max_turns=60)

    # Strict determinism
    assert rep1.to_dict() == rep2.to_dict()

    # Finite breakeven strictly after the first reset turn (due to uncached handoff rebuild)
    assert rep1.breakeven_turn is not None
    assert cfg.subtask_turns < rep1.breakeven_turn <= 60
    assert len(rep1.horizon_sweep) == 60

    # Verify exact breakeven boundary against standalone simulate_context_regime calls
    at_be_cfg = dataclasses.replace(cfg, num_turns=rep1.breakeven_turn)
    saw_at = simulate_context_regime("freehand_sawtooth", at_be_cfg)
    mono_at = simulate_context_regime("monotonic_append", at_be_cfg)
    assert saw_at.estimated_cost_usd < mono_at.estimated_cost_usd

    before_be_cfg = dataclasses.replace(cfg, num_turns=rep1.breakeven_turn - 1)
    saw_before = simulate_context_regime("freehand_sawtooth", before_be_cfg)
    mono_before = simulate_context_regime("monotonic_append", before_be_cfg)
    assert saw_before.estimated_cost_usd >= mono_before.estimated_cost_usd

    # Short sweep before any reset occurs -> no breakeven yet
    no_be = find_sawtooth_breakeven_horizon(cfg, max_turns=cfg.subtask_turns)
    assert no_be.breakeven_turn is None


def test_markdown_renderer_and_package_exports() -> None:
    cfg = ContextRegimeConfig(num_turns=40)
    report = isl.compare_context_regimes(cfg)
    md = render_context_regimes_markdown(report)

    assert "Context Regimes & Sawtooth KV-Cache Breakeven" in md
    assert "`monotonic_append`" in md
    assert "`threshold_compaction`" in md
    assert "`freehand_sawtooth`" in md
    assert "Sawtooth Breakeven Horizon" in md
    assert f"turn {report.breakeven_turn}" in md

    # Top-level exports are wired cleanly
    assert isl.ContextRegimeConfig is ContextRegimeConfig
    assert isl.simulate_context_regime is simulate_context_regime
    assert isl.find_sawtooth_breakeven_horizon is find_sawtooth_breakeven_horizon
    assert isl.render_context_regimes_markdown is render_context_regimes_markdown


def test_config_and_regime_validation() -> None:
    with pytest.raises(ValueError):
        ContextRegimeConfig(num_turns=0)
    with pytest.raises(ValueError):
        ContextRegimeConfig(subtask_turns=0)
    with pytest.raises(ValueError):
        ContextRegimeConfig(model_key="nonexistent_model")
    with pytest.raises(ValueError):
        ContextRegimeConfig(hw_key="nonexistent_hw")
    with pytest.raises(ValueError):
        simulate_context_regime("invalid_regime")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        find_sawtooth_breakeven_horizon(ContextRegimeConfig(), max_turns=0)
