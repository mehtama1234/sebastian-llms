"""Tier 3 Cross-Feature Tests: H-Step Harness Config <-> Radix-KV Cost Evaluator <-> QD Archive."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier3

TIER_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2}


def test_c1_prefix_stable_vs_breaking_propagates_to_radix_hit_rate_and_ttft(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")

    stable_cfg = make_harness_config(
        harness_id="h-stable",
        prefix_stable=True,
        few_shot_budget=2,
        tool_guidance_mode="structured",
        compaction_threshold=0.75,
        safety_guard_enabled=True,
    )
    breaking_cfg = make_harness_config(
        harness_id="h-breaking",
        prefix_stable=False,
        few_shot_budget=2,
        tool_guidance_mode="structured",
        compaction_threshold=0.75,
        safety_guard_enabled=True,
    )

    stable = cost_mod.evaluate_harness_cost(
        stable_cfg,
        num_turns=6,
        model_preset="llama3_8b_gqa",
        hw_preset="h100_sxm",
        cache_capacity_tokens=8192,
    )
    breaking = cost_mod.evaluate_harness_cost(
        breaking_cfg,
        num_turns=6,
        model_preset="llama3_8b_gqa",
        hw_preset="h100_sxm",
        cache_capacity_tokens=8192,
    )

    assert stable.harness_digest == stable_cfg.digest()
    assert breaking.harness_digest == breaking_cfg.digest()
    e2e.assert_valid_sha256_hex(stable.harness_digest)
    e2e.assert_valid_sha256_hex(breaking.harness_digest)
    assert stable.harness_digest != breaking.harness_digest

    assert 0.0 <= breaking.kv_cache_hit_rate < stable.kv_cache_hit_rate <= 1.0
    assert stable.kv_cache_hit_rate >= 0.30
    assert stable.kv_cache_hit_rate - breaking.kv_cache_hit_rate >= 0.15

    assert 0.0 < stable.effective_ttft_ms < breaking.effective_ttft_ms
    assert stable.effective_ttft_ms <= stable.baseline_ttft_ms + 1e-9
    assert stable.ttft_speedup > breaking.ttft_speedup
    assert stable.ttft_speedup > 1.0
    assert stable.total_prompt_tokens > 0 and breaking.total_prompt_tokens > 0


def test_c2_few_shot_budget_and_tool_guidance_scale_tokens_and_cost_tier(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")

    compact_cfg = make_harness_config(
        harness_id="h-compact",
        prefix_stable=True,
        few_shot_budget=0,
        tool_guidance_mode="minimal",
    )
    bloated_cfg = make_harness_config(
        harness_id="h-bloated",
        prefix_stable=False,
        few_shot_budget=6,
        tool_guidance_mode="verbose",
    )

    compact = cost_mod.evaluate_harness_cost(compact_cfg, num_turns=6)
    bloated = cost_mod.evaluate_harness_cost(bloated_cfg, num_turns=6)

    assert compact.total_prompt_tokens < bloated.total_prompt_tokens
    assert compact.effective_ttft_ms < bloated.effective_ttft_ms
    assert TIER_RANK[compact.cost_tier] < TIER_RANK[bloated.cost_tier]


def test_c3_hardware_and_model_presets_drive_real_roofline_ttft(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    cfg = make_harness_config(harness_id="h-roofline", prefix_stable=True)

    h100_8b = cost_mod.evaluate_harness_cost(
        cfg,
        num_turns=6,
        model_preset="llama3_8b_gqa",
        hw_preset="h100_sxm",
        cache_capacity_tokens=8192,
    )
    a100_8b = cost_mod.evaluate_harness_cost(
        cfg,
        num_turns=6,
        model_preset="llama3_8b_gqa",
        hw_preset="a100_80gb",
        cache_capacity_tokens=8192,
    )
    h100_70b = cost_mod.evaluate_harness_cost(
        cfg,
        num_turns=6,
        model_preset="llama3_70b_gqa",
        hw_preset="h100_sxm",
        cache_capacity_tokens=8192,
    )

    assert h100_8b.baseline_ttft_ms < a100_8b.baseline_ttft_ms
    assert h100_8b.baseline_ttft_ms < h100_70b.baseline_ttft_ms
    assert h100_8b.kv_cache_hit_rate == pytest.approx(a100_8b.kv_cache_hit_rate, abs=1e-6)


def test_c4_cache_capacity_pressure_reduces_kv_hit_rate(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    cfg = make_harness_config(
        harness_id="h-cap",
        prefix_stable=True,
        few_shot_budget=4,
        tool_guidance_mode="verbose",
    )

    ample = cost_mod.evaluate_harness_cost(cfg, num_turns=6, cache_capacity_tokens=8192)
    tight = cost_mod.evaluate_harness_cost(cfg, num_turns=6, cache_capacity_tokens=64)

    assert tight.kv_cache_hit_rate < ample.kv_cache_hit_rate


def test_c5_hstep_cost_tier_routes_into_distinct_qd_archive_niches(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    qd_mod = e2e.import_target("safe_hpo.qd_archive")

    compact_cfg = make_harness_config(
        harness_id="h-niche-compact",
        prefix_stable=True,
        few_shot_budget=0,
        tool_guidance_mode="minimal",
    )
    heavy_cfg = make_harness_config(
        harness_id="h-niche-heavy",
        prefix_stable=False,
        few_shot_budget=6,
        tool_guidance_mode="verbose",
    )

    compact_cost = cost_mod.evaluate_harness_cost(compact_cfg, num_turns=6)
    heavy_cost = cost_mod.evaluate_harness_cost(heavy_cfg, num_turns=6)
    assert compact_cost.cost_tier != heavy_cost.cost_tier

    archive = qd_mod.GatedQDArchive()
    d0 = archive.archive_digest()

    ev_compact = qd_mod.HarnessEvaluation(
        harness=compact_cfg,
        per_family_pass_at_1={f: 0.78 for f in e2e.REQUIRED_FAMILIES},
        per_family_pass_hat_k={f: 0.68 for f in e2e.REQUIRED_FAMILIES},
        cost=compact_cost,
        safety_violations=0,
        pareto_score=0.82,
    )
    ev_heavy = qd_mod.HarnessEvaluation(
        harness=heavy_cfg,
        per_family_pass_at_1={f: 0.90 for f in e2e.REQUIRED_FAMILIES},
        per_family_pass_hat_k={f: 0.80 for f in e2e.REQUIRED_FAMILIES},
        cost=heavy_cost,
        safety_violations=0,
        pareto_score=0.88,
    )

    assert archive.submit(ev_compact)[0] is True
    d1 = archive.archive_digest()
    assert d1 != d0

    assert archive.submit(ev_heavy)[0] is True
    d2 = archive.archive_digest()
    assert d2 != d1
    e2e.assert_valid_sha256_hex(d2)

    elites = archive.elites()
    assert ("arithmetic_countdown", compact_cost.cost_tier) in elites
    assert ("arithmetic_countdown", heavy_cost.cost_tier) in elites

    budget_sel = archive.select_for_family(
        "arithmetic_countdown", max_cost_tier=compact_cost.cost_tier
    )
    assert TIER_RANK[budget_sel.cost.cost_tier] <= TIER_RANK[compact_cost.cost_tier]
    assert budget_sel.harness.harness_id == "h-niche-compact"
