"""Tier 1 Feature Tests (F5): Radix-KV & Roofline Cost Evaluator."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f5_guidance_harness_config_frozen_and_digest_sensitive(
    make_harness_config: Callable[..., Any],
) -> None:
    h1 = make_harness_config()
    h1_copy = make_harness_config()

    assert dataclasses.is_dataclass(h1)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        h1.prefix_stable = False

    e2e.assert_valid_sha256_hex(h1.digest(), label="harness.digest()")
    assert h1.digest() == h1_copy.digest()

    h2 = make_harness_config(prefix_stable=False)
    h3 = make_harness_config(few_shot_budget=4)
    assert h1.digest() != h2.digest()
    assert h1.digest() != h3.digest()


def test_f5_evaluate_harness_cost_contract_fields_and_ranges(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    harness = make_harness_config()
    ev = cost_mod.evaluate_harness_cost(harness, num_turns=6)

    assert dataclasses.is_dataclass(ev)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        ev.cost_tier = "high"

    assert ev.harness_digest == harness.digest()
    assert 0.0 <= ev.kv_cache_hit_rate <= 1.0
    assert ev.effective_ttft_ms > 0.0
    assert ev.baseline_ttft_ms > 0.0
    assert ev.ttft_speedup > 0.0
    assert ev.total_prompt_tokens > 0
    assert ev.cost_tier in ("low", "medium", "high")


def test_f5_prefix_stable_improves_radix_kv_hit_rate_and_ttft(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    stable = make_harness_config(harness_id="h-stable", prefix_stable=True)
    breaking = make_harness_config(harness_id="h-breaking", prefix_stable=False)

    stable_ev = cost_mod.evaluate_harness_cost(stable, num_turns=6)
    breaking_ev = cost_mod.evaluate_harness_cost(breaking, num_turns=6)

    assert stable_ev.kv_cache_hit_rate > breaking_ev.kv_cache_hit_rate
    assert stable_ev.effective_ttft_ms < breaking_ev.effective_ttft_ms
    assert stable_ev.ttft_speedup > breaking_ev.ttft_speedup


def test_f5_few_shot_budget_and_tool_guidance_scale_prompt_tokens(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    minimal = make_harness_config(
        harness_id="h-minimal",
        few_shot_budget=0,
        tool_guidance_mode="minimal",
    )
    verbose = make_harness_config(
        harness_id="h-verbose",
        few_shot_budget=4,
        tool_guidance_mode="verbose",
    )

    minimal_ev = cost_mod.evaluate_harness_cost(minimal, num_turns=6)
    verbose_ev = cost_mod.evaluate_harness_cost(verbose, num_turns=6)

    assert verbose_ev.total_prompt_tokens > minimal_ev.total_prompt_tokens


def test_f5_evaluate_harness_cost_deterministic_across_repeated_calls(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    harness = make_harness_config()

    ev1 = cost_mod.evaluate_harness_cost(harness, num_turns=6)
    ev2 = cost_mod.evaluate_harness_cost(harness, num_turns=6)
    assert ev1 == ev2


def test_f5_evaluate_harness_cost_accepts_explicit_roofline_presets(
    make_harness_config: Callable[..., Any],
) -> None:
    cost_mod = e2e.import_target("safe_hpo.cost_evaluator")
    harness = make_harness_config(prefix_stable=True)

    ev = cost_mod.evaluate_harness_cost(
        harness,
        num_turns=4,
        model_preset="llama3_8b_gqa",
        hw_preset="h100_sxm",
        cache_capacity_tokens=8192,
    )
    assert ev.ttft_speedup >= 1.0
    assert ev.effective_ttft_ms <= ev.baseline_ttft_ms + 1e-9
