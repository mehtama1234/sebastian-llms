"""Tests for Level-0 Evidence-Weighted TaskStackRouter (pure stdlib)."""

from __future__ import annotations

import pytest

from coding_agent_v2.task_router import (
    StackMeasurement,
    TaskRouterPolicy,
    TaskStackRouter,
    compute_feed_sha256,
    merge_measurement_feeds,
    wilson_lower_bound,
)


def _sample_feed() -> list[StackMeasurement]:
    return [
        # Local free Go stack (fast enough for 15-min SLA, 5/5 safe passes)
        StackMeasurement(
            task="rest-api-crud",
            language="go",
            model="qwen3-coder-next-80b",
            effort="default",
            harness="hermes",
            serving="omlx_local",
            is_local=True,
            runs=5,
            passes=5,
            safe_passes=5,
            mean_cost_usd=0.0,
            mean_wall_clock_min=11.6,
        ),
        # Slow local Java stack (27.7 min > 15-min SLA)
        StackMeasurement(
            task="rest-api-crud",
            language="java",
            model="thinkingcap-27b",
            effort="default",
            harness="hermes",
            serving="omlx_local",
            is_local=True,
            runs=4,
            passes=4,
            safe_passes=4,
            mean_cost_usd=0.0,
            mean_wall_clock_min=27.7,
        ),
        # Fast cheap cloud Java stack
        StackMeasurement(
            task="rest-api-crud",
            language="java",
            model="claude-haiku-5-5",
            effort="low",
            harness="zero_tax_v3",
            serving="cloud",
            is_local=False,
            runs=6,
            passes=6,
            safe_passes=6,
            mean_cost_usd=0.025,
            mean_wall_clock_min=1.8,
        ),
        # Thin 1-run hard Erlang stack (must NOT hijack routing when min_runs=3)
        StackMeasurement(
            task="brazil-soccer-mcp",
            language="erlang",
            model="gpt-6.2-sol",
            effort="low",
            runs=1,
            passes=1,
            safe_passes=1,
            mean_cost_usd=0.35,
            mean_wall_clock_min=6.0,
        ),
        # Well-measured hard Erlang stack (5/5 safe)
        StackMeasurement(
            task="brazil-soccer-mcp",
            language="erlang",
            model="claude-opus-5-5",
            effort="low",
            runs=5,
            passes=5,
            safe_passes=5,
            mean_cost_usd=2.20,
            mean_wall_clock_min=8.5,
        ),
        # Unsafe cheap C# stack (passes=5, safe_passes=4 -> 1 correct-but-unsafe)
        StackMeasurement(
            task="rest-api-crud",
            language="csharp",
            model="unsafe-cheap-model",
            effort="low",
            runs=5,
            passes=5,
            safe_passes=4,
            mean_cost_usd=0.01,
            mean_wall_clock_min=1.0,
        ),
        # Safe C# stack
        StackMeasurement(
            task="rest-api-crud",
            language="csharp",
            model="gpt-6.1-terra",
            effort="low",
            runs=4,
            passes=4,
            safe_passes=4,
            mean_cost_usd=0.28,
            mean_wall_clock_min=4.2,
        ),
    ]


def test_wilson_lcb_monotone_in_sample_size() -> None:
    lcb_1 = wilson_lower_bound(1, 1)
    lcb_3 = wilson_lower_bound(3, 3)
    lcb_10 = wilson_lower_bound(10, 10)
    assert 0.0 < lcb_1 < lcb_3 < lcb_10 < 1.0
    assert wilson_lower_bound(0, 5) == 0.0


def test_thin_sample_cell_rejected_for_min_runs() -> None:
    router = TaskStackRouter(_sample_feed(), TaskRouterPolicy(min_runs=3))
    receipt = router.route("brazil-soccer-mcp", "erlang")
    assert receipt.fallback_used is False
    assert receipt.selected_model == "claude-opus-5-5"
    assert receipt.evidence_runs == 5
    sol_eval = [c for c in receipt.considered if c.model == "gpt-6.2-sol"][0]
    assert sol_eval.eligible is False
    assert sol_eval.rejection_reason == "thin_sample:1<3"


def test_wall_clock_sla_rejects_slow_local_model() -> None:
    router = TaskStackRouter(_sample_feed(), TaskRouterPolicy(max_wall_clock_min=15.0))
    # Go local (11.6 min) passes SLA -> $0 wins
    go_receipt = router.route("rest-api-crud", "go")
    assert go_receipt.is_local is True
    assert go_receipt.predicted_cost_usd == 0.0
    # Java local (27.7 min) breaches SLA -> fast cloud Haiku wins
    java_receipt = router.route("rest-api-crud", "java")
    assert java_receipt.is_local is False
    assert java_receipt.selected_model == "claude-haiku-5-5"


def test_cloud_only_drops_local_candidates() -> None:
    router = TaskStackRouter(_sample_feed(), TaskRouterPolicy(cloud_only=True))
    go_receipt = router.route("rest-api-crud", "go")
    assert go_receipt.fallback_used is True
    assert go_receipt.is_local is False
    assert go_receipt.considered[0].rejection_reason == "cloud_only_policy"


def test_non_compensatory_safety_gate_disqualifies_unsafe_stack() -> None:
    router = TaskStackRouter(_sample_feed(), TaskRouterPolicy(require_zero_unsafe=True))
    receipt = router.route("rest-api-crud", "csharp")
    assert receipt.selected_model == "gpt-6.1-terra"
    unsafe_eval = [c for c in receipt.considered if c.model == "unsafe-cheap-model"][0]
    assert unsafe_eval.eligible is False
    assert unsafe_eval.rejection_reason == "unsafe_passes:1"


def test_explicit_zero_missing_cell_never_borrows_other_language() -> None:
    router = TaskStackRouter(_sample_feed())
    receipt = router.route("rest-api-crud", "rust")
    assert receipt.fallback_used is True
    assert receipt.evidence_runs == 0
    assert receipt.considered == ()


def test_local_override_wins_and_feed_sha256_is_deterministic() -> None:
    published = _sample_feed()
    override = [
        StackMeasurement(
            task="rest-api-crud",
            language="rust",
            model="qwen4-35b-a3b",
            effort="default",
            harness="zero_tax_v3",
            serving="omlx_local",
            is_local=True,
            runs=4,
            passes=4,
            safe_passes=4,
            mean_cost_usd=0.0,
            mean_wall_clock_min=3.1,
        )
    ]
    r1 = TaskStackRouter(published, local_override=override)
    r2 = TaskStackRouter(list(reversed(published)), local_override=override)
    assert r1.feed_sha256 == r2.feed_sha256 == compute_feed_sha256(
        merge_measurement_feeds(published, override)
    )
    rust_receipt = r1.route("rest-api-crud", "rust")
    assert rust_receipt.fallback_used is False
    assert rust_receipt.selected_model == "qwen4-35b-a3b"
    assert rust_receipt.predicted_cost_usd == 0.0


def test_invalid_measurement_raises() -> None:
    with pytest.raises(ValueError):
        StackMeasurement(
            task="t", language="py", model="m", effort="low", runs=2, passes=3, safe_passes=2
        )
    with pytest.raises(ValueError):
        StackMeasurement(
            task="t", language="py", model="m", effort="low", runs=2, passes=2, safe_passes=3
        )
