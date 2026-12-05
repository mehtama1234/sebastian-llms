"""Tests for deterministic 2-Level Hierarchical Router Benchmark."""

from __future__ import annotations

from pathlib import Path

from safe_hpo.two_level_router_benchmark import run_two_level_router_benchmark


def test_two_level_router_benchmark_deterministic_and_consistent(tmp_path: Path) -> None:
    r1 = run_two_level_router_benchmark(seed=42, refutation_seed=137, output_dir=tmp_path)
    r2 = run_two_level_router_benchmark(seed=42, refutation_seed=137)
    assert r1["report_digest"] == r2["report_digest"]
    assert r1["consistent_across_seeds"] is True
    assert (tmp_path / "two_level_router_benchmark.json").exists()
    assert (tmp_path / "two_level_router_benchmark.md").exists()

    p = r1["primary"]["architectures"]
    two = p["2-Level-Sovereign-Retort"]
    opus = p["Static-Opus"]
    outer = p["Outer-Only-Retort"]
    inner = p["Inner-Only-Sovereign-v2"]

    # 2-Level beats Static-Opus and Inner-Only on cost while maintaining 0 SLA breaches & 0 unsafe
    assert two["total_cost_usd"] < opus["total_cost_usd"] * 0.35
    assert two["total_cost_usd"] < inner["total_cost_usd"]
    assert two["sla_breaches"] == 0
    assert two["correct_but_unsafe"] == 0
    assert two["runaway_budget_failures"] == 0
    assert two["thin_cell_routes"] == 0

    # Outer-Only reproduces Cockcroft's documented thin-cell + slow-local SLA breaches
    assert outer["sla_breaches"] > 0
    assert outer["thin_cell_routes"] > 0

    # Novel seed produces a distinct digest (anti-hardcoding check)
    r_novel = run_two_level_router_benchmark(seed=999, refutation_seed=1001)
    assert r_novel["report_digest"] != r1["report_digest"]
