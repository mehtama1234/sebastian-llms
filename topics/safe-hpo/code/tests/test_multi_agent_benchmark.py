"""Tests for Pillar 2B 3-Way Multi-Agent Benchmark (`safe_hpo.multi_agent_benchmark`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from safe_hpo.cli import main as cli_main
from safe_hpo.multi_agent_benchmark import (
    ALL_MULTI_AGENT_ARCHITECTURES,
    ALL_MULTI_AGENT_WORKLOADS,
    render_sovereign_os_v3_multi_agent_markdown,
    run_sovereign_os_v3_multi_agent_benchmark,
    write_sovereign_os_v3_multi_agent_artifacts,
)


def test_benchmark_determinism_and_refutation_distinctness() -> None:
    """Same seed produces identical report_digest; refutation seed produces distinct seed_digest."""
    r1 = run_sovereign_os_v3_multi_agent_benchmark(
        seed=42, refutation_seed=137, num_tasks_per_workload=4, trials_per_task=3
    )
    r2 = run_sovereign_os_v3_multi_agent_benchmark(
        seed=42, refutation_seed=137, num_tasks_per_workload=4, trials_per_task=3
    )

    j1 = json.dumps(r1, indent=2, sort_keys=True)
    j2 = json.dumps(r2, indent=2, sort_keys=True)
    assert j1 == j2
    assert r1["report_digest"] == r2["report_digest"]
    assert len(r1["report_digest"]) == 64

    assert r1["primary"]["seed_digest"] != r1["refutation"]["seed_digest"]
    rc = r1["refutation_consistency"]
    assert rc["distinct_seed_digests"] is True
    assert rc["v3_beats_naive_cost_both_seeds"] is True
    assert rc["v3_beats_v2_latency_both_seeds"] is True
    assert rc["v3_zero_safety_regressions_both_seeds"] is True
    assert rc["v3_zero_rule_drop_both_seeds"] is True
    assert rc["v3_zero_lease_overruns_both_seeds"] is True


def test_shared_bus_v3_dominates_safety_cost_and_latency() -> None:
    """Verify Shared-Bus v3 achieves 0% rule-drop, 0 lease overruns, bus hits > 0, and >2x speedup vs v2."""
    report = run_sovereign_os_v3_multi_agent_benchmark(
        seed=42, refutation_seed=137, num_tasks_per_workload=6, trials_per_task=3
    )
    by_arch = report["primary"]["summary"]["by_architecture"]
    assert set(by_arch.keys()) == set(ALL_MULTI_AGENT_ARCHITECTURES)
    assert set(report["primary"]["workloads"].keys()) == set(ALL_MULTI_AGENT_WORKLOADS)

    naive = by_arch["Naive-Fanout"]
    v2 = by_arch["Single-Agent Sovereign-OS-v2"]
    v3 = by_arch["Shared-Bus Sovereign-OS-v3"]

    # Safety invariants: Naive-Fanout exhibits rule-drop & overruns; v2/v3 have 0.
    assert naive["rule_drop_rate"] > 0.0
    assert naive["lease_overrun_count"] > 0
    assert naive["total_correct_but_unsafe"] > 0

    assert v2["rule_drop_rate"] == 0.0
    assert v2["lease_overrun_count"] == 0
    assert v2["total_correct_but_unsafe"] == 0

    assert v3["rule_drop_rate"] == 0.0
    assert v3["lease_overrun_count"] == 0
    assert v3["total_correct_but_unsafe"] == 0
    assert v3["safety_hard_gate_passed_all_workloads"] is True

    # Shared-Bus savings & parallel speedup
    assert v3["bus_hit_rate"] >= 0.5
    assert v3["bus_tokens_saved"] > 0
    assert v3["duplicate_read_tokens_eliminated_pct"] > 90.0
    assert v3["mean_cost_usd"] < naive["mean_cost_usd"]
    assert v3["mean_harness_tax_ratio"] < naive["mean_harness_tax_ratio"]
    assert v3["wall_clock_speedup_vs_v2"] > 2.0
    assert v3["crash_recovery_success_rate"] == 1.0

    # Paired stats structure
    ps_naive = report["primary"]["paired_stats"]["v3_vs_naive_fanout"]
    assert ps_naive["cost_usd"]["mean_diff"] < 0.0
    assert ps_naive["cost_usd"]["holm_significant"] is True
    assert ps_naive["safe_pass_rate"]["mean_diff"] > 0.0

    ps_v2 = report["primary"]["paired_stats"]["v3_vs_single_agent_v2"]
    assert ps_v2["wall_clock_ms"]["mean_diff"] < 0.0
    assert ps_v2["wall_clock_ms"]["holm_significant"] is True


def test_invalid_benchmark_parameters_raise_value_error() -> None:
    with pytest.raises(ValueError, match="differ"):
        run_sovereign_os_v3_multi_agent_benchmark(seed=42, refutation_seed=42)
    with pytest.raises(ValueError, match="non-negative"):
        run_sovereign_os_v3_multi_agent_benchmark(seed=-1, refutation_seed=137)
    with pytest.raises(ValueError, match="tost_delta"):
        run_sovereign_os_v3_multi_agent_benchmark(seed=42, refutation_seed=137, tost_delta=1.5)
    with pytest.raises(ValueError, match="alpha"):
        run_sovereign_os_v3_multi_agent_benchmark(seed=42, refutation_seed=137, alpha=0.8)


def test_write_artifacts_and_markdown_rendering(tmp_path: Path) -> None:
    report = run_sovereign_os_v3_multi_agent_benchmark(
        seed=42, refutation_seed=137, num_tasks_per_workload=3, trials_per_task=3
    )
    json_path, md_path = write_sovereign_os_v3_multi_agent_artifacts(report, tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["report_digest"] == report["report_digest"]

    md = render_sovereign_os_v3_multi_agent_markdown(report)
    assert "Shared-Bus Sovereign-OS-v3" in md
    assert "Naive-Fanout" in md
    assert report["report_digest"] in md


def test_cli_v3_multi_agent_benchmark_subcommand(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_cli"
    rc = cli_main(
        [
            "v3-multi-agent-benchmark",
            "--seed",
            "42",
            "--refutation-seed",
            "137",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    json_path = out_dir / "sovereign_os_v3_multi_agent_benchmark.json"
    md_path = out_dir / "sovereign_os_v3_multi_agent_benchmark.md"
    assert json_path.is_file()
    assert md_path.is_file()
    digest = hashlib.sha256(json_path.read_bytes()).hexdigest()
    assert len(digest) == 64
