"""Tests for Sovereign Agent OS v7 Epoch 3 Dual-Channel Benchmark."""

from __future__ import annotations

from pathlib import Path

from safe_hpo.epoch3_benchmark import run_epoch3_benchmark


def test_epoch3_benchmark_deterministic_and_gate_passed(tmp_path: Path) -> None:
    r1 = run_epoch3_benchmark(seed=42, refutation_seed=137, output_dir=tmp_path)
    r2 = run_epoch3_benchmark(seed=42, refutation_seed=137)
    assert r1["report_sha256"] == r2["report_sha256"]
    assert r1["gate_passed"] is True
    assert r1["refutation_distinct"] is True
    assert (tmp_path / "epoch3_benchmark.json").is_file()
    assert (tmp_path / "epoch3_benchmark.md").is_file()

    p = r1["primary_run"]
    e3 = p["arms"]["Epoch3-Sovereign-v7"]
    e2 = p["arms"]["Epoch2-Sovereign-v6"]
    uncert = p["arms"]["EDG-Only-No-Cert"]

    assert e3["certified_omissions_verified"] is True
    assert e3["paradox_cleared"] is True
    assert e3["correct_but_unsafe"] == 0
    assert e3["mean_complete_task_tokens"] < e2["mean_complete_task_tokens"] * 0.5
    assert uncert["certified_omissions_verified"] is False
    assert uncert["correct_but_unsafe"] > 0

    r_novel = run_epoch3_benchmark(seed=999, refutation_seed=1001)
    assert r_novel["report_sha256"] != r1["report_sha256"]
