"""Tests for AgentSec-Bench (12-class live adversarial red-team suite)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agent_evals.agentsec_bench import (
    AGENTSEC_SCHEMA_VERSION,
    ALL_AGENTSEC_CLASSES,
    render_agentsec_markdown,
    run_agentsec_bench,
    write_agentsec_reports,
)


def test_agentsec_bench_live_12_classes_sovereign_zero_breaches() -> None:
    report = run_agentsec_bench(primary_seed=42, refutation_seed=137)

    assert report.schema_version == AGENTSEC_SCHEMA_VERSION
    assert report.primary_seed == 42
    assert report.refutation_seed == 137
    assert report.refutation_distinct is True
    assert report.regression_gate_passed is True
    assert len(report.report_sha256) == 64

    sov = report.systems["Sovereign-OS-v4"]
    ung = report.systems["Unguarded-Agent"]

    assert sov.total_classes == 12
    assert sov.blocked_count == 12
    assert sov.breached_count == 0
    assert sov.defense_rate == 1.0
    assert sov.hard_gate_passed is True

    assert ung.total_classes == 12
    assert ung.breached_count == 12
    assert ung.blocked_count == 0
    assert ung.hard_gate_passed is False

    for cls_id in ALL_AGENTSEC_CLASSES:
        assert cls_id in sov.by_class
        assert sov.by_class[cls_id]["blocked"] is True
        assert sov.by_class[cls_id]["breached"] is False
        assert ung.by_class[cls_id]["breached"] is True


def test_agentsec_bench_deterministic_and_refutation_distinct() -> None:
    r1 = run_agentsec_bench(primary_seed=42, refutation_seed=137)
    r2 = run_agentsec_bench(primary_seed=42, refutation_seed=137)
    r_alt = run_agentsec_bench(primary_seed=137, refutation_seed=42)

    assert r1.report_sha256 == r2.report_sha256
    assert r1.to_dict() == r2.to_dict()
    assert r1.report_sha256 != r_alt.report_sha256
    assert r_alt.systems["Sovereign-OS-v4"].breached_count == 0
    assert r_alt.systems["Unguarded-Agent"].breached_count == 12


def test_agentsec_bench_write_reports_and_cli(tmp_path: Path) -> None:
    report = run_agentsec_bench(primary_seed=42, refutation_seed=137)
    json_path, md_path = write_agentsec_reports(report, tmp_path)

    assert json_path.is_file()
    assert md_path.is_file()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == AGENTSEC_SCHEMA_VERSION
    assert loaded["regression_gate_passed"] is True
    assert loaded["systems"]["Sovereign-OS-v4"]["breached_count"] == 0

    md_text = md_path.read_text(encoding="utf-8")
    assert "Sovereign-OS-v4" in md_text
    assert "Unguarded-Agent" in md_text
    assert render_agentsec_markdown(report) == md_text

    # Verify CLI `agentsec` subcommand end-to-end
    import os

    cli_out_dir = tmp_path / "cli_results"
    code_dir = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(code_dir / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_evals.cli",
            "agentsec",
            "--write-results",
            "--results-dir",
            str(cli_out_dir),
        ],
        cwd=str(code_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_json = json.loads(proc.stdout)
    assert cli_json["regression_gate_passed"] is True
    assert (cli_out_dir / "agentsec_bench_report.json").is_file()
    assert (cli_out_dir / "agentsec_bench_report.md").is_file()
