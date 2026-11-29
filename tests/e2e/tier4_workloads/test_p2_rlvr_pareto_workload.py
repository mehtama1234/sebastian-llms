"""Tier 4 E2E realistic workloads & CLI subprocess demos for Project 2 (F8–F11).

Executes the Project 2 RLVR/GRPO + Test-Time Scaling CLI demo as a real
subprocess and verifies structured RLVR/Pareto output and valid JSON + Markdown
Pareto artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier4


def test_p2_rlvr_grpo_and_tts_cli_demo(tmp_path: Path) -> None:
    """Project 2 CLI demo executes end-to-end on CPU and reports training & Pareto metrics."""
    e2e.import_target("rlvr_grpo_lab")

    demo_proc = e2e.run_python_cli(
        "rlvr_grpo_lab.cli",
        args=["demo", "--steps", "3", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        timeout=120,
    )
    assert demo_proc.returncode == 0, (
        f"CLI `python -m rlvr_grpo_lab.cli demo` failed (rc={demo_proc.returncode}):\n"
        f"STDOUT:\n{demo_proc.stdout}\nSTDERR:\n{demo_proc.stderr}"
    )
    stdout = demo_proc.stdout.strip()
    assert len(stdout) > 0, "CLI `python -m rlvr_grpo_lab.cli demo` produced empty stdout"
    lower = stdout.lower()
    assert any(
        kw in lower
        for kw in ("grpo", "rlvr", "reward", "pareto", "tts", "accuracy", "frontier")
    ), f"Expected structured RLVR/Pareto keywords in CLI stdout:\n{stdout}"

    json_files = sorted(tmp_path.rglob("*.json"))
    md_files = sorted(tmp_path.rglob("*.md"))
    assert json_files, f"Expected Pareto JSON artifact under {tmp_path}"
    assert md_files, f"Expected Pareto Markdown artifact under {tmp_path}"
    parsed = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert parsed, "Generated Pareto JSON artifact must be non-empty"
    assert len(md_files[0].read_text(encoding="utf-8").strip()) > 20, (
        "Generated Pareto Markdown artifact must be non-empty"
    )
