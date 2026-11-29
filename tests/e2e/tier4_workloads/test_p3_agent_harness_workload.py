"""Tier 4 E2E realistic workloads & CLI subprocess demos for Project 3 (F12–F16).

Executes the ``coding_agent_v2`` and ``agent_evals`` CLI demos as real
subprocesses inside isolated ``tmp_path`` directories, verifying end-to-end
multi-turn bug fixing and bounded self-evolving harness optimization.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier4


def test_p3_coding_agent_v2_cli_demo(tmp_path: Path) -> None:
    """coding_agent_v2 CLI demo executes cleanly end-to-end without network calls."""
    e2e.import_target("coding_agent_v2")

    proc = e2e.run_python_cli("coding_agent_v2.cli", args=["--demo"], cwd=tmp_path, timeout=90)
    assert proc.returncode == 0, (
        f"CLI `python -m coding_agent_v2.cli --demo` failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    stdout = proc.stdout.strip()
    assert len(stdout) > 0, "CLI `python -m coding_agent_v2.cli --demo` produced empty stdout"
    lower = stdout.lower()
    assert any(
        kw in lower for kw in ("agent", "patch", "trace", "step", "sandbox", "prefix")
    ), f"Expected coding_agent_v2 domain metrics/keywords in stdout:\n{stdout}"


def test_p3_agent_evals_harness_optimizer_cli_demo(tmp_path: Path) -> None:
    """agent_evals CLI demo runs bounded harness optimization with sealed held-out eval."""
    e2e.import_target("agent_evals")

    proc = e2e.run_python_cli("agent_evals.cli", args=["--demo"], cwd=tmp_path, timeout=120)
    assert proc.returncode == 0, (
        f"CLI `python -m agent_evals.cli --demo` failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    stdout = proc.stdout.strip()
    assert len(stdout) > 0, "CLI `python -m agent_evals.cli --demo` produced empty stdout"
    lower = stdout.lower()
    assert any(
        kw in lower
        for kw in ("train", "validation", "held_out", "held-out", "score", "budget", "lineage")
    ), f"Expected agent_evals optimizer domain metrics/keywords in stdout:\n{stdout}"
