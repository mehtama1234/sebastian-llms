"""Tier 4 E2E realistic workloads & CLI subprocess demos for Project 4 (F17–F19).

Executes the Project 4 Inference & Serving Systems CLI demos (Roofline,
Radix KV Cache, Speculative Decoding / MTP) as real subprocesses and verifies
structured benchmark output.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier4


def test_p4_inference_systems_cli_demo(tmp_path: Path) -> None:
    """Project 4 CLI demo runs roofline, radix cache, and speculative benchmarks cleanly."""
    e2e.import_target("inference_systems_lab")

    proc = e2e.run_python_cli("inference_systems_lab.cli", args=["demo"], cwd=tmp_path, timeout=90)
    assert proc.returncode == 0, (
        f"CLI `python -m inference_systems_lab.cli demo` failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    stdout = proc.stdout.strip()
    assert len(stdout) > 0, "CLI `python -m inference_systems_lab.cli demo` produced empty stdout"
    lower = stdout.lower()
    assert any(kw in lower for kw in ("roofline", "prefill", "decode", "kv")), (
        f"Expected roofline/KV metrics in unified CLI stdout:\n{stdout}"
    )
    assert any(kw in lower for kw in ("radix", "prefix", "hit")), (
        f"Expected radix cache metrics in unified CLI stdout:\n{stdout}"
    )
    assert any(kw in lower for kw in ("speculative", "accept", "speedup", "mtp")), (
        f"Expected speculative decoding metrics in unified CLI stdout:\n{stdout}"
    )
