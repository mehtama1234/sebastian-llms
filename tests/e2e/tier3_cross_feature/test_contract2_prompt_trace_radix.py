"""Tier 3 E2E Contract 2 tests: M3 coding_agent_v2 Prompt Traces -> M4 Radix KV Cache.

Exports Contract 2 JSON prompt traces in both ``prefix_stable`` and
``prefix_breaking`` layout modes from M3 ``coding_agent_v2``, validates every
record against the Contract 2 schema, ingests both into M4
``inference_systems_lab.radix_cache``, and verifies that ``prefix_stable``
achieves strictly higher cache hit rate and TTFT savings.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def _export_agent_prompt_traces(layout_mode: str, out_path: Path) -> list[dict[str, Any]]:
    """Export Contract 2 multi-turn prompt traces from coding_agent_v2."""
    models_mod = e2e.import_target("coding_agent_v2.models")
    prompt_mod = e2e.import_target("coding_agent_v2.prompting")

    tools = [
        models_mod.ToolSpec(name="list_files", kind="read", description="List files in workspace"),
        models_mod.ToolSpec(name="read_file", kind="read", description="Read a file in workspace"),
        models_mod.ToolSpec(name="apply_patch", kind="write", description="Apply a unified diff patch"),
        models_mod.ToolSpec(name="run_command", kind="test", description="Run pytest in isolated sandbox"),
    ]
    builder = prompt_mod.PromptBuilder(
        session_id=f"sess-{layout_mode}",
        system_prompt="You are a careful coding agent. Inspect files, apply minimal unified diffs, and verify with pytest.",
        tools=tools,
        repo_manifest="src/calc.py\ntests/test_calc.py\nREADME.md\npyproject.toml",
        layout_mode=layout_mode,
    )
    history: list[Any] = []
    for idx in range(6):
        history.append(models_mod.Message(role="user", content=f"Turn {idx}: inspect and fix bug in calc.py"))
        builder.build_turn(turn_index=idx, goal="Fix failing test in calc.py", task_class="fix", messages=history)
        history.append(models_mod.Message(role="assistant", content=f"Checked step {idx} and gathered diagnostics."))

    builder.write_prompt_trace(out_path)
    return json.loads(out_path.read_text(encoding="utf-8"))


def test_contract2_prefix_stable_beats_prefix_breaking_in_radix_cache(tmp_path: Path) -> None:
    """Contract 2: Exported prefix_stable traces achieve higher Radix hit rate & TTFT savings."""
    stable_path = tmp_path / "stable_traces.json"
    breaking_path = tmp_path / "breaking_traces.json"

    stable_records = _export_agent_prompt_traces("prefix_stable", stable_path)
    breaking_records = _export_agent_prompt_traces("prefix_breaking", breaking_path)

    assert len(stable_records) == 6
    assert len(breaking_records) == 6

    for rec in stable_records:
        errs = e2e.validate_contract2_prompt_trace_record(rec)
        assert not errs, f"Invalid Contract 2 stable record: {errs}"
        assert rec["layout_mode"] == "prefix_stable"

    for rec in breaking_records:
        errs = e2e.validate_contract2_prompt_trace_record(rec)
        assert not errs, f"Invalid Contract 2 breaking record: {errs}"
        assert rec["layout_mode"] == "prefix_breaking"

    radix_mod = e2e.import_target("inference_systems_lab.radix_cache")
    stable_traces = radix_mod.load_prompt_traces(stable_path)
    breaking_traces = radix_mod.load_prompt_traces(breaking_path)

    stable_metrics = radix_mod.benchmark_radix_workload(stable_traces)
    breaking_metrics = radix_mod.benchmark_radix_workload(breaking_traces)

    assert stable_metrics.prefix_hit_rate > breaking_metrics.prefix_hit_rate, (
        f"prefix_stable hit rate ({stable_metrics.prefix_hit_rate:.3f}) must strictly exceed "
        f"prefix_breaking hit rate ({breaking_metrics.prefix_hit_rate:.3f})"
    )
    assert stable_metrics.cached_ttft_s < breaking_metrics.cached_ttft_s, (
        f"prefix_stable TTFT ({stable_metrics.cached_ttft_s:.6f}s) must be lower than "
        f"prefix_breaking TTFT ({breaking_metrics.cached_ttft_s:.6f}s)"
    )
    assert stable_metrics.ttft_savings_pct > 0.0, (
        f"Expected positive TTFT savings, got {stable_metrics.ttft_savings_pct}"
    )
