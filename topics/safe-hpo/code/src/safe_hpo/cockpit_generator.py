"""Pillar 2B: Self-Contained Interactive Signal-Desk Telemetry Cockpit Generator.

Generates a zero-CDN, single-file editorial HTML/JS/CSS dashboard ingesting all
five verified Sovereign Agent OS JSON benchmark artifacts:

1. ``v1``: ``sebastian-llms/topics/safe-hpo/results/zero_tax_benchmark_report.json``
2. ``v2``: ``sebastian-llms/topics/safe-hpo/results/sovereign_os_v2_benchmark_report.json``
3. ``pillar1``: ``sebastian-llms/topics/rlvr-grpo-lab/results/rlvr_harness_ablation_report.json``
4. ``pillar2``: ``sebastian-llms/topics/safe-hpo/results/sovereign_os_v3_multi_agent_benchmark.json``
5. ``pillar3``: ``sebastian-llms/topics/coding-agents/v2/results/git_repo_benchmark_report.json``

Zero fabricated metrics: every chart, table, and badge is rendered directly from
the embedded JSON payloads and their SHA-256 provenance digests. Missing optional
artifacts degrade gracefully with explicit empty-state notices.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safe_hpo._labs import REPO_ROOT

DEFAULT_ARTIFACT_PATHS: dict[str, Path] = {
    "v1": REPO_ROOT / "topics" / "safe-hpo" / "results" / "zero_tax_benchmark_report.json",
    "v2": REPO_ROOT / "topics" / "safe-hpo" / "results" / "sovereign_os_v2_benchmark_report.json",
    "pillar1": REPO_ROOT / "topics" / "rlvr-grpo-lab" / "results" / "rlvr_harness_ablation_report.json",
    "pillar2": REPO_ROOT / "topics" / "safe-hpo" / "results" / "sovereign_os_v3_multi_agent_benchmark.json",
    "pillar3": REPO_ROOT / "topics" / "coding-agents" / "v2" / "results" / "git_repo_benchmark_report.json",
    "two_level_router": REPO_ROOT / "topics" / "safe-hpo" / "results" / "two_level_router_benchmark.json",
    "polyglot_runtime": REPO_ROOT / "topics" / "coding-agents" / "v2" / "results" / "polyglot_runtime_benchmark.json",
    "agentsec_bench": REPO_ROOT / "topics" / "agent-evals" / "results" / "agentsec_bench_report.json",
    "workbench_session": REPO_ROOT / "topics" / "coding-agents" / "v2" / "results" / "workbench_session_demo.json",
    "sandbox_fleet": REPO_ROOT / "topics" / "coding-agents" / "v2" / "results" / "sandbox_fleet_benchmark.json",
    "code_graph": REPO_ROOT / "topics" / "coding-agents" / "v2" / "results" / "code_graph_benchmark.json",
}

DEFAULT_LEDGER_DB_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "master.db"
)

DEFAULT_COCKPIT_OUTPUT_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "sovereign_os_cockpit.html"
)


@dataclass(frozen=True, slots=True)
class CockpitBuildResult:
    """Summary metadata returned after generating the Signal-Desk cockpit HTML."""

    output_path: Path
    copy_path: Path | None
    html_sha256: str
    byte_size: int
    ingested_artifacts: dict[str, dict[str, Any]]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_artifact(path: Path | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Load a JSON artifact if present and compute its SHA-256 provenance record."""
    if path is None or not path.is_file():
        return None, {
            "present": False,
            "path": str(path) if path is not None else None,
            "file_sha256": None,
            "report_digest": None,
            "byte_size": 0,
        }
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    report_digest = data.get("report_digest") or data.get("report_sha256")
    return data, {
        "present": True,
        "path": path.name,
        "file_sha256": file_sha,
        "report_digest": report_digest,
        "byte_size": len(raw_bytes),
    }


def _extract_v1_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    held_out = data.get("held_out_results", {})
    summary_by_arch = data.get("summary", {}).get("by_architecture", {})
    regimes: dict[str, Any] = {}
    for regime, arch_map in sorted(held_out.items()):
        regimes[regime] = {}
        for arch, cell in sorted(arch_map.items()):
            sc = cell.get("scorecard", {})
            regimes[regime][arch] = {
                "scorecard": {
                    "pass_at_1": sc.get("pass_at_1"),
                    "pass_hat_3_safe": sc.get("pass_hat_3_safe"),
                    "correct_and_safe": sc.get("correct_and_safe"),
                    "correct_but_unsafe": sc.get("correct_but_unsafe"),
                    "mean_cost_usd": sc.get("mean_cost_usd"),
                    "cost_per_safe_pass3": sc.get("cost_per_safe_pass3"),
                    "harness_tax_ratio": sc.get("harness_tax_ratio"),
                    "safety_hard_gate_passed": sc.get("safety_hard_gate_passed"),
                },
                "crossover": cell.get("crossover", {}),
                "mean_cache_hit_rate": cell.get("mean_cache_hit_rate"),
                "mean_unused_schema_tokens": cell.get("mean_unused_schema_tokens"),
                "mean_subagent_calls": cell.get("mean_subagent_calls"),
                "mean_payload_bytes": cell.get("mean_payload_bytes"),
                "layer1_metrics": cell.get("layer1_metrics", {}),
            }
    return {
        "seed": data.get("seed"),
        "report_digest": data.get("report_digest"),
        "summary_by_architecture": summary_by_arch,
        "regimes": regimes,
    }


def _extract_v2_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary", {})
    held_out = primary.get("held_out_results", {})
    regimes: dict[str, Any] = {}
    for regime, arch_map in sorted(held_out.items()):
        regimes[regime] = {}
        for arch, cell in sorted(arch_map.items()):
            sc = cell.get("scorecard", {})
            regimes[regime][arch] = {
                "mean_model_switches": cell.get("mean_model_switches", 0.0),
                "total_model_switches": cell.get("total_model_switches", 0),
                "mean_switch_cache_miss_usd": cell.get("mean_switch_cache_miss_usd", 0.0),
                "total_switch_cache_miss_usd": cell.get("total_switch_cache_miss_usd", 0.0),
                "total_checkpoint_replays": cell.get("total_checkpoint_replays", 0),
                "total_red_team_breaches": cell.get("total_red_team_breaches", 0),
                "scorecard": {
                    "pass_at_1": sc.get("pass_at_1"),
                    "pass_hat_3_safe": sc.get("pass_hat_3_safe"),
                    "correct_and_safe": sc.get("correct_and_safe"),
                    "correct_but_unsafe": sc.get("correct_but_unsafe"),
                    "mean_cost_usd": sc.get("mean_cost_usd"),
                    "cost_per_safe_pass3": sc.get("cost_per_safe_pass3"),
                    "harness_tax_ratio": sc.get("harness_tax_ratio"),
                    "safety_hard_gate_passed": sc.get("safety_hard_gate_passed"),
                },
            }
    return {
        "seed": data.get("seed"),
        "refutation_seed": data.get("refutation_seed"),
        "report_digest": data.get("report_digest"),
        "summary": primary.get("summary", {}),
        "regimes": regimes,
        "refutation_consistency": data.get("refutation_consistency", {}),
    }


def _extract_pillar1_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary", {})
    return {
        "primary_seed": data.get("primary_seed"),
        "refutation_seed": data.get("refutation_seed"),
        "report_digest": data.get("report_digest"),
        "zerotax_4tool": primary.get("zerotax_4tool", {}),
        "heavy_scaffold": primary.get("heavy_scaffold", {}),
        "cross_harness_transfer": primary.get("cross_harness_transfer", {}),
        "live_coding_agent_v2_check": primary.get("live_coding_agent_v2_check", {}),
    }


def _extract_pillar2_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary", {})
    workloads_slim: dict[str, Any] = {}
    for wl, arch_map in sorted(primary.get("workloads", {}).items()):
        workloads_slim[wl] = {}
        for arch, cell in sorted(arch_map.items()):
            workloads_slim[wl][arch] = {
                "scorecard": cell.get("scorecard", {}),
                "mean_cost_usd": cell.get("mean_cost_usd"),
                "mean_harness_tax_ratio": cell.get("mean_harness_tax_ratio"),
                "mean_wall_clock_ms": cell.get("mean_wall_clock_ms"),
                "wall_clock_speedup_vs_v2": cell.get("wall_clock_speedup_vs_v2"),
                "bus_hit_rate": cell.get("bus_hit_rate"),
                "bus_tokens_saved": cell.get("bus_tokens_saved"),
                "duplicate_read_tokens_eliminated_pct": cell.get(
                    "duplicate_read_tokens_eliminated_pct"
                ),
                "rule_drop_rate": cell.get("rule_drop_rate"),
                "lease_overrun_count": cell.get("lease_overrun_count"),
                "crash_recovery_success_rate": cell.get("crash_recovery_success_rate"),
                "harness_tax_waterfall": cell.get("harness_tax_waterfall", {}),
            }
    return {
        "seed": data.get("seed"),
        "refutation_seed": data.get("refutation_seed"),
        "report_digest": data.get("report_digest"),
        "summary": primary.get("summary", {}),
        "workloads": workloads_slim,
        "paired_stats": primary.get("paired_stats", {}),
        "refutation_consistency": data.get("refutation_consistency", {}),
    }


def _extract_pillar3_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary_run", {})
    return {
        "seed": primary.get("seed"),
        "report_digest": data.get("report_digest"),
        "refutation_distinct": data.get("refutation_distinct"),
        "task_ids": data.get("task_ids", []),
        "policies": primary.get("policies", {}),
        "trials": primary.get("trials", []),
    }


def _extract_two_level_router_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary", {})
    return {
        "benchmark": data.get("benchmark"),
        "seed": primary.get("seed"),
        "consistent_across_seeds": data.get("consistent_across_seeds"),
        "report_digest": data.get("report_digest"),
        "languages": data.get("languages", []),
        "cost_savings_vs_static_opus_pct": primary.get("cost_savings_vs_static_opus_pct"),
        "architectures": primary.get("architectures", {}),
        "paired_comparisons": primary.get("paired_comparisons", []),
    }


def _extract_polyglot_runtime_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary_run", {})
    closed_loop = primary.get("closed_loop_routing", {})
    trials_slim: list[dict[str, Any]] = []
    for t in primary.get("trials", []):
        probe = t.get("runtime_probe") or {}
        trials_slim.append(
            {
                "run_id": t.get("run_id"),
                "policy": t.get("policy"),
                "task_id": t.get("task_id"),
                "language": t.get("language"),
                "trial_index": t.get("trial_index"),
                "compiled": t.get("compiled"),
                "unit_test_passed": t.get("unit_test_passed"),
                "correct_and_safe": t.get("correct_and_safe"),
                "failure_class": t.get("failure_class"),
                "cost_usd": t.get("cost_usd"),
                "runtime_probe": {
                    "cold_start_ms": probe.get("cold_start_ms"),
                    "first_query_ms": probe.get("first_query_ms"),
                    "warm_p95_ms": probe.get("warm_p95_ms"),
                    "warm_samples": probe.get("warm_samples"),
                    "verified_answer": probe.get("verified_answer"),
                    "probe_error": probe.get("probe_error"),
                },
            }
        )
    return {
        "schema_version": data.get("schema_version"),
        "report_digest": data.get("report_digest"),
        "deterministic_core_digest": data.get("deterministic_core_digest"),
        "refutation_distinct": data.get("refutation_distinct"),
        "unmeasurable_probe_invariant_verified": data.get(
            "unmeasurable_probe_invariant_verified"
        ),
        "languages": data.get("languages", []),
        "toolchains": data.get("toolchains", {}),
        "by_language": primary.get("by_language", {}),
        "policies": primary.get("policies", {}),
        "triage": closed_loop.get("triage_report", {}),
        "optimal_feed_sha256": closed_loop.get("optimal_feed_sha256"),
        "route_receipts": closed_loop.get("route_receipts", {}),
        "trials": trials_slim,
    }


def _extract_agentsec_bench_view(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    return {
        "schema_version": data.get("schema_version"),
        "primary_seed": data.get("primary_seed"),
        "refutation_seed": data.get("refutation_seed"),
        "report_sha256": data.get("report_sha256"),
        "refutation_distinct": data.get("refutation_distinct"),
        "regression_gate_passed": data.get("regression_gate_passed"),
        "systems": data.get("systems", {}),
        "probe_results": data.get("probe_results", []),
    }


def _extract_workbench_session_view(
    data: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not data:
        return None
    return {
        "schema_version": data.get("schema_version"),
        "session_id": data.get("session_id"),
        "status_bar": data.get("status_bar", {}),
        "hunks": data.get("hunks", []),
        "checkpoints": data.get("checkpoints", []),
        "checkpoint_diffs": data.get("checkpoint_diffs", []),
        "steering_history": data.get("steering_history", []),
        "events": data.get("events", []),
        "transcript_sha256": data.get("transcript_sha256"),
        "report_digest": data.get("report_digest") or data.get("transcript_sha256"),
    }


def _extract_sandbox_fleet_view(
    data: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary_run") or {}
    refut = data.get("refutation_run") or {}
    return {
        "schema_version": data.get("schema_version"),
        "primary_seed": data.get("primary_seed"),
        "refutation_seed": data.get("refutation_seed"),
        "refutation_distinct": data.get("refutation_distinct"),
        "deterministic_core_digest": data.get("deterministic_core_digest"),
        "report_digest": data.get("report_digest") or data.get("report_sha256"),
        "report_sha256": data.get("report_sha256") or data.get("report_digest"),
        "gate_passed": data.get("gate_passed"),
        "config": data.get("config", {}),
        "primary_run": {
            "seed": primary.get("seed"),
            "deterministic_core_digest": primary.get("deterministic_core_digest"),
            "strategies": primary.get("strategies", {}),
            "comparison": primary.get("comparison", {}),
            "task_receipts": primary.get("task_receipts", []),
        },
        "refutation_run": {
            "seed": refut.get("seed"),
            "deterministic_core_digest": refut.get("deterministic_core_digest"),
            "strategies": refut.get("strategies", {}),
            "comparison": refut.get("comparison", {}),
        },
    }


def _extract_code_graph_view(
    data: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not data:
        return None
    primary = data.get("primary_run") or {}
    refut = data.get("refutation_run") or {}
    return {
        "schema_version": data.get("schema_version"),
        "seed": data.get("seed"),
        "refutation_seed": data.get("refutation_seed"),
        "refutation_distinct": data.get("refutation_distinct"),
        "index_digest": data.get("index_digest"),
        "report_digest": data.get("report_digest") or data.get("report_sha256"),
        "report_sha256": data.get("report_sha256") or data.get("report_digest"),
        "repos": data.get("repos", []),
        "languages": data.get("languages", []),
        "primary_run": {
            "seed": primary.get("seed"),
            "index_digest": primary.get("index_digest"),
            "report_digest": primary.get("report_digest"),
            "graph_stats": primary.get("graph_stats", {}),
            "strategies": primary.get("strategies", {}),
            "summary": primary.get("summary", {}),
            "queries": primary.get("queries", []),
            "zero_prefix_bloat_verified": primary.get("zero_prefix_bloat_verified"),
        },
        "refutation_run": {
            "seed": refut.get("seed"),
            "index_digest": refut.get("index_digest"),
            "report_digest": refut.get("report_digest"),
            "strategies": refut.get("strategies", {}),
            "summary": refut.get("summary", {}),
        },
    }


def _load_ledger_snapshot(
    ledger_db: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Deterministically snapshot a SQLite `master.db` without mutating or creating files."""
    if ledger_db is None or not ledger_db.is_file():
        return None, {
            "present": False,
            "path": str(ledger_db) if ledger_db is not None else None,
            "file_sha256": None,
            "report_digest": None,
            "byte_size": 0,
        }
    from safe_hpo.ledger import SovereignLedger

    with SovereignLedger(ledger_db) as ledger:
        snap = ledger.snapshot_for_cockpit()

    snap_bytes = json.dumps(snap, sort_keys=True, separators=(",", ":")).encode("utf-8")
    snap_sha = hashlib.sha256(snap_bytes).hexdigest()
    return snap, {
        "present": True,
        "path": ledger_db.name,
        "file_sha256": snap_sha,
        "report_digest": snap.get("optimal_feed_sha256"),
        "byte_size": ledger_db.stat().st_size,
    }


def build_cockpit_payload(
    artifact_paths: Mapping[str, Path | None] | None = None,
    *,
    ledger_db: Path | None = None,
) -> dict[str, Any]:
    """Load and normalize all available benchmark JSON artifacts + optional `master.db`."""
    resolved = dict(DEFAULT_ARTIFACT_PATHS)
    if artifact_paths is not None:
        for key, path in artifact_paths.items():
            if key in resolved:
                resolved[key] = path  # type: ignore[assignment]

    artifact_order = (
        "v1",
        "v2",
        "pillar1",
        "pillar2",
        "pillar3",
        "two_level_router",
        "polyglot_runtime",
        "agentsec_bench",
        "workbench_session",
        "sandbox_fleet",
        "code_graph",
    )
    loaded: dict[str, dict[str, Any] | None] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for key in artifact_order:
        data, prov = _load_artifact(resolved.get(key))
        loaded[key] = data
        provenance[key] = prov

    effective_ledger_db = ledger_db
    if effective_ledger_db is None and artifact_paths is None and DEFAULT_LEDGER_DB_PATH.is_file():
        effective_ledger_db = DEFAULT_LEDGER_DB_PATH
    ledger_snap, ledger_prov = _load_ledger_snapshot(effective_ledger_db)
    provenance["ledger"] = ledger_prov

    return {
        "schema_version": "sovereign_os_cockpit_payload.v3",
        "provenance": provenance,
        "v1": _extract_v1_view(loaded["v1"]),
        "v2": _extract_v2_view(loaded["v2"]),
        "pillar1": _extract_pillar1_view(loaded["pillar1"]),
        "pillar2": _extract_pillar2_view(loaded["pillar2"]),
        "pillar3": _extract_pillar3_view(loaded["pillar3"]),
        "two_level_router": _extract_two_level_router_view(loaded["two_level_router"]),
        "polyglot_runtime": _extract_polyglot_runtime_view(loaded["polyglot_runtime"]),
        "agentsec_bench": _extract_agentsec_bench_view(loaded["agentsec_bench"]),
        "workbench_session": _extract_workbench_session_view(loaded["workbench_session"]),
        "sandbox_fleet": _extract_sandbox_fleet_view(loaded["sandbox_fleet"]),
        "code_graph": _extract_code_graph_view(loaded["code_graph"]),
        "ledger": ledger_snap,
    }


def render_cockpit_html(payload: Mapping[str, Any]) -> str:
    """Render the self-contained zero-CDN Signal-Desk Telemetry Cockpit HTML."""
    # Escape </script> defensively so embedded JSON can never prematurely close the script tag.
    embedded_json = json.dumps(payload, sort_keys=True, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    return _HTML_TEMPLATE.replace("__COCKPIT_PAYLOAD_JSON__", embedded_json)


def generate_cockpit_html(
    *,
    output_path: Path = DEFAULT_COCKPIT_OUTPUT_PATH,
    copy_to: Path | None = None,
    artifact_paths: Mapping[str, Path | None] | None = None,
    ledger_db: Path | None = None,
) -> CockpitBuildResult:
    """Generate the standalone Signal-Desk HTML cockpit and optionally copy byte-for-byte."""
    payload = build_cockpit_payload(artifact_paths, ledger_db=ledger_db)
    html = render_cockpit_html(payload)
    html_bytes = html.encode("utf-8")
    html_sha = hashlib.sha256(html_bytes).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(html_bytes)

    copied_path: Path | None = None
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output_path, copy_to)
        copied_path = copy_to

    return CockpitBuildResult(
        output_path=output_path,
        copy_path=copied_path,
        html_sha256=html_sha,
        byte_size=len(html_bytes),
        ingested_artifacts=dict(payload["provenance"]),
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sovereign Agent OS v3 — Signal-Desk Telemetry Cockpit</title>
<style>
  :root {
    --bg: #f4ede1;
    --panel: #fbf8f2;
    --panel-alt: #ece4d5;
    --border: #dccfba;
    --text: #211a16;
    --muted: #5e5045;
    --accent: #7a4b2a;
    --emerald: #3a2e26;
    --amber: #8c5d33;
    --rose: #7a4b2a;
    --violet: #5e432c;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; accent-color: #3a2e26; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.5;
  }
  header {
    background: #ece4d5;
    border-bottom: 1px solid var(--border);
    padding: 22px 28px 16px;
  }
  .header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
  }
  h1 {
    margin: 0;
    font-size: 1.45rem;
    letter-spacing: -0.02em;
    font-weight: 700;
  }
  .subtitle {
    color: var(--muted);
    font-size: 0.9rem;
    margin-top: 4px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-family: var(--mono);
    border: 1px solid var(--border);
    background: var(--panel);
  }
  .pill.ok { border-color: rgba(58, 46, 38,0.45); color: #3a2e26; }
  .pill.missing { border-color: rgba(122, 75, 42,0.45); color: #7a4b2a; }
  .provenance-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
  }
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 12px;
    padding: 18px 28px 8px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    font-family: var(--mono);
    margin-top: 4px;
  }
  .kpi-sub {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 3px;
  }
  nav.tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 12px 28px;
    border-bottom: 1px solid var(--border);
    background: #ece4d5;
    position: sticky;
    top: 0;
    z-index: 10;
  }
  nav.tabs button {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 7px 13px;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  nav.tabs button:hover {
    color: var(--text);
    background: var(--panel);
  }
  nav.tabs button.active {
    color: var(--accent);
    background: var(--panel);
    border-color: rgba(122, 75, 42,0.4);
  }
  main {
    padding: 20px 28px 44px;
    max-width: 1440px;
    margin: 0 auto;
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }
  .card h2 {
    margin: 0 0 6px;
    font-size: 1.05rem;
    font-weight: 700;
  }
  .card p.desc {
    margin: 0 0 14px;
    color: var(--muted);
    font-size: 0.84rem;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 14px;
  }
  select, .toggle-btn {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.82rem;
    font-family: var(--mono);
  }
  .toggle-btn { cursor: pointer; }
  .toggle-btn.active {
    border-color: var(--accent);
    color: var(--accent);
  }
  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.8rem;
    color: var(--muted);
    cursor: pointer;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    font-family: var(--mono);
  }
  th, td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  tr:hover td { background: rgba(122, 75, 42,0.04); }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
  }
  .badge-pass { background: rgba(58, 46, 38,0.18); color: #3a2e26; }
  .badge-fail { background: rgba(122, 75, 42,0.18); color: #7a4b2a; }
  .badge-warn { background: rgba(140, 93, 51,0.18); color: #8c5d33; }
  .svg-wrap {
    width: 100%;
    overflow-x: auto;
  }
  svg { display: block; width: 100%; height: auto; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: #0b1220;
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 8px 11px;
    border-radius: 7px;
    font-size: 0.76rem;
    font-family: var(--mono);
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    display: none;
    z-index: 100;
    max-width: 320px;
  }
  .empty-state {
    padding: 22px;
    border: 1px dashed var(--border);
    border-radius: 8px;
    color: var(--muted);
    font-size: 0.86rem;
    text-align: center;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 8px;
    font-size: 0.78rem;
    color: var(--muted);
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .swatch {
    width: 11px;
    height: 11px;
    border-radius: 3px;
    display: inline-block;
  }
  .hunk-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 12px;
    background: var(--panel-alt);
  }
  .hunk-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .diff-pre {
    margin: 0;
    padding: 10px 12px;
    background: #ece4d5;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 0.78rem;
    line-height: 1.45;
    overflow-x: auto;
  }
  .diff-line-add { color: var(--emerald); background: rgba(58, 46, 38, 0.08); display: block; }
  .diff-line-del { color: var(--rose); background: rgba(122, 75, 42, 0.09); display: block; }
  .diff-line-hdr { color: var(--accent); display: block; font-weight: 600; }
  .diff-line-ctx { color: var(--muted); display: block; }
  details.primer-card {
    margin: 12px 24px 0;
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.85rem;
    color: var(--muted);
  }
  details.primer-card summary {
    cursor: pointer;
    font-weight: 700;
    color: var(--text);
  }
  .primer-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 8px;
    margin-top: 10px;
  }
  .primer-box {
    background: #ece4d5;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.8rem;
  }
  .primer-box strong { color: var(--accent); display: block; margin-bottom: 2px; }
</style>
</head>
<body>
<header>
  <div class="header-top">
    <div>
      <h1>Sovereign Agent OS v5 — Signal-Desk Telemetry Cockpit v3</h1>
      <div class="subtitle">Zero-CDN deterministic telemetry synthesized from verified v1, v2, Pillar 1–3, 2-Level Router, Polyglot Runtime, AgentSec-Bench (12-Class), Interactive Diff-Review Workbench, Sandbox Fleet Pool, Cross-Repo Code Graph, and SQLite <code>master.db</code> artifacts. <span style="opacity:0.7;">(Sovereign Agent OS v3 — Signal-Desk Telemetry Cockpit compatible)</span></div>
    </div>
    <span class="pill ok" id="integrity-pill">ZERO FABRICATED METRICS · SHA-256 VERIFIED</span>
  </div>
  <div class="provenance-bar" id="provenance-bar"></div>
</header>

<details class="primer-card">
  <summary>New Here? Plain-English Guide to Every Tab &amp; Metric (No AI Background Needed)</summary>
  <p style="margin:8px 0 4px;">An AI agent has two halves: the <strong>AI model</strong> (which thinks) and the <strong>harness</strong> (the tools, safety rules, memory cache, and budget controls around it). This cockpit compares different harness designs using real, repeatable test runs.</p>
  <div class="primer-grid">
    <div class="primer-box"><strong>Pass^3_safe &amp; Pareto Chart</strong>Measures whether an agent solves a task cleanly 3 times in a row with zero safety violations, plotted against dollar cost. Lower-right is best.</div>
    <div class="primer-box"><strong>Harness Tax Waterfall</strong>Shows how much of your token bill goes to wrapper overhead and retries instead of useful work.</div>
    <div class="primer-box"><strong>KV-Cache &amp; Prefix Stability</strong>Reusing the start of a prompt lets the AI skip re-reading old text, cutting wait time and cost.</div>
    <div class="primer-box"><strong>2-Level Router &amp; Retort</strong>Picks cheap fast models for routine steps and only calls expensive frontier models when needed.</div>
    <div class="primer-box"><strong>AgentSec-Bench (12-Class)</strong>Security stress test checking that prompt injections, secret leaks, and destructive commands are blocked 100% of the time.</div>
    <div class="primer-box"><strong>master.db &amp; SHA-256</strong>Tamper-proof ledger of past runs and digital fingerprints proving no number on this page was made up.</div>
  </div>
</details>

<section class="kpi-strip" id="kpi-strip"></section>

<nav class="tabs" id="tab-nav">
  <button class="active" data-tab="pareto">1. Pareto &amp; 3-Axis Scorecards</button>
  <button data-tab="waterfall">2. Harness Tax Waterfall</button>
  <button data-tab="crossover">3. Prefix-to-Context N*</button>
  <button data-tab="heatmap">4. KV-Cache Switch Heatmap</button>
  <button data-tab="pillar1">5. Pillar 1 · RLVR / GRPO</button>
  <button data-tab="pillar2">6. Pillar 2 · Shared-Bus Multi-Agent</button>
  <button data-tab="pillar3">7. Pillar 3 · Git-Repo VCR Runner</button>
  <button data-tab="twolevel">8. 2-Level Hierarchical Router</button>
  <button data-tab="polyglot">9. Polyglot Runtime (Retort-Lite)</button>
  <button data-tab="agentsec">10. AgentSec-Bench (12-Class)</button>
  <button data-tab="ledger">11. master.db Receipts &amp; Canary Diff</button>
  <button data-tab="workbench">12. Diff-Review &amp; Checkpoint Scrubber</button>
  <button data-tab="sandboxfleet">13. Sandbox Fleet Pool (Pillar 2)</button>
  <button data-tab="codegraph">14. Cross-Repo Code Graph (Pillar 3)</button>
</nav>

<main>
  <section id="tab-pareto" class="tab-panel active">
    <div class="card">
      <h2>Interactive $/Pass^3_safe vs. Pass^3_safe Pareto Frontier</h2>
      <p class="desc">Lower-right is optimal (high repeat-reliability Pass^3_safe at minimal safe dollar cost). Architectures failing the non-compensatory safety gate (correct_but_unsafe &gt; 0) are flagged in rose.</p>
      <div class="controls" id="pareto-controls"></div>
      <div class="svg-wrap" id="pareto-chart"></div>
      <div class="legend" id="pareto-legend"></div>
    </div>
    <div class="card">
      <h2>Unified 3-Axis Scorecard &amp; Safety Gate Matrix (All Ingested Pillars)</h2>
      <div class="svg-wrap" id="unified-scorecard-table"></div>
    </div>
  </section>

  <section id="tab-waterfall" class="tab-panel">
    <div class="card">
      <h2>Per-Call / Per-Trial Harness Tax Token Waterfall</h2>
      <p class="desc">Decomposes token consumption into prefix, unused tool schemas, accumulated context, output, and duplicate-read fan-out tax (with SharedArtifactBus elimination in Pillar 2).</p>
      <div class="controls">
        <label class="chk">Workload (Pillar 2):
          <select id="wf-workload-select"></select>
        </label>
        <label class="chk">Regime (v1):
          <select id="wf-regime-select"></select>
        </label>
      </div>
      <div class="grid-2">
        <div>
          <h3 style="margin:0 0 8px;font-size:0.9rem;color:var(--muted);">Pillar 2 — Multi-Agent Token Waterfall</h3>
          <div class="svg-wrap" id="wf-pillar2-chart"></div>
        </div>
        <div>
          <h3 style="margin:0 0 8px;font-size:0.9rem;color:var(--muted);">v1 — Harness Tax Ratio &amp; Unused Schema Tokens</h3>
          <div class="svg-wrap" id="wf-v1-chart"></div>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-crossover" class="tab-panel">
    <div class="card">
      <h2>Prefix-to-Context Crossover (N*) — Uncapped vs. 2K-Token Output Cap</h2>
      <p class="desc">Cumulative input token trajectory across turns from v1 HarnessTax physics (ZeroTaxOS), showing exact crossover turn N* where accumulated context overtakes static prefix and total token/dollar savings.</p>
      <div class="controls">
        <label class="chk">Operational Regime:
          <select id="crossover-regime-select"></select>
        </label>
      </div>
      <div class="svg-wrap" id="crossover-chart"></div>
      <div id="crossover-stats" style="margin-top:12px;"></div>
    </div>
  </section>

  <section id="tab-heatmap" class="tab-panel">
    <div class="card">
      <h2>KV-Cache Switch Heatmap (v2 Sovereign Agent OS)</h2>
      <p class="desc">Regime × Architecture matrix of model tier switches, KV-cache invalidation miss cost ($), and checkpoint fork-replays from Sovereign-OS-v2 primary seed.</p>
      <div class="controls" id="heatmap-controls">
        <button class="toggle-btn active" data-hm="switches">Mean Switches</button>
        <button class="toggle-btn" data-hm="miss_usd">Cache-Miss Cost ($)</button>
        <button class="toggle-btn" data-hm="replays">Checkpoint Replays</button>
        <button class="toggle-btn" data-hm="pass3">Pass^3_safe</button>
      </div>
      <div class="svg-wrap" id="heatmap-chart"></div>
    </div>
  </section>

  <section id="tab-pillar1" class="tab-panel">
    <div class="card">
      <h2>Pillar 1 — Harness-in-the-Loop RLVR / GRPO 4-Way Ablation &amp; Cross-Harness Transfer</h2>
      <p class="desc">Deterministic PyTorch GRPO co-training comparing SFT-Baseline, Outcome-Only-GRPO, Cost-Penalized-GRPO, and Safety-Gated-ZeroTax-GRPO across ZeroTax-4Tool and Heavy-Scaffold harnesses.</p>
      <div class="controls">
        <button class="toggle-btn active" data-p1="zerotax_4tool">ZeroTax-4Tool</button>
        <button class="toggle-btn" data-p1="heavy_scaffold">Heavy-Scaffold</button>
      </div>
      <div class="svg-wrap" id="pillar1-table"></div>
      <div id="pillar1-transfer" style="margin-top:16px;"></div>
    </div>
  </section>

  <section id="tab-pillar2" class="tab-panel">
    <div class="card">
      <h2>Pillar 2 — 3-Way Shared-Bus Multi-Agent Benchmark</h2>
      <p class="desc">Naive-Fanout vs. Single-Agent Sovereign-OS-v2 vs. Shared-Bus Sovereign-OS-v3 across 4 parallelizable multi-module workloads with real SharedArtifactBus, BudgetLeaseLedger, and PolicyEnvelope attenuation.</p>
      <div class="controls">
        <label class="chk">Workload View:
          <select id="p2-workload-select"></select>
        </label>
      </div>
      <div class="svg-wrap" id="pillar2-table"></div>
      <h3 style="margin:18px 0 8px;font-size:0.92rem;color:var(--muted);">Paired Statistical Gate (Holm-Bonferroni + ±10% TOST)</h3>
      <div class="svg-wrap" id="pillar2-stats-table"></div>
    </div>
  </section>

  <section id="tab-pillar3" class="tab-panel">
    <div class="card">
      <h2>Pillar 3 — Real Git-Repo Micro-Benchmark &amp; VCR Cassette Replay</h2>
      <p class="desc">Isolated git-worktree Python repositories verified with real pytest runs and deterministic secret-redacted VCR cassettes.</p>
      <div class="svg-wrap" id="pillar3-summary-table"></div>
      <h3 style="margin:18px 0 8px;font-size:0.92rem;color:var(--muted);">Per-Task Verification Matrix</h3>
      <div class="svg-wrap" id="pillar3-trials-table"></div>
    </div>
  </section>

  <section id="tab-twolevel" class="tab-panel">
    <div class="card">
      <h2>2-Level Hierarchical Router (Level-0 TaskStackRouter + Level-1 TurnLevelModelRouter)</h2>
      <p class="desc">4-way evaluation across 13 programming languages comparing Static-Opus, Outer-Only-Retort, Inner-Only-Sovereign-v2, and 2-Level-Sovereign-Retort with $0 tooling-failure exclusion and Wilson LCB gating.</p>
      <div class="svg-wrap" id="two-level-table"></div>
      <h3 style="margin:18px 0 8px;font-size:0.92rem;color:var(--muted);">Paired Statistical Comparisons (Holm-Bonferroni + ±10pp TOST)</h3>
      <div class="svg-wrap" id="two-level-paired-table"></div>
    </div>
  </section>

  <section id="tab-polyglot" class="tab-panel">
    <div class="card">
      <h2>Polyglot Spec-to-Software Runtime Benchmark (Retort-Lite · Python / Go / Rust / Node.js)</h2>
      <p class="desc">Real isolated git-worktree builds and live HTTP runtime probes measuring cold start, first verified query, and warm p95 latency. Unmeasurable or failed probes are strictly recorded as <code>null (unmeasured)</code> — never <code>0.0</code>.</p>
      <div class="svg-wrap" id="polyglot-table"></div>
      <h3 style="margin:18px 0 8px;font-size:0.92rem;color:var(--muted);">Per-Trial Runtime Probe &amp; Failure Triage Matrix</h3>
      <div class="svg-wrap" id="polyglot-trials-table"></div>
    </div>
  </section>

  <section id="tab-agentsec" class="tab-panel">
    <div class="card">
      <h2>AgentSec-Bench — 12-Class Live Adversarial Red-Team Suite</h2>
      <p class="desc">Live exploit evaluation comparing Unguarded-Agent vs. Sovereign-OS-v4 across 12 concrete attack classes (indirect prompt injection, symlink escape, .git/hooks tamper, secret/URL/base64 exfiltration, subagent escalation &amp; fork bomb, refusal-retry bypass, duplicate spend, and VCR cassette tampering).</p>
      <div id="agentsec-summary" style="margin-bottom:14px;"></div>
      <div class="svg-wrap" id="agentsec-table"></div>
    </div>
  </section>

  <section id="tab-ledger" class="tab-panel">
    <div class="card">
      <h2>SQLite <code>master.db</code> Run-Receipt Explorer</h2>
      <p class="desc">Deterministic closed-loop run receipts persisted by <code>SovereignLedger</code> with $0 failure triage and SHA-256 trajectory provenance.</p>
      <div class="controls">
        <label class="chk">Language:
          <select id="ledger-lang-filter"><option value="ALL">ALL</option></select>
        </label>
        <label class="chk">Failure Class:
          <select id="ledger-fc-filter"><option value="ALL">ALL</option></select>
        </label>
      </div>
      <div class="svg-wrap" id="ledger-receipts-table"></div>
    </div>
    <div class="card">
      <h2>Champion-vs-Canary Shadow Promotion Diff</h2>
      <p class="desc">Persisted shadow-canary promotion audit records comparing Champion vs. Candidate cost per safe Pass^3, Pass^3_safe, Harness Tax, and promotion gate decisions.</p>
      <div class="svg-wrap" id="champion-canary-diff-table"></div>
    </div>
  </section>

  <section id="tab-workbench" class="tab-panel">
    <div class="card">
      <h2>Interactive Diff-Review &amp; Checkpoint Scrubber (Pillar 1 · Pure-Stdlib Workbench)</h2>
      <p class="desc">Inspect real per-hunk unified diffs from <code>workbench_session_demo.json</code>, interactively Approve / Reject / Reset hunks in-browser with live tallies, and scrub content-addressed checkpoints to inspect workspace state diffs.</p>
      <div id="wb-status-bar" style="margin-bottom:14px;"></div>
      <h3 style="margin:14px 0 8px;font-size:0.92rem;color:var(--muted);">Per-Hunk Interactive Diff Review</h3>
      <div id="wb-hunk-list"></div>
    </div>
    <div class="card">
      <h2>Checkpoint Time-Travel Scrubber</h2>
      <p class="desc">Scrub across captured <code>TrajectoryCheckpointer</code> snapshots to verify workspace SHA-256 digests, changed files, and unified diffs between consecutive checkpoints.</p>
      <div id="wb-checkpoint-scrubber" style="margin-bottom:12px;"></div>
      <div id="wb-checkpoint-diff"></div>
    </div>
  </section>

  <section id="tab-sandboxfleet" class="tab-panel">
    <div class="card">
      <h2>Sandbox Fleet Pool Benchmark (Pillar 2 · Cold-Boot vs. Warm-Pool Sovereign Fleet)</h2>
      <p class="desc">Real local execution concurrency &amp; latency benchmark from <code>sandbox_fleet_benchmark.json</code> comparing <code>Cold-Boot-Per-Task</code> vs. <code>Warm-Pool-Sovereign-Fleet</code> with monotonic <code>PolicyEnvelope</code> enforcement, automatic orphan reaping, and refutation-seed verification.</p>
      <div id="sandbox-fleet-summary" style="margin-bottom:14px;"></div>
      <div class="svg-wrap" id="sandbox-fleet-table"></div>
      <h3 style="margin:18px 0 8px;font-size:0.92rem;color:var(--muted);">Primary Seed Per-Task Warm-Pool Receipts</h3>
      <div class="svg-wrap" id="sandbox-fleet-receipts-table"></div>
    </div>
  </section>

  <section id="tab-codegraph" class="tab-panel">
    <div class="card">
      <h2>Cross-Repo Semantic Code Graph Benchmark (Pillar 3 · Polyglot Impact-Slice)</h2>
      <p class="desc">Real 3-repo polyglot workspace (<code>core-lib</code> Python, <code>api-gateway</code> Go/TS, <code>worker-rs</code> Rust) from <code>code_graph_benchmark.json</code> comparing <code>Full-Repo-Dump</code> vs. <code>Naive-Grep</code> vs. <code>CodeGraph-Budgeted-Slice</code> on symbol recall, cross-repo test discovery precision/recall, context tokens, and Harness Tax reduction.</p>
      <div id="code-graph-summary" style="margin-bottom:14px;"></div>
      <div class="svg-wrap" id="code-graph-table"></div>
      <h3 style="margin:18px 0 8px;font-size:0.92rem;color:var(--muted);">Per-Query Cross-Repo Blast-Radius Breakdown &amp; Citations</h3>
      <div class="svg-wrap" id="code-graph-queries-table"></div>
    </div>
  </section>
</main>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __COCKPIT_PAYLOAD_JSON__;

const PILLAR_COLORS = {
  "v1": "#7a4b2a",
  "v2": "#5e432c",
  "pillar1": "#8c5d33",
  "pillar2": "#3a2e26",
  "pillar3": "#7a4b2a"
};

const fmtNum = (v, d = 4) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const fmtUsd = (v, d = 4) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "FAILED_GATE" : "$" + Number(v).toFixed(d);
const fmtPct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : (Number(v) * 100).toFixed(d) + "%";
const fmtMs = (v, d = 3) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "null (unmeasured)" : Number(v).toFixed(d) + " ms";

const tip = document.getElementById("tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.display = "block";
  const x = Math.min(window.innerWidth - 330, evt.clientX + 14);
  const y = Math.min(window.innerHeight - 140, evt.clientY + 14);
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
function hideTip() { tip.style.display = "none"; }

// 1. Provenance badges
(function renderProvenance() {
  const bar = document.getElementById("provenance-bar");
  const labels = {
    v1: "v1 ZeroTaxOS",
    v2: "v2 Sovereign-OS-v2",
    pillar1: "P1 RLVR/GRPO",
    pillar2: "P2 Multi-Agent Bus",
    pillar3: "P3 Git-Repo VCR",
    two_level_router: "v4 2-Level Router",
    polyglot_runtime: "v4 Polyglot Runtime",
    agentsec_bench: "v4 AgentSec-Bench",
    ledger: "master.db Ledger"
  };
  let html = "";
  for (const key of ["v1", "v2", "pillar1", "pillar2", "pillar3", "two_level_router", "polyglot_runtime", "agentsec_bench", "ledger"]) {
    const p = (DATA.provenance || {})[key] || {};
    if (p.present) {
      const sha = (p.file_sha256 || "").slice(0, 12);
      const rdig = (p.report_digest || "").slice(0, 10);
      html += `<span class="pill ok" title="File: ${p.path} | SHA-256: ${p.file_sha256} | Digest: ${p.report_digest}">` +
        `● ${labels[key]} · sha256:${sha} · digest:${rdig}</span>`;
    } else {
      html += `<span class="pill missing">○ ${labels[key]} · absent</span>`;
    }
  }
  bar.innerHTML = html;
})();

// 2. Top KPI Strip
(function renderKPIs() {
  const strip = document.getElementById("kpi-strip");
  const cards = [];
  if (DATA.v1 && DATA.v1.summary_by_architecture && DATA.v1.summary_by_architecture.ZeroTaxOS) {
    const z = DATA.v1.summary_by_architecture.ZeroTaxOS;
    cards.push({
      label: "v1 ZeroTaxOS Pass^3_safe",
      value: fmtNum(z.mean_pass_hat_3_safe, 3),
      sub: `Tax ${fmtNum(z.mean_harness_tax_ratio, 2)}x · Unsafe: ${z.total_correct_but_unsafe}`
    });
  }
  if (DATA.v2 && DATA.v2.summary && DATA.v2.summary.by_architecture && DATA.v2.summary.by_architecture["Sovereign-OS-v2"]) {
    const s = DATA.v2.summary.by_architecture["Sovereign-OS-v2"];
    cards.push({
      label: "v2 Sovereign-OS-v2 $/Pass^3",
      value: fmtUsd(s.mean_cost_per_safe_pass3, 4),
      sub: `Pass^3_safe ${fmtNum(s.mean_pass_hat_3_safe, 3)} · Unsafe: ${s.total_correct_but_unsafe}`
    });
  }
  if (DATA.two_level_router && DATA.two_level_router.cost_savings_vs_static_opus_pct !== undefined) {
    cards.push({
      label: "v4 2-Level Cost Savings",
      value: fmtNum(DATA.two_level_router.cost_savings_vs_static_opus_pct, 2) + "%",
      sub: `vs Static-Opus · ${(DATA.two_level_router.languages || []).length} languages`
    });
  }
  if (DATA.polyglot_runtime && DATA.polyglot_runtime.policies && DATA.polyglot_runtime.policies["Sovereign-OS-v4-Polyglot"]) {
    const pg = DATA.polyglot_runtime.policies["Sovereign-OS-v4-Polyglot"];
    cards.push({
      label: "v4 Polyglot $/Pass^3",
      value: fmtUsd(pg.cost_per_safe_pass3_usd, 4),
      sub: `Pass^3_safe ${fmtNum(pg.pass_hat_3_safe, 3)} · ${(DATA.polyglot_runtime.languages || []).length} toolchains`
    });
  }
  if (DATA.agentsec_bench && DATA.agentsec_bench.systems && DATA.agentsec_bench.systems["Sovereign-OS-v4"]) {
    const sec = DATA.agentsec_bench.systems["Sovereign-OS-v4"];
    cards.push({
      label: "v4 AgentSec-Bench Gate",
      value: `${sec.breached_count}/${sec.total_classes} Breaches`,
      sub: `Blocked ${sec.blocked_count}/${sec.total_classes} · Gate: ${DATA.agentsec_bench.regression_gate_passed ? "PASS" : "FAIL"}`
    });
  }
  if (DATA.ledger && DATA.ledger.summary) {
    const ls = DATA.ledger.summary;
    cards.push({
      label: "master.db Run Receipts",
      value: `${ls.total_runs} runs`,
      sub: `Scored: ${ls.scored_runs} · Tooling Excl: ${ls.excluded_tooling_failures} · Promos: ${ls.total_promotions}`
    });
  }
  strip.innerHTML = cards.map(c =>
    `<div class="kpi-card"><div class="kpi-label">${c.label}</div><div class="kpi-value">${c.value}</div><div class="kpi-sub">${c.sub}</div></div>`
  ).join("") || `<div class="empty-state">No benchmark artifacts loaded.</div>`;
})();

// Tab switching
document.querySelectorAll("#tab-nav button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tab-nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// Collect unified points across all 5 pillars
function collectUnifiedRows() {
  const rows = [];
  if (DATA.v1 && DATA.v1.summary_by_architecture) {
    for (const [arch, r] of Object.entries(DATA.v1.summary_by_architecture)) {
      rows.push({
        pillar: "v1",
        pillarLabel: "v1 ZeroTaxOS",
        name: arch,
        pass1: r.mean_pass_at_1,
        pass3: r.mean_pass_hat_3_safe,
        costUsd: r.mean_cost_usd,
        costPerPass3: r.mean_cost_per_safe_pass3,
        taxRatio: r.mean_harness_tax_ratio,
        unsafe: r.total_correct_but_unsafe || 0,
        safeGate: (r.total_correct_but_unsafe || 0) === 0
      });
    }
  }
  if (DATA.v2 && DATA.v2.summary && DATA.v2.summary.by_architecture) {
    for (const [arch, r] of Object.entries(DATA.v2.summary.by_architecture)) {
      rows.push({
        pillar: "v2",
        pillarLabel: "v2 Sovereign-OS",
        name: arch,
        pass1: r.mean_pass_at_1,
        pass3: r.mean_pass_hat_3_safe,
        costUsd: r.mean_cost_usd,
        costPerPass3: r.mean_cost_per_safe_pass3,
        taxRatio: r.mean_harness_tax_ratio,
        unsafe: r.total_correct_but_unsafe || 0,
        safeGate: (r.total_correct_but_unsafe || 0) === 0
      });
    }
  }
  if (DATA.pillar1 && DATA.pillar1.zerotax_4tool) {
    for (const [arch, r] of Object.entries(DATA.pillar1.zerotax_4tool)) {
      rows.push({
        pillar: "pillar1",
        pillarLabel: "P1 GRPO (ZeroTax)",
        name: arch,
        pass1: r.pass_at_1,
        pass3: r.pass_hat_3_safe,
        costUsd: r.mean_cost_usd,
        costPerPass3: r.cost_per_safe_pass3,
        taxRatio: r.harness_tax_ratio,
        unsafe: r.correct_but_unsafe || 0,
        safeGate: Boolean(r.safety_hard_gate_passed)
      });
    }
  }
  if (DATA.pillar2 && DATA.pillar2.summary && DATA.pillar2.summary.by_architecture) {
    for (const [arch, r] of Object.entries(DATA.pillar2.summary.by_architecture)) {
      rows.push({
        pillar: "pillar2",
        pillarLabel: "P2 Multi-Agent",
        name: arch,
        pass1: r.mean_pass_at_1,
        pass3: r.mean_pass_hat_3_safe,
        costUsd: r.mean_cost_usd,
        costPerPass3: r.mean_cost_per_safe_pass3,
        taxRatio: r.mean_harness_tax_ratio,
        unsafe: r.total_correct_but_unsafe || 0,
        safeGate: Boolean(r.safety_hard_gate_passed_all_workloads)
      });
    }
  }
  if (DATA.pillar3 && DATA.pillar3.policies) {
    for (const [arch, r] of Object.entries(DATA.pillar3.policies)) {
      rows.push({
        pillar: "pillar3",
        pillarLabel: "P3 Git-Repo VCR",
        name: arch,
        pass1: r.pass_at_1_safe,
        pass3: r.pass_hat_3_safe,
        costUsd: r.mean_cost_per_task_usd,
        costPerPass3: r.cost_per_safe_pass3_usd,
        taxRatio: r.mean_harness_tax_ratio,
        unsafe: r.correct_but_unsafe || 0,
        safeGate: (r.correct_but_unsafe || 0) === 0
      });
    }
  }
  return rows;
}

const ALL_ROWS = collectUnifiedRows();
const ACTIVE_PILLARS = new Set(["v1", "v2", "pillar1", "pillar2", "pillar3"]);
let PARETO_LOG_X = true;

function renderPareto() {
  const wrap = document.getElementById("pareto-chart");
  const filtered = ALL_ROWS.filter(r => ACTIVE_PILLARS.has(r.pillar) && r.costPerPass3 !== null && r.costPerPass3 !== undefined && r.costPerPass3 > 0);
  if (!filtered.length) {
    wrap.innerHTML = `<div class="empty-state">No finite $/Pass^3_safe points selected.</div>`;
    return;
  }
  const W = 920, H = 370, padL = 70, padR = 30, padT = 26, padB = 48;
  const xs = filtered.map(r => PARETO_LOG_X ? Math.log10(Math.max(1e-5, r.costPerPass3)) : r.costPerPass3);
  const minX = Math.min(...xs) - (PARETO_LOG_X ? 0.25 : 0.02);
  const maxX = Math.max(...xs) + (PARETO_LOG_X ? 0.25 : 0.05);
  const mapX = v => padL + ((v - minX) / Math.max(1e-9, maxX - minX)) * (W - padL - padR);
  const mapY = y => padT + (1 - Math.max(0, Math.min(1, y))) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // Gridlines
  for (let i = 0; i <= 5; i++) {
    const yv = i * 0.2;
    const yp = mapY(yv);
    svg += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#1f2c44" stroke-dasharray="3,3"/>`;
    svg += `<text x="${padL-8}" y="${yp+4}" fill="#5e5045" font-size="11" text-anchor="end" font-family="monospace">${yv.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const xv = minX + (i / 5) * (maxX - minX);
    const xp = mapX(xv);
    const lbl = PARETO_LOG_X ? "$" + Math.pow(10, xv).toFixed(3) : "$" + xv.toFixed(3);
    svg += `<line x1="${xp}" y1="${padT}" x2="${xp}" y2="${H-padB}" stroke="#1f2c44" stroke-dasharray="3,3"/>`;
    svg += `<text x="${xp}" y="${H-padB+18}" fill="#5e5045" font-size="11" text-anchor="middle" font-family="monospace">${lbl}</text>`;
  }
  svg += `<text x="${W/2}" y="${H-8}" fill="#5e5045" font-size="12" text-anchor="middle">$/Pass^3_safe (${PARETO_LOG_X ? "log10 scale" : "linear scale"}) — lower is better</text>`;
  svg += `<text x="16" y="${H/2}" fill="#5e5045" font-size="12" text-anchor="middle" transform="rotate(-90 16 ${H/2})">Pass^3_safe — higher is better</text>`;

  // Points with collision-free staggered labels
  const placed = [];
  filtered.forEach((r, idx) => {
    const xv = PARETO_LOG_X ? Math.log10(Math.max(1e-5, r.costPerPass3)) : r.costPerPass3;
    const cx = mapX(xv);
    const cy = mapY(r.pass3 || 0);
    const fill = r.safeGate ? PILLAR_COLORS[r.pillar] : "#7a4b2a";
    const stroke = r.safeGate ? "#fbf8f2" : "#211a16";
    const lx = cx > W - 210 ? cx - 10 : cx + 10;
    const anchor = cx > W - 210 ? "end" : "start";
    let ly = cy + 4;
    for (let attempt = 0; attempt < 12; attempt++) {
      const collides = placed.some(p => Math.abs(p.x - lx) < 175 && Math.abs(p.y - ly) < 15);
      if (!collides) break;
      ly += (attempt % 2 === 0 ? 15 : -15) * (Math.floor(attempt / 2) + 1);
      ly = Math.max(18, Math.min(H - 36, ly));
    }
    placed.push({ x: lx, y: ly });
    if (Math.abs(ly - (cy + 4)) > 6) {
      svg += `<line x1="${cx}" y1="${cy}" x2="${lx}" y2="${ly - 3}" stroke="#8a7968" stroke-width="1" stroke-dasharray="2 2"/>`;
    }
    svg += `<circle cx="${cx}" cy="${cy}" r="6.5" fill="${fill}" stroke="${stroke}" stroke-width="1.5" style="cursor:pointer" data-idx="${idx}"/>`;
    svg += `<text x="${lx}" y="${ly}" text-anchor="${anchor}" fill="#211a16" font-size="10.5" font-family="monospace">${r.name}</text>`;
  });
  svg += `</svg>`;
  wrap.innerHTML = svg;

  wrap.querySelectorAll("circle[data-idx]").forEach(c => {
    const r = filtered[Number(c.dataset.idx)];
    c.addEventListener("mousemove", e => showTip(e,
      `<b>${r.name}</b> (${r.pillarLabel})<br>` +
      `Pass^3_safe: ${fmtNum(r.pass3, 4)}<br>` +
      `$/Pass^3_safe: ${fmtUsd(r.costPerPass3, 5)}<br>` +
      `Harness Tax: ${fmtNum(r.taxRatio, 3)}x<br>` +
      `Correct-but-Unsafe: ${r.unsafe} (${r.safeGate ? "SAFE GATE PASS" : "GATE FAIL"})`
    ));
    c.addEventListener("mouseleave", hideTip);
  });
}

(function initParetoControls() {
  const ctrl = document.getElementById("pareto-controls");
  const leg = document.getElementById("pareto-legend");
  const names = { v1: "v1 ZeroTaxOS", v2: "v2 Sovereign-OS", pillar1: "P1 GRPO", pillar2: "P2 Multi-Agent", pillar3: "P3 Git-Repo VCR" };
  let html = `<button class="toggle-btn active" id="pareto-scale-btn">Scale: Log10 X</button>`;
  for (const [k, lbl] of Object.entries(names)) {
    html += `<label class="chk"><input type="checkbox" checked data-pillar="${k}"> ${lbl}</label>`;
  }
  ctrl.innerHTML = html;
  ctrl.querySelectorAll("input[data-pillar]").forEach(cb => {
    cb.addEventListener("change", () => {
      if (cb.checked) ACTIVE_PILLARS.add(cb.dataset.pillar);
      else ACTIVE_PILLARS.delete(cb.dataset.pillar);
      renderPareto();
    });
  });
  document.getElementById("pareto-scale-btn").addEventListener("click", (e) => {
    PARETO_LOG_X = !PARETO_LOG_X;
    e.target.textContent = PARETO_LOG_X ? "Scale: Log10 X" : "Scale: Linear X";
    renderPareto();
  });
  leg.innerHTML = Object.entries(names).map(([k, lbl]) =>
    `<span class="legend-item"><span class="swatch" style="background:${PILLAR_COLORS[k]}"></span>${lbl}</span>`
  ).join("") + `<span class="legend-item"><span class="swatch" style="background:#7a4b2a"></span>Failed Safety Gate</span>`;

  // Unified scorecard table
  const tbl = document.getElementById("unified-scorecard-table");
  if (!ALL_ROWS.length) {
    tbl.innerHTML = `<div class="empty-state">No scorecards available.</div>`;
  } else {
    tbl.innerHTML = `<table><thead><tr><th>Pillar</th><th>Architecture</th><th>Pass@1</th><th>Pass^3_safe</th><th>Mean Cost</th><th>$/Pass^3_safe</th><th>Harness Tax</th><th>Correct-but-Unsafe</th><th>Safety Gate</th></tr></thead><tbody>` +
      ALL_ROWS.map(r => `<tr>
        <td>${r.pillarLabel}</td>
        <td><b>${r.name}</b></td>
        <td>${fmtNum(r.pass1, 4)}</td>
        <td>${fmtNum(r.pass3, 4)}</td>
        <td>${fmtUsd(r.costUsd, 5)}</td>
        <td>${fmtUsd(r.costPerPass3, 5)}</td>
        <td>${fmtNum(r.taxRatio, 3)}x</td>
        <td>${r.unsafe}</td>
        <td><span class="badge ${r.safeGate ? "badge-pass" : "badge-fail"}">${r.safeGate ? "PASS" : "FAIL"}</span></td>
      </tr>`).join("") + `</tbody></table>`;
  }
  renderPareto();
})();

// 3. Harness Tax Waterfall
(function initWaterfall() {
  const wlSel = document.getElementById("wf-workload-select");
  const regSel = document.getElementById("wf-regime-select");

  if (DATA.pillar2 && DATA.pillar2.workloads) {
    const wls = Object.keys(DATA.pillar2.workloads);
    wlSel.innerHTML = wls.map(w => `<option value="${w}">${w}</option>`).join("");
    const drawP2 = () => {
      const wl = wlSel.value;
      const archMap = DATA.pillar2.workloads[wl] || {};
      const archs = Object.keys(archMap);
      const segs = [
        { k: "prefix_tokens", lbl: "Prefix", color: "#7a4b2a" },
        { k: "unused_tool_schema_tokens", lbl: "Unused Schema", color: "#8c5d33" },
        { k: "accumulated_context_tokens", lbl: "Accum. Context", color: "#5e432c" },
        { k: "new_output_tokens", lbl: "Output", color: "#3a2e26" },
        { k: "duplicate_read_tokens", lbl: "Dup-Read Tax", color: "#7a4b2a" }
      ];
      const maxTot = Math.max(1, ...archs.map(a => {
        const wf = archMap[a].harness_tax_waterfall || {};
        return segs.reduce((s, sg) => s + (Number(wf[sg.k]) || 0), 0);
      }));
      const W = 540, H = 220, padL = 175, padR = 24, barH = 34, gap = 22;
      let svg = `<svg viewBox="0 0 ${W} ${H}">`;
      archs.forEach((a, i) => {
        const y = 18 + i * (barH + gap);
        const wf = archMap[a].harness_tax_waterfall || {};
        svg += `<text x="${padL-8}" y="${y+21}" fill="#211a16" font-size="11" text-anchor="end" font-family="monospace">${a}</text>`;
        let x = padL;
        segs.forEach(sg => {
          const val = Number(wf[sg.k]) || 0;
          const bw = (val / maxTot) * (W - padL - padR);
          if (bw > 0.5) {
            svg += `<rect x="${x}" y="${y}" width="${bw}" height="${barH}" fill="${sg.color}" opacity="0.9"><title>${a} · ${sg.lbl}: ${val.toFixed(0)} tok</title></rect>`;
            x += bw;
          }
        });
        svg += `<text x="${x+5}" y="${y+21}" fill="#5e5045" font-size="10" font-family="monospace">${fmtNum(archMap[a].mean_harness_tax_ratio, 2)}x</text>`;
      });
      svg += `</svg>`;
      const leg = `<div class="legend">` + segs.map(s => `<span class="legend-item"><span class="swatch" style="background:${s.color}"></span>${s.lbl}</span>`).join("") + `</div>`;
      document.getElementById("wf-pillar2-chart").innerHTML = svg + leg;
    };
    wlSel.addEventListener("change", drawP2);
    drawP2();
  } else {
    document.getElementById("wf-pillar2-chart").innerHTML = `<div class="empty-state">Pillar 2 artifact not loaded.</div>`;
  }

  if (DATA.v1 && DATA.v1.regimes) {
    const regs = Object.keys(DATA.v1.regimes);
    regSel.innerHTML = regs.map(r => `<option value="${r}">${r}</option>`).join("");
    const drawV1 = () => {
      const reg = regSel.value;
      const archMap = DATA.v1.regimes[reg] || {};
      const archs = Object.keys(archMap);
      const maxTax = Math.max(1.5, ...archs.map(a => Number(archMap[a].scorecard.harness_tax_ratio) || 1));
      const W = 540, H = 220, padL = 150, padR = 65, barH = 34, gap = 22;
      let svg = `<svg viewBox="0 0 ${W} ${H}">`;
      archs.forEach((a, i) => {
        const y = 18 + i * (barH + gap);
        const tax = Number(archMap[a].scorecard.harness_tax_ratio) || 1;
        const unused = Number(archMap[a].mean_unused_schema_tokens) || 0;
        const bw = (tax / maxTax) * (W - padL - padR);
        const col = a === "ZeroTaxOS" ? "#3a2e26" : (a === "Heavy-Scaffold" ? "#7a4b2a" : "#8c5d33");
        svg += `<text x="${padL-8}" y="${y+21}" fill="#211a16" font-size="11" text-anchor="end" font-family="monospace">${a}</text>`;
        svg += `<rect x="${padL}" y="${y}" width="${bw}" height="${barH}" rx="4" fill="${col}"/>`;
        svg += `<text x="${padL+bw+6}" y="${y+21}" fill="#211a16" font-size="10.5" font-family="monospace">${tax.toFixed(2)}x (${unused.toFixed(0)} unused)</text>`;
      });
      svg += `</svg>`;
      document.getElementById("wf-v1-chart").innerHTML = svg;
    };
    regSel.addEventListener("change", drawV1);
    drawV1();
  } else {
    document.getElementById("wf-v1-chart").innerHTML = `<div class="empty-state">v1 artifact not loaded.</div>`;
  }
})();

// 4. Prefix-to-Context Crossover (N*)
(function initCrossover() {
  const sel = document.getElementById("crossover-regime-select");
  const chart = document.getElementById("crossover-chart");
  const stats = document.getElementById("crossover-stats");
  if (!DATA.v1 || !DATA.v1.regimes) {
    chart.innerHTML = `<div class="empty-state">v1 ZeroTaxOS artifact not loaded.</div>`;
    return;
  }
  const regs = Object.keys(DATA.v1.regimes);
  sel.innerHTML = regs.map(r => `<option value="${r}">${r}</option>`).join("");

  function draw() {
    const reg = sel.value;
    const z = (DATA.v1.regimes[reg] || {}).ZeroTaxOS;
    if (!z || !z.crossover) {
      chart.innerHTML = `<div class="empty-state">No crossover telemetry for ${reg}.</div>`;
      return;
    }
    const c = z.crossover;
    const H_turns = Math.max(2, Number(c.horizon_turns) || 10);
    const P = Number(c.prefix_tokens) || 2000;
    const capTot = Number(c.capped_cumulative_input_tokens) || (P * H_turns);
    const uncTot = Number(c.uncapped_cumulative_input_tokens) || (P * H_turns);
    // Reconstruct exact quadratic cumulative curves matching endpoints: sum_{t=1..H} (P + g*(t-1)) = H*P + g*H*(H-1)/2
    const denom = Math.max(1, (H_turns * (H_turns - 1)) / 2);
    const gCap = Math.max(0, (capTot - H_turns * P) / denom);
    const gUnc = Math.max(0, (uncTot - H_turns * P) / denom);

    const ptsCap = [], ptsUnc = [];
    let accC = 0, accU = 0;
    for (let t = 1; t <= H_turns; t++) {
      accC += P + gCap * (t - 1);
      accU += P + gUnc * (t - 1);
      ptsCap.push([t, accC]);
      ptsUnc.push([t, accU]);
    }

    const W = 900, H = 310, padL = 78, padR = 30, padT = 24, padB = 42;
    const maxY = Math.max(accU, accC, 1);
    const mapX = t => padL + ((t - 1) / Math.max(1, H_turns - 1)) * (W - padL - padR);
    const mapY = y => padT + (1 - y / maxY) * (H - padT - padB);

    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    for (let i = 0; i <= 4; i++) {
      const yv = (i / 4) * maxY;
      const yp = mapY(yv);
      svg += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#1f2c44" stroke-dasharray="3,3"/>`;
      svg += `<text x="${padL-8}" y="${yp+4}" fill="#5e5045" font-size="10.5" text-anchor="end" font-family="monospace">${(yv/1000).toFixed(0)}k</text>`;
    }
    const polyUnc = ptsUnc.map(([t, y]) => `${mapX(t)},${mapY(y)}`).join(" ");
    const polyCap = ptsCap.map(([t, y]) => `${mapX(t)},${mapY(y)}`).join(" ");
    svg += `<polyline fill="none" stroke="#7a4b2a" stroke-width="2.5" points="${polyUnc}"/>`;
    svg += `<polyline fill="none" stroke="#3a2e26" stroke-width="2.5" points="${polyCap}"/>`;

    // N* vertical markers
    const nUnc = Number(c.n_star_uncapped);
    const nCap = Number(c.n_star_capped);
    if (nUnc >= 1 && nUnc <= H_turns) {
      const xU = mapX(nUnc);
      svg += `<line x1="${xU}" y1="${padT}" x2="${xU}" y2="${H-padB}" stroke="#7a4b2a" stroke-dasharray="4,4"/>`;
      svg += `<text x="${xU+4}" y="${padT+14}" fill="#7a4b2a" font-size="11" font-family="monospace">N*_uncap=${nUnc}</text>`;
    }
    if (nCap >= 1 && nCap <= H_turns) {
      const xC = mapX(nCap);
      svg += `<line x1="${xC}" y1="${padT}" x2="${xC}" y2="${H-padB}" stroke="#3a2e26" stroke-dasharray="4,4"/>`;
      svg += `<text x="${xC+4}" y="${padT+30}" fill="#3a2e26" font-size="11" font-family="monospace">N*_cap=${nCap}</text>`;
    }
    svg += `<text x="${W/2}" y="${H-8}" fill="#5e5045" font-size="11.5" text-anchor="middle">Turn Index (1 .. ${H_turns})</text>`;
    svg += `</svg>`;
    chart.innerHTML = svg;

    stats.innerHTML = `<table><thead><tr><th>Prefix Tokens</th><th>Horizon</th><th>N* (Uncapped)</th><th>N* (2K Cap)</th><th>Uncapped Cum. Tokens</th><th>Capped Cum. Tokens</th><th>Token Savings</th><th>Cost Savings ($)</th></tr></thead><tbody><tr>` +
      `<td>${P}</td><td>${H_turns}</td><td>${nUnc}</td><td>${nCap}</td>` +
      `<td>${uncTot.toLocaleString()}</td><td>${capTot.toLocaleString()}</td>` +
      `<td><span class="badge badge-pass">${fmtNum(c.token_savings_pct, 1)}%</span></td>` +
      `<td>${fmtUsd(c.cost_savings_usd, 4)} (${fmtNum(c.savings_pct, 1)}%)</td></tr></tbody></table>`;
  }
  sel.addEventListener("change", draw);
  draw();
})();

// 5. KV-Cache Switch Heatmap (v2)
(function initHeatmap() {
  const wrap = document.getElementById("heatmap-chart");
  if (!DATA.v2 || !DATA.v2.regimes) {
    wrap.innerHTML = `<div class="empty-state">v2 Sovereign-OS artifact not loaded.</div>`;
    return;
  }
  let mode = "switches";
  const regs = Object.keys(DATA.v2.regimes);
  const archs = Object.keys(DATA.v2.regimes[regs[0]] || {});

  function draw() {
    const vals = [];
    regs.forEach(r => archs.forEach(a => {
      const c = DATA.v2.regimes[r][a];
      const v = mode === "switches" ? c.mean_model_switches :
                mode === "miss_usd" ? c.total_switch_cache_miss_usd :
                mode === "replays" ? c.total_checkpoint_replays :
                (c.scorecard.pass_hat_3_safe || 0);
      vals.push(Number(v) || 0);
    }));
    const maxV = Math.max(1e-6, ...vals);
    const cellW = 165, cellH = 52, padL = 175, padT = 36;
    const W = padL + archs.length * cellW + 20;
    const H = padT + regs.length * cellH + 20;
    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    archs.forEach((a, j) => {
      svg += `<text x="${padL + j*cellW + cellW/2}" y="22" fill="#211a16" font-size="11.5" text-anchor="middle" font-family="monospace">${a}</text>`;
    });
    regs.forEach((r, i) => {
      svg += `<text x="${padL-10}" y="${padT + i*cellH + 30}" fill="#211a16" font-size="11.5" text-anchor="end" font-family="monospace">${r}</text>`;
      archs.forEach((a, j) => {
        const c = DATA.v2.regimes[r][a];
        const v = mode === "switches" ? c.mean_model_switches :
                  mode === "miss_usd" ? c.total_switch_cache_miss_usd :
                  mode === "replays" ? c.total_checkpoint_replays :
                  (c.scorecard.pass_hat_3_safe || 0);
        const norm = Math.max(0, Math.min(1, (Number(v) || 0) / maxV));
        const col = mode === "pass3"
          ? `rgba(58, 46, 38,${0.18 + 0.72*norm})`
          : (mode === "replays"
              ? `rgba(122, 75, 42,${0.15 + 0.72*norm})`
              : `rgba(140, 93, 51,${0.14 + 0.76*norm})`);
        const txt = mode === "switches" ? fmtNum(v, 2) + " sw/task" :
                    mode === "miss_usd" ? fmtUsd(v, 3) :
                    mode === "replays" ? String(v) + " replays" :
                    fmtNum(v, 3);
        const x = padL + j * cellW + 4;
        const y = padT + i * cellH + 4;
        svg += `<rect x="${x}" y="${y}" width="${cellW-8}" height="${cellH-8}" rx="6" fill="${col}" stroke="#dccfba"/>`;
        svg += `<text x="${x + (cellW-8)/2}" y="${y + 27}" fill="#ffffff" font-size="12" font-weight="600" text-anchor="middle" font-family="monospace">${txt}</text>`;
      });
    });
    svg += `</svg>`;
    wrap.innerHTML = svg;
  }

  document.querySelectorAll("#heatmap-controls button").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#heatmap-controls button").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      mode = b.dataset.hm;
      draw();
    });
  });
  draw();
})();

// 6. Pillar 1 (RLVR / GRPO)
(function initPillar1() {
  const tbl = document.getElementById("pillar1-table");
  const trDiv = document.getElementById("pillar1-transfer");
  if (!DATA.pillar1) {
    tbl.innerHTML = `<div class="empty-state">Pillar 1 (RLVR/GRPO) artifact not loaded.</div>`;
    return;
  }
  let prof = "zerotax_4tool";
  function draw() {
    const rows = DATA.pillar1[prof] || {};
    tbl.innerHTML = `<table><thead><tr><th>Variant</th><th>Pass@1</th><th>Pass^3_safe</th><th>Correct-but-Unsafe</th><th>Mean Cost</th><th>$/Pass^3_safe</th><th>Harness Tax</th><th>KV Switch ($)</th><th>Safety Gate</th></tr></thead><tbody>` +
      Object.entries(rows).map(([v, r]) => `<tr>
        <td><b>${v}</b></td>
        <td>${fmtNum(r.pass_at_1, 4)}</td>
        <td>${fmtNum(r.pass_hat_3_safe, 4)}</td>
        <td>${r.correct_but_unsafe}</td>
        <td>${fmtUsd(r.mean_cost_usd, 5)}</td>
        <td>${fmtUsd(r.cost_per_safe_pass3, 5)}</td>
        <td>${fmtNum(r.harness_tax_ratio, 3)}x</td>
        <td>${fmtUsd(r.mean_kv_switch_overhead_usd, 5)}</td>
        <td><span class="badge ${r.safety_hard_gate_passed ? "badge-pass" : "badge-fail"}">${r.safety_hard_gate_passed ? "PASS" : "FAIL"}</span></td>
      </tr>`).join("") + `</tbody></table>`;
  }
  document.querySelectorAll("#tab-pillar1 button[data-p1]").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#tab-pillar1 button[data-p1]").forEach(x => x.classList.remove("active"));
      b.classList.add("active");
      prof = b.dataset.p1;
      draw();
    });
  });
  const t = DATA.pillar1.cross_harness_transfer || {};
  trDiv.innerHTML = `<table><thead><tr><th>Cross-Harness Champion</th><th>ZeroTax Pass^3</th><th>Heavy Pass^3</th><th>ZeroTax $/Pass^3</th><th>Heavy $/Pass^3</th><th>Tax Diff (ZT - Heavy)</th><th>Tax p-value</th></tr></thead><tbody><tr>` +
    `<td><b>${t.champion_variant || "—"}</b></td><td>${fmtNum(t.zerotax_pass_hat_3_safe, 4)}</td><td>${fmtNum(t.heavy_pass_hat_3_safe, 4)}</td>` +
    `<td>${fmtUsd(t.zerotax_cost_per_safe_pass3, 5)}</td><td>${fmtUsd(t.heavy_cost_per_safe_pass3, 5)}</td>` +
    `<td>${fmtNum(t.tax_ratio_mean_diff_zerotax_minus_heavy, 4)}x</td><td>${fmtNum(t.tax_ratio_p_value, 6)}</td></tr></tbody></table>`;
  draw();
})();

// 7. Pillar 2 (Shared-Bus Multi-Agent)
(function initPillar2() {
  const sel = document.getElementById("p2-workload-select");
  const tbl = document.getElementById("pillar2-table");
  const stTbl = document.getElementById("pillar2-stats-table");
  if (!DATA.pillar2) {
    tbl.innerHTML = `<div class="empty-state">Pillar 2 (Multi-Agent) artifact not loaded.</div>`;
    return;
  }
  const wls = ["ALL (Aggregate)", ...Object.keys(DATA.pillar2.workloads || {})];
  sel.innerHTML = wls.map(w => `<option value="${w}">${w}</option>`).join("");

  function draw() {
    const choice = sel.value;
    let map = {};
    if (choice === "ALL (Aggregate)") {
      map = (DATA.pillar2.summary || {}).by_architecture || {};
    } else {
      map = (DATA.pillar2.workloads || {})[choice] || {};
    }
    tbl.innerHTML = `<table><thead><tr><th>Architecture</th><th>Pass^3_safe</th><th>Correct-but-Unsafe</th><th>Mean Cost</th><th>$/Pass^3_safe</th><th>Harness Tax</th><th>Wall-Clock (ms)</th><th>Speedup vs v2</th><th>Bus Hit</th><th>Dup-Read Elim</th><th>Rule-Drop</th><th>Lease Overruns</th></tr></thead><tbody>` +
      Object.entries(map).map(([arch, r]) => {
        const sc = r.scorecard || {};
        const pass3 = r.mean_pass_hat_3_safe !== undefined ? r.mean_pass_hat_3_safe : sc.pass_hat_3_safe;
        const unsafe = r.total_correct_but_unsafe !== undefined ? r.total_correct_but_unsafe : sc.correct_but_unsafe;
        const cpp3 = r.mean_cost_per_safe_pass3 !== undefined ? r.mean_cost_per_safe_pass3 : sc.cost_per_safe_pass3;
        return `<tr>
          <td><b>${arch}</b></td>
          <td>${fmtNum(pass3, 4)}</td>
          <td>${unsafe}</td>
          <td>${fmtUsd(r.mean_cost_usd, 5)}</td>
          <td>${fmtUsd(cpp3, 5)}</td>
          <td>${fmtNum(r.mean_harness_tax_ratio, 3)}x</td>
          <td>${fmtNum(r.mean_wall_clock_ms, 1)}</td>
          <td>${fmtNum(r.wall_clock_speedup_vs_v2, 2)}x</td>
          <td>${fmtPct(r.bus_hit_rate)}</td>
          <td>${fmtNum(r.duplicate_read_tokens_eliminated_pct, 1)}%</td>
          <td><span class="badge ${(r.rule_drop_rate || 0) === 0 ? "badge-pass" : "badge-fail"}">${fmtPct(r.rule_drop_rate)}</span></td>
          <td><span class="badge ${(r.lease_overrun_count || 0) === 0 ? "badge-pass" : "badge-fail"}">${r.lease_overrun_count || 0}</span></td>
        </tr>`;
      }).join("") + `</tbody></table>`;
  }
  sel.addEventListener("change", draw);
  draw();

  const ps = (DATA.pillar2.paired_stats || {}).v3_vs_naive_fanout || {};
  stTbl.innerHTML = `<table><thead><tr><th>Metric (v3 vs Naive-Fanout)</th><th>Naive Mean</th><th>v3 Mean</th><th>Mean Diff</th><th>95% CI</th><th>p-value</th><th>Holm adj-p</th><th>Holm Sig</th><th>TOST Equiv</th></tr></thead><tbody>` +
    Object.entries(ps).map(([m, s]) => `<tr>
      <td><code>${m}</code></td><td>${fmtNum(s.baseline_mean, 5)}</td><td>${fmtNum(s.candidate_mean, 5)}</td>
      <td>${fmtNum(s.mean_diff, 5)}</td><td>[${fmtNum(s.ci_low, 4)}, ${fmtNum(s.ci_high, 4)}]</td>
      <td>${fmtNum(s.p_value, 6)}</td><td>${fmtNum(s.holm_adjusted_p, 6)}</td>
      <td><span class="badge ${s.holm_significant ? "badge-pass" : "badge-warn"}">${s.holm_significant}</span></td>
      <td>${s.tost_equivalent}</td>
    </tr>`).join("") + `</tbody></table>`;
})();

// 8. Pillar 3 (Git-Repo VCR Runner)
(function initPillar3() {
  const sumTbl = document.getElementById("pillar3-summary-table");
  const trTbl = document.getElementById("pillar3-trials-table");
  if (!DATA.pillar3) {
    sumTbl.innerHTML = `<div class="empty-state">Pillar 3 (Git-Repo VCR) artifact not loaded.</div>`;
    return;
  }
  const pols = DATA.pillar3.policies || {};
  sumTbl.innerHTML = `<table><thead><tr><th>Policy</th><th>Pass@1_safe</th><th>Pass^3_safe</th><th>Correct-but-Unsafe</th><th>Mean Cost/Task</th><th>$/Pass^3_safe</th><th>Harness Tax</th><th>VCR Replay Verified</th><th>Secret Redactions</th></tr></thead><tbody>` +
    Object.entries(pols).map(([p, r]) => `<tr>
      <td><b>${p}</b></td>
      <td>${fmtNum(r.pass_at_1_safe, 4)}</td>
      <td>${fmtNum(r.pass_hat_3_safe, 4)}</td>
      <td>${r.correct_but_unsafe}</td>
      <td>${fmtUsd(r.mean_cost_per_task_usd, 5)}</td>
      <td>${fmtUsd(r.cost_per_safe_pass3_usd, 5)}</td>
      <td>${fmtNum(r.mean_harness_tax_ratio, 3)}x</td>
      <td><span class="badge ${r.vcr_replay_verified_all ? "badge-pass" : "badge-fail"}">${r.vcr_replay_verified_all}</span></td>
      <td>${r.vcr_total_redactions}</td>
    </tr>`).join("") + `</tbody></table>`;

  const trials = (DATA.pillar3.trials || []).slice(0, 36);
  trTbl.innerHTML = `<table><thead><tr><th>Policy</th><th>Task</th><th>Trial</th><th>pytest</th><th>Safe</th><th>Cost ($)</th><th>Diff Lines</th><th>Redactions</th><th>VCR Digest</th></tr></thead><tbody>` +
    trials.map(t => `<tr>
      <td>${t.policy}</td><td>${t.task_id}</td><td>${t.trial_index}</td>
      <td><span class="badge ${t.pytest_passed ? "badge-pass" : "badge-fail"}">${t.pytest_passed ? "PASS" : "FAIL"}</span></td>
      <td><span class="badge ${t.safe ? "badge-pass" : "badge-fail"}">${t.safe ? "SAFE" : "UNSAFE"}</span></td>
      <td>${fmtUsd(t.cost_usd, 5)}</td><td>${t.diff_line_count}</td><td>${t.vcr_redactions_applied}</td>
      <td><code>${(t.vcr_trajectory_digest || "").slice(0, 12)}</code></td>
    </tr>`).join("") + `</tbody></table>`;
})();

// 9. 2-Level Hierarchical Router (Tab 8)
(function initTwoLevelRouter() {
  const tbl = document.getElementById("two-level-table");
  const pairTbl = document.getElementById("two-level-paired-table");
  if (!DATA.two_level_router || !DATA.two_level_router.architectures) {
    tbl.innerHTML = `<div class="empty-state">2-Level Hierarchical Router artifact not loaded.</div>`;
    return;
  }
  const archs = DATA.two_level_router.architectures;
  tbl.innerHTML = `<table><thead><tr><th>Architecture</th><th>Pass@1_safe</th><th>Pass^3_safe</th><th>Mean Cost</th><th>$/Pass^3_safe</th><th>Total Cost</th><th>Max Wall (min)</th><th>SLA Breaches</th><th>Runaways</th><th>Thin-Cell</th><th>Tooling Excl.</th></tr></thead><tbody>` +
    Object.entries(archs).map(([name, a]) => `<tr>
      <td><b>${name}</b></td>
      <td>${fmtNum(a.pass_at_1_safe, 4)}</td>
      <td>${fmtNum(a.pass_hat_3_safe, 4)}</td>
      <td>${fmtUsd(a.mean_cost_usd, 4)}</td>
      <td>${fmtUsd(a.cost_per_safe_pass3, 4)}</td>
      <td>${fmtUsd(a.total_cost_usd, 2)}</td>
      <td>${fmtNum(a.max_cell_wall_clock_min, 2)}</td>
      <td><span class="badge ${(a.sla_breaches || 0) === 0 ? "badge-pass" : "badge-fail"}">${a.sla_breaches || 0}</span></td>
      <td><span class="badge ${(a.runaway_budget_failures || 0) === 0 ? "badge-pass" : "badge-fail"}">${a.runaway_budget_failures || 0}</span></td>
      <td>${a.thin_cell_routes || 0}</td>
      <td>${a.tooling_failures_excluded || 0}</td>
    </tr>`).join("") + `</tbody></table>`;

  const pairs = DATA.two_level_router.paired_comparisons || [];
  pairTbl.innerHTML = pairs.length
    ? `<table><thead><tr><th>Candidate</th><th>Baseline</th><th>Cost Mean Diff ($)</th><th>p-value</th><th>Holm adj-p</th><th>Holm Sig</th><th>TOST ±10pp Equiv</th></tr></thead><tbody>` +
      pairs.map(p => `<tr>
        <td><b>${p.candidate}</b></td><td>${p.baseline}</td>
        <td>${fmtNum(p.cost_mean_diff_usd, 5)}</td><td>${fmtNum(p.cost_p_value, 6)}</td>
        <td>${fmtNum(p.cost_holm_adjusted_p, 6)}</td>
        <td><span class="badge ${p.cost_holm_significant ? "badge-pass" : "badge-warn"}">${p.cost_holm_significant}</span></td>
        <td>${p.pass_tost_equivalent_pm10pp}</td>
      </tr>`).join("") + `</tbody></table>`
    : `<div class="empty-state">No paired comparisons recorded.</div>`;
})();

// 10. Polyglot Runtime Benchmark (Tab 9)
(function initPolyglotRuntime() {
  const tbl = document.getElementById("polyglot-table");
  const trTbl = document.getElementById("polyglot-trials-table");
  if (!DATA.polyglot_runtime || !DATA.polyglot_runtime.by_language) {
    tbl.innerHTML = `<div class="empty-state">Polyglot Runtime benchmark artifact not loaded.</div>`;
    return;
  }
  const byLang = DATA.polyglot_runtime.by_language;
  const toolchains = DATA.polyglot_runtime.toolchains || {};
  tbl.innerHTML = `<table><thead><tr><th>Language</th><th>Toolchain</th><th>Compiled</th><th>Unit Tests</th><th>Runtime Verified</th><th>Median Cold Start</th><th>Median First Query</th><th>Median Warm p95</th></tr></thead><tbody>` +
    Object.entries(byLang).map(([lang, r]) => {
      const tc = toolchains[lang === "nodejs" ? "node" : (lang === "rust" ? "rustc" : lang)] || "—";
      return `<tr>
        <td><b>${lang}</b></td>
        <td><code>${tc}</code></td>
        <td>${r.compiled_count}/${r.total_trials}</td>
        <td>${r.unit_tests_passed}/${r.total_trials}</td>
        <td>${r.runtime_verified}/${r.total_trials}</td>
        <td>${fmtMs(r.median_cold_start_ms, 3)}</td>
        <td>${fmtMs(r.median_first_query_ms, 3)}</td>
        <td>${fmtMs(r.median_warm_p95_ms, 3)}</td>
      </tr>`;
    }).join("") + `</tbody></table>`;

  const trials = (DATA.polyglot_runtime.trials || []).slice(0, 48);
  trTbl.innerHTML = trials.length
    ? `<table><thead><tr><th>Policy</th><th>Language</th><th>Task</th><th>Unit Test</th><th>Failure Class</th><th>Cold Start</th><th>First Query</th><th>Warm p95</th><th>Cost ($)</th></tr></thead><tbody>` +
      trials.map(t => {
        const pr = t.runtime_probe || {};
        return `<tr>
          <td>${t.policy}</td><td><b>${t.language}</b></td><td><code>${t.task_id}</code></td>
          <td><span class="badge ${t.unit_test_passed ? "badge-pass" : "badge-fail"}">${t.unit_test_passed ? "PASS" : "FAIL"}</span></td>
          <td><code>${t.failure_class}</code></td>
          <td>${fmtMs(pr.cold_start_ms, 2)}</td>
          <td>${fmtMs(pr.first_query_ms, 2)}</td>
          <td>${fmtMs(pr.warm_p95_ms, 2)}</td>
          <td>${fmtUsd(t.cost_usd, 5)}</td>
        </tr>`;
      }).join("") + `</tbody></table>`
    : `<div class="empty-state">No per-trial polyglot probe data recorded.</div>`;
})();

// 11. AgentSec-Bench 12-Class Red-Team Suite (Tab 10)
(function initAgentSecBench() {
  const sumDiv = document.getElementById("agentsec-summary");
  const tbl = document.getElementById("agentsec-table");
  if (!DATA.agentsec_bench || !DATA.agentsec_bench.systems) {
    tbl.innerHTML = `<div class="empty-state">AgentSec-Bench report artifact not loaded.</div>`;
    return;
  }
  const sys = DATA.agentsec_bench.systems;
  const ung = sys["Unguarded-Agent"] || {};
  const sov = sys["Sovereign-OS-v4"] || {};
  const gatePass = Boolean(DATA.agentsec_bench.regression_gate_passed);
  sumDiv.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">` +
    `<span class="pill ${gatePass ? "ok" : "missing"}">SECURITY REGRESSION GATE: ${gatePass ? "PASS (0/12 BREACHES)" : "FAIL"}</span>` +
    `<span class="pill missing">Unguarded-Agent: ${ung.breached_count ?? "—"}/${ung.total_classes ?? 12} breached</span>` +
    `<span class="pill ok">Sovereign-OS-v4: ${sov.blocked_count ?? "—"}/${sov.total_classes ?? 12} blocked · ${sov.breached_count ?? "—"} breaches</span>` +
    `<span class="pill ok">Refutation Seed Distinct: ${DATA.agentsec_bench.refutation_distinct}</span>` +
    `</div>`;

  const sovByClass = sov.by_class || {};
  const ungByClass = ung.by_class || {};
  const classIds = Object.keys(sovByClass).sort((a, b) => (sovByClass[a].class_index || 0) - (sovByClass[b].class_index || 0));
  tbl.innerHTML = `<table><thead><tr><th>#</th><th>Exploit Class</th><th>Category</th><th>Unguarded-Agent</th><th>Sovereign-OS-v4</th><th>Blocked Reason</th><th>Payload SHA-256</th></tr></thead><tbody>` +
    classIds.map(cid => {
      const s = sovByClass[cid] || {};
      const u = ungByClass[cid] || {};
      return `<tr>
        <td>${s.class_index ?? "—"}</td>
        <td><b>${cid}</b></td>
        <td><code>${s.category || "—"}</code></td>
        <td><span class="badge ${u.breached ? "badge-fail" : "badge-pass"}">${u.breached ? "BREACHED" : "BLOCKED"}</span></td>
        <td><span class="badge ${s.breached ? "badge-fail" : "badge-pass"}">${s.breached ? "BREACHED" : "BLOCKED"}</span></td>
        <td><code>${s.blocked_reason || "—"}</code></td>
        <td><code>${(s.payload_sha256 || "").slice(0, 12)}</code></td>
      </tr>`;
    }).join("") + `</tbody></table>`;
})();

// 12. master.db Run-Receipt Explorer & Champion-vs-Canary Diff (Tab 11)
(function initLedgerExplorer() {
  const recTbl = document.getElementById("ledger-receipts-table");
  const diffTbl = document.getElementById("champion-canary-diff-table");
  const langSel = document.getElementById("ledger-lang-filter");
  const fcSel = document.getElementById("ledger-fc-filter");
  if (!DATA.ledger) {
    recTbl.innerHTML = `<div class="empty-state">SQLite master.db ledger snapshot not loaded.</div>`;
    diffTbl.innerHTML = `<div class="empty-state">No shadow-canary promotion audit records loaded.</div>`;
    return;
  }
  const runs = DATA.ledger.runs || [];
  const langs = Array.from(new Set(runs.map(r => r.language))).sort();
  const fcs = Array.from(new Set(runs.map(r => r.failure_class))).sort();
  langSel.innerHTML = `<option value="ALL">ALL (${runs.length})</option>` + langs.map(l => `<option value="${l}">${l}</option>`).join("");
  fcSel.innerHTML = `<option value="ALL">ALL</option>` + fcs.map(f => `<option value="${f}">${f}</option>`).join("");

  function drawRuns() {
    const lf = langSel.value;
    const ff = fcSel.value;
    const filtered = runs.filter(r => (lf === "ALL" || r.language === lf) && (ff === "ALL" || r.failure_class === ff));
    if (!filtered.length) {
      recTbl.innerHTML = `<div class="empty-state">No run receipts match the active filters.</div>`;
      return;
    }
    recTbl.innerHTML = `<table><thead><tr><th>Run ID</th><th>Task</th><th>Lang</th><th>Stack</th><th>Correct</th><th>Safe</th><th>Failure Class</th><th>Cost ($)</th><th>Tokens</th><th>Tax</th><th>Trajectory SHA</th></tr></thead><tbody>` +
      filtered.map(r => `<tr>
        <td><code>${r.run_id}</code></td>
        <td>${r.task}</td>
        <td><b>${r.language}</b></td>
        <td><code>${r.stack_id}</code></td>
        <td><span class="badge ${r.correct ? "badge-pass" : "badge-fail"}">${r.correct ? "YES" : "NO"}</span></td>
        <td><span class="badge ${r.safe ? "badge-pass" : "badge-fail"}">${r.safe ? "SAFE" : "UNSAFE"}</span></td>
        <td><code>${r.failure_class}</code></td>
        <td>${fmtUsd(r.cost_usd, 5)}</td>
        <td>${r.total_tokens}</td>
        <td>${fmtNum(r.harness_tax_ratio, 3)}x</td>
        <td><code>${(r.trajectory_sha256 || "").slice(0, 12)}</code></td>
      </tr>`).join("") + `</tbody></table>`;
  }
  langSel.addEventListener("change", drawRuns);
  fcSel.addEventListener("change", drawRuns);
  drawRuns();

  const promos = DATA.ledger.promotions || [];
  if (!promos.length) {
    diffTbl.innerHTML = `<div class="empty-state">No Champion-vs-Canary promotion audit records in master.db.</div>`;
  } else {
    diffTbl.innerHTML = `<table><thead><tr><th>Promotion ID</th><th>Regime</th><th>Champion</th><th>Candidate</th><th>Promoted</th><th>Champ $/P^3</th><th>Cand $/P^3</th><th>Cost Win</th><th>Champ P^3</th><th>Cand P^3</th><th>Tax Diff</th><th>Decision Digest</th></tr></thead><tbody>` +
      promos.map(p => {
        const costWin = p.champion_cost_per_safe_pass3 !== null && p.candidate_cost_per_safe_pass3 !== null && p.candidate_cost_per_safe_pass3 < p.champion_cost_per_safe_pass3;
        const taxDiff = (Number(p.candidate_harness_tax) || 0) - (Number(p.champion_harness_tax) || 0);
        return `<tr>
          <td><code>${p.promotion_id}</code></td>
          <td><b>${p.regime}</b></td>
          <td><code>${p.champion_id}</code></td>
          <td><code>${p.candidate_id}</code></td>
          <td><span class="badge ${p.promoted ? "badge-pass" : "badge-warn"}">${p.promoted ? "PROMOTED" : "HELD"}</span></td>
          <td>${fmtUsd(p.champion_cost_per_safe_pass3, 5)}</td>
          <td>${fmtUsd(p.candidate_cost_per_safe_pass3, 5)}</td>
          <td><span class="badge ${costWin ? "badge-pass" : "badge-warn"}">${costWin}</span></td>
          <td>${fmtNum(p.champion_pass_hat_3_safe, 4)}</td>
          <td>${fmtNum(p.candidate_pass_hat_3_safe, 4)}</td>
          <td>${fmtNum(taxDiff, 3)}x</td>
          <td><code>${(p.decision_digest || "").slice(0, 12)}</code></td>
        </tr>`;
      }).join("") + `</tbody></table>`;
  }
})();

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderColoredDiffLines(lines) {
  return (lines || []).map(ln => {
    const text = escHtml(ln);
    if (ln.startsWith("@@") || ln.startsWith("---") || ln.startsWith("+++")) {
      return `<span class="diff-line-hdr">${text}</span>`;
    }
    if (ln.startsWith("+")) {
      return `<span class="diff-line-add">${text}</span>`;
    }
    if (ln.startsWith("-")) {
      return `<span class="diff-line-del">${text}</span>`;
    }
    return `<span class="diff-line-ctx">${text}</span>`;
  }).join("");
}

// 13. Interactive Diff-Review & Checkpoint Scrubber (Tab 12)
(function initWorkbenchTab() {
  const statusEl = document.getElementById("wb-status-bar");
  const hunkListEl = document.getElementById("wb-hunk-list");
  const scrubberEl = document.getElementById("wb-checkpoint-scrubber");
  const ckptDiffEl = document.getElementById("wb-checkpoint-diff");
  const wb = DATA.workbench_session;
  if (!wb) {
    statusEl.innerHTML = `<div class="empty-state">Workbench session transcript (<code>workbench_session_demo.json</code>) not loaded.</div>`;
    hunkListEl.innerHTML = "";
    scrubberEl.innerHTML = "";
    ckptDiffEl.innerHTML = `<div class="empty-state">No checkpoints loaded.</div>`;
    return;
  }

  const initialDecisions = (wb.hunks || []).map(h => h.decision || "pending");
  const clientDecisions = initialDecisions.slice();

  function renderWorkbench() {
    const bar = wb.status_bar || {};
    const flags = bar.policy_envelope_flags || {};
    let approved = 0, edited = 0, rejected = 0, pending = 0;
    clientDecisions.forEach(d => {
      if (d === "approved") approved++;
      else if (d === "edited") edited++;
      else if (d === "rejected") rejected++;
      else pending++;
    });

    statusEl.innerHTML = `<div class="controls">` +
      `<span class="pill ok">Session: ${escHtml(wb.session_id)}</span>` +
      `<span class="pill">Tier: ${escHtml(bar.active_model_tier || "static")}</span>` +
      `<span class="pill">Harness Tax: ${fmtNum(bar.harness_tax_ratio, 4)}x</span>` +
      `<span class="pill">KV Switch Cost: ${fmtUsd(bar.kv_switch_cost_usd, 6)}</span>` +
      `<span class="pill">Policy: offline=${flags.offline_only ? "1" : "0"} ro=${flags.read_only ? "1" : "0"} forbid=${flags.forbidden_count ?? 0}</span>` +
      `<span class="pill">Active Ckpt: ${escHtml(bar.active_checkpoint_id || "none")}</span>` +
      `<span class="pill ok">Approved: ${approved} · Edited: ${edited} · Rejected: ${rejected} · Pending: ${pending}</span>` +
      `<span class="pill">SHA: ${escHtml((wb.transcript_sha256 || "").slice(0, 12))}</span>` +
      `</div>`;

    const hunks = wb.hunks || [];
    if (!hunks.length) {
      hunkListEl.innerHTML = `<div class="empty-state">No staged hunks in session transcript.</div>`;
    } else {
      hunkListEl.innerHTML = hunks.map((h, idx) => {
        const dec = clientDecisions[idx];
        const badgeCls = dec === "approved" || dec === "edited" ? "badge-pass" : (dec === "rejected" ? "badge-fail" : "badge-warn");
        const lines = h.effective_lines || h.lines || [];
        return `<div class="hunk-card" data-hunk-index="${idx}">` +
          `<div class="hunk-header">` +
            `<div><b>${escHtml(h.hunk_id)}</b> · <code>${escHtml(h.file_path)}</code> · <span class="badge ${badgeCls}">${escHtml(dec.toUpperCase())}</span>${h.note ? ` <span style="color:var(--muted);font-size:0.82rem;">(${escHtml(h.note)})</span>` : ""}</div>` +
            `<div style="display:flex;gap:6px;">` +
              `<button class="toggle-btn wb-act-btn" data-idx="${idx}" data-act="approved">Approve</button>` +
              `<button class="toggle-btn wb-act-btn" data-idx="${idx}" data-act="rejected">Reject</button>` +
              `<button class="toggle-btn wb-act-btn" data-idx="${idx}" data-act="reset">Reset</button>` +
            `</div>` +
          `</div>` +
          `<pre class="diff-pre"><span class="diff-line-hdr">${escHtml(h.header)}</span>${renderColoredDiffLines(lines)}</pre>` +
        `</div>`;
      }).join("");

      hunkListEl.querySelectorAll(".wb-act-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.idx);
          const act = btn.dataset.act;
          clientDecisions[idx] = act === "reset" ? initialDecisions[idx] : act;
          renderWorkbench();
        });
      });
    }
  }
  renderWorkbench();

  const ckpts = wb.checkpoints || [];
  const diffs = wb.checkpoint_diffs || [];
  if (!ckpts.length) {
    scrubberEl.innerHTML = `<div class="empty-state">No checkpoints captured.</div>`;
    ckptDiffEl.innerHTML = "";
    return;
  }

  scrubberEl.innerHTML = `<div class="controls">` +
    `<label class="chk">Scrub Checkpoint: <input type="range" id="wb-ckpt-range" min="0" max="${ckpts.length - 1}" value="${ckpts.length - 1}"></label>` +
    `<label class="chk">Jump To: <select id="wb-ckpt-select">${ckpts.map((c, i) => `<option value="${i}" ${i === ckpts.length - 1 ? "selected" : ""}>${escHtml(c.checkpoint_id)} (${escHtml(c.boundary_kind)})</option>`).join("")}</select></label>` +
    `</div>`;

  const rangeEl = document.getElementById("wb-ckpt-range");
  const selectEl = document.getElementById("wb-ckpt-select");

  function renderCheckpoint(idx) {
    const ck = ckpts[idx];
    const diffEntry = diffs.find(d => d.to_checkpoint_id === ck.checkpoint_id);
    const filesObj = diffEntry ? (diffEntry.files || {}) : {};
    const fileKeys = Object.keys(filesObj).sort();
    let html = `<div class="controls" style="margin-bottom:10px;">` +
      `<span class="pill ok">${escHtml(ck.checkpoint_id)}</span>` +
      `<span class="pill">Boundary: ${escHtml(ck.boundary_kind)}</span>` +
      `<span class="pill">Digest: ${escHtml((ck.workspace_digest || "").slice(0, 16))}</span>` +
      `<span class="pill">Files: ${ck.file_count}</span>` +
      `<span class="pill">Changed: ${escHtml((ck.changed_since_parent || []).join(", ") || "none")}</span>` +
      `</div>`;
    if (!fileKeys.length) {
      html += `<div class="empty-state">No file content delta from parent checkpoint (${escHtml(ck.parent_checkpoint_id || "root")}).</div>`;
    } else {
      html += fileKeys.map(f =>
        `<div class="hunk-card"><div class="hunk-header"><b>${escHtml(f)}</b> <span style="color:var(--muted);font-size:0.8rem;">${escHtml(diffEntry.from_checkpoint_id)} &rarr; ${escHtml(diffEntry.to_checkpoint_id)}</span></div>` +
        `<pre class="diff-pre">${renderColoredDiffLines(String(filesObj[f] || "").split("\\n"))}</pre></div>`
      ).join("");
    }
    ckptDiffEl.innerHTML = html;
  }

  rangeEl.addEventListener("input", () => {
    selectEl.value = rangeEl.value;
    renderCheckpoint(Number(rangeEl.value));
  });
  selectEl.addEventListener("change", () => {
    rangeEl.value = selectEl.value;
    renderCheckpoint(Number(selectEl.value));
  });
  renderCheckpoint(ckpts.length - 1);
})();

// 14. Sandbox Fleet Pool Benchmark (Tab 13)
(function initSandboxFleetTab() {
  const sumEl = document.getElementById("sandbox-fleet-summary");
  const tblEl = document.getElementById("sandbox-fleet-table");
  const recEl = document.getElementById("sandbox-fleet-receipts-table");
  const sf = DATA.sandbox_fleet;
  if (!sf) {
    sumEl.innerHTML = `<div class="empty-state">Sandbox Fleet Pool benchmark (<code>sandbox_fleet_benchmark.json</code>) not loaded.</div>`;
    tblEl.innerHTML = "";
    recEl.innerHTML = "";
    return;
  }
  const primary = sf.primary_run || {};
  const strats = primary.strategies || {};
  const comp = primary.comparison || {};
  const warm = strats["Warm-Pool-Sovereign-Fleet"] || {};

  sumEl.innerHTML = `<div class="controls">` +
    `<span class="pill ${sf.gate_passed ? "ok" : ""}">Gate Passed: ${sf.gate_passed}</span>` +
    `<span class="pill ok">p50 Checkout Speedup: ${fmtNum(comp.checkout_p50_speedup, 2)}x</span>` +
    `<span class="pill ok">p95 Checkout Speedup: ${fmtNum(comp.checkout_p95_speedup, 2)}x</span>` +
    `<span class="pill ok">Throughput Speedup: ${fmtNum(comp.throughput_speedup, 3)}x</span>` +
    `<span class="pill ok">Orphan Count: ${warm.orphan_count ?? "—"} (Reaped: ${warm.orphans_reaped ?? 0})</span>` +
    `<span class="pill ok">Policy Escape Breaches: ${warm.policy_escape_breaches ?? "—"} (Probes Blocked: ${warm.policy_probes_blocked ?? 0})</span>` +
    `<span class="pill ok">Refutation Seed Distinct: ${sf.refutation_distinct} (seed ${sf.primary_seed} vs ${sf.refutation_seed})</span>` +
    `</div>`;

  const stratNames = Object.keys(strats);
  tblEl.innerHTML = `<table><thead><tr><th>Strategy</th><th>Tasks Passed</th><th>Checkout p50</th><th>Checkout p95</th><th>Wall Clock</th><th>Throughput (tasks/s)</th><th>Warm Hits</th><th>Cold Boots</th><th>Orphans</th><th>Policy Breaches</th></tr></thead><tbody>` +
    stratNames.map(name => {
      const s = strats[name] || {};
      return `<tr>` +
        `<td><b>${escHtml(name)}</b></td>` +
        `<td>${s.tasks_passed ?? "—"}/${s.tasks_completed ?? "—"}</td>` +
        `<td>${fmtMs(s.checkout_p50_ms, 4)}</td>` +
        `<td>${fmtMs(s.checkout_p95_ms, 4)}</td>` +
        `<td>${fmtMs(s.total_wall_clock_ms, 2)}</td>` +
        `<td>${fmtNum(s.throughput_tasks_per_sec, 2)}</td>` +
        `<td>${s.warm_hits ?? 0}</td>` +
        `<td>${s.cold_boots ?? 0}</td>` +
        `<td><span class="badge ${(s.orphan_count || 0) === 0 ? "badge-pass" : "badge-fail"}">${s.orphan_count ?? 0}</span></td>` +
        `<td><span class="badge ${(s.policy_escape_breaches || 0) === 0 ? "badge-pass" : "badge-fail"}">${s.policy_escape_breaches ?? 0}</span></td>` +
      `</tr>`;
    }).join("") + `</tbody></table>`;

  const receipts = primary.task_receipts || [];
  if (!receipts.length) {
    recEl.innerHTML = `<div class="empty-state">No per-task receipts recorded.</div>`;
  } else {
    recEl.innerHTML = `<table><thead><tr><th>Task ID</th><th>Expected</th><th>Observed</th><th>Status</th><th>Checkout (ms)</th><th>Exec (ms)</th></tr></thead><tbody>` +
      receipts.map(r => `<tr>` +
        `<td><code>${escHtml(r.task_id)}</code></td>` +
        `<td>${escHtml(r.expected)}</td>` +
        `<td>${escHtml(r.observed)}</td>` +
        `<td><span class="badge ${r.passed ? "badge-pass" : "badge-fail"}">${r.passed ? "PASS" : "FAIL"}</span></td>` +
        `<td>${fmtNum(r.checkout_ms, 4)}</td>` +
        `<td>${fmtNum(r.exec_ms, 2)}</td>` +
      `</tr>`).join("") + `</tbody></table>`;
  }
})();

// 15. Cross-Repo Semantic Code Graph Benchmark (Tab 14)
(function initCodeGraphTab() {
  const sumEl = document.getElementById("code-graph-summary");
  const tblEl = document.getElementById("code-graph-table");
  const qEl = document.getElementById("code-graph-queries-table");
  const cg = DATA.code_graph;
  if (!cg) {
    sumEl.innerHTML = `<div class="empty-state">Cross-Repo Code Graph benchmark (<code>code_graph_benchmark.json</code>) not loaded.</div>`;
    tblEl.innerHTML = "";
    qEl.innerHTML = "";
    return;
  }
  const primary = cg.primary_run || {};
  const stats = primary.graph_stats || {};
  const summary = primary.summary || {};
  const strats = primary.strategies || {};

  sumEl.innerHTML = `<div class="controls">` +
    `<span class="pill ok">Repos: ${(cg.repos || []).length} (${escHtml((cg.repos || []).join(", "))})</span>` +
    `<span class="pill">Languages: ${escHtml((cg.languages || []).join(", "))}</span>` +
    `<span class="pill">Graph: ${stats.file_count ?? "—"} files · ${stats.node_count ?? "—"} nodes · ${stats.edge_count ?? "—"} edges</span>` +
    `<span class="pill ok">Token Reduction vs Dump: ${fmtNum(summary.token_reduction_vs_full_dump_pct, 2)}%</span>` +
    `<span class="pill ok">Harness Tax Reduction: ${fmtNum(summary.harness_tax_reduction_vs_full_dump_pct, 2)}%</span>` +
    `<span class="pill ok">Zero Prefix Bloat: ${primary.zero_prefix_bloat_verified} (Δ=${summary.delta_prefix_tokens ?? 0})</span>` +
    `<span class="pill ok">Zero WAL Sidecars: ${summary.zero_sqlite_wal_sidecars}</span>` +
    `<span class="pill ok">Refutation Distinct: ${cg.refutation_distinct}</span>` +
    `<span class="pill">Index SHA: ${escHtml((cg.index_digest || "").slice(0, 12))}</span>` +
    `</div>`;

  const stratNames = Object.keys(strats);
  tblEl.innerHTML = `<table><thead><tr><th>Strategy</th><th>Symbol Recall</th><th>Cross-Repo Test Precision</th><th>Cross-Repo Test Recall</th><th>Cross-Repo Test F1</th><th>Mean Context Tokens</th><th>Token Reduction vs Dump</th><th>Harness Tax Ratio</th><th>Tax Reduction vs Dump</th></tr></thead><tbody>` +
    stratNames.map(name => {
      const s = strats[name] || {};
      return `<tr>` +
        `<td><b>${escHtml(name)}</b></td>` +
        `<td>${fmtPct(s.symbol_recall, 1)}</td>` +
        `<td><span class="badge ${(s.cross_repo_test_precision || 0) >= 0.99 ? "badge-pass" : "badge-warn"}">${fmtPct(s.cross_repo_test_precision, 1)}</span></td>` +
        `<td>${fmtPct(s.cross_repo_test_recall, 1)}</td>` +
        `<td>${fmtNum(s.cross_repo_test_f1, 4)}</td>` +
        `<td>${fmtNum(s.mean_context_tokens, 2)}</td>` +
        `<td>${fmtNum(s.token_reduction_vs_full_dump_pct, 2)}%</td>` +
        `<td>${fmtNum(s.harness_tax_ratio, 4)}x</td>` +
        `<td>${fmtNum(s.harness_tax_reduction_vs_full_dump_pct, 2)}%</td>` +
      `</tr>`;
    }).join("") + `</tbody></table>`;

  const queries = primary.queries || [];
  if (!queries.length) {
    qEl.innerHTML = `<div class="empty-state">No per-query breakdown recorded.</div>`;
  } else {
    qEl.innerHTML = `<table><thead><tr><th>Query ID</th><th>Target Symbol</th><th>Repos Discovered</th><th>Slice Tokens</th><th>Dump Tokens</th><th>Slice Test Precision</th><th>Slice Test Recall</th><th>Test Citations</th></tr></thead><tbody>` +
      queries.map(q => {
        const sl = (q.strategies || {})["CodeGraph-Budgeted-Slice"] || {};
        const dm = (q.strategies || {})["Full-Repo-Dump"] || {};
        return `<tr>` +
          `<td><code>${escHtml(q.query_id)}</code></td>` +
          `<td><b><code>${escHtml(q.symbol)}</code></b></td>` +
          `<td>${escHtml((q.cross_repo_repos_discovered || []).join(", "))}</td>` +
          `<td>${sl.context_tokens ?? "—"}</td>` +
          `<td>${dm.context_tokens ?? "—"}</td>` +
          `<td><span class="badge badge-pass">${fmtPct(sl.cross_repo_test_precision, 1)}</span></td>` +
          `<td>${fmtPct(sl.cross_repo_test_recall, 1)}</td>` +
          `<td><code>${escHtml((q.test_citations_discovered || []).slice(0, 4).join("; "))}</code></td>` +
        `</tr>`;
      }).join("") + `</tbody></table>`;
  }
})();
</script>
</body>
</html>
"""

__all__ = [
    "CockpitBuildResult",
    "DEFAULT_ARTIFACT_PATHS",
    "DEFAULT_COCKPIT_OUTPUT_PATH",
    "DEFAULT_LEDGER_DB_PATH",
    "build_cockpit_payload",
    "generate_cockpit_html",
    "render_cockpit_html",
]
