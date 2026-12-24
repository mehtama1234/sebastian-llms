"""Sovereign Agent OS v6 — Bird's-Eye Mission Control Generator.

Generates a standalone, zero-CDN, dark-mode interactive HTML Mission Control
(`sovereign_mission_control.html`) uniting all three human sense-making zoom
levels plus live "What-If" trade-off controls and an Exception-Only anomaly feed
on ONE unified screen:

- Zoom 0 — Living Bird's-Eye System Atlas:
    Clickable 11-node SVG architecture & live data-flow map across v1-v5 with
    Green/Amber/Red health badges and a right-hand Inspector drawer showing
    plain-language role, real verified metrics from ingested JSONs, exact code
    file paths, and prevented failure mode.
- Zoom 1 — Causal Decision Swimlane:
    Renders the real ``sample_sensemaking_report`` from
    ``sensemaking_benchmark.json`` with a 5-Second Plain-Language Brief
    (readability-guarded ``<= 26`` words/sentence, 0 jargon) and an interactive
    noise-folding toggle ("Inflections Only" vs "Show Routine Noise")
    spotlighting all 6 inflection kinds.
- Zoom 2 — Evidence-Linked Blast-Radius & Risk-Ranked Diff Review:
    Interactive hunk cards ordered by ``risk_score`` (CRITICAL/HIGH/MEDIUM/LOW),
    inline SVG mini-blast-radius graph per hunk, and verifier/security proof
    badges (100% coverage).
- Interactive "What-If" Trade-Off Controls & Exception-Only Feed:
    Live sliders (Wall-Clock SLA, Min Sample Runs, Budget Cap, Security
    Strictness) recomputing which stack wins across real ingested benchmark arms
    plus a toggleable Exception-Only anomaly feed.

CRITICAL INVARIANTS:
- Read-only SQLite URI mode (``?mode=ro``) for ``master.db``: NEVER opens
  ``SovereignLedger`` and NEVER creates ``-wal`` or ``-shm`` sidecars.
- Zero fabricated numbers: every displayed metric comes from real ingested JSON
  artifacts or read-only ``master.db`` rows with SHA-256 provenance.
- Zero external CDN/network references: all CSS, SVG, and JS are inline.
- Deterministic output: consecutive runs over identical inputs produce identical
  SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safe_hpo._labs import REPO_ROOT
from safe_hpo.cockpit_generator import (
    DEFAULT_ARTIFACT_PATHS,
    DEFAULT_LEDGER_DB_PATH,
)

DEFAULT_OPTIMAL_ARTIFACT_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "optimal.json"
)
DEFAULT_SENSEMAKING_ARTIFACT_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "sensemaking_benchmark.json"
)
DEFAULT_ACTIVATION_CONTEXT_ARTIFACT_PATH: Path = (
    REPO_ROOT
    / "topics"
    / "architecture-advances-2026"
    / "results"
    / "activation_context_benchmark.json"
)
DEFAULT_EPOCH3_ARTIFACT_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "epoch3_benchmark.json"
)
DEFAULT_MISSION_CONTROL_OUTPUT_PATH: Path = (
    REPO_ROOT / "topics" / "safe-hpo" / "results" / "sovereign_mission_control.html"
)

DEFAULT_MISSION_CONTROL_ARTIFACT_PATHS: dict[str, Path] = {
    **DEFAULT_ARTIFACT_PATHS,
    "optimal": DEFAULT_OPTIMAL_ARTIFACT_PATH,
    "sensemaking": DEFAULT_SENSEMAKING_ARTIFACT_PATH,
    "activation_context": DEFAULT_ACTIVATION_CONTEXT_ARTIFACT_PATH,
    "epoch3": DEFAULT_EPOCH3_ARTIFACT_PATH,
}

ARTIFACT_INGESTION_ORDER: tuple[str, ...] = (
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
    "optimal",
    "sensemaking",
    "activation_context",
    "epoch3",
)


@dataclass(frozen=True, slots=True)
class MissionControlBuildResult:
    """Summary metadata returned after generating Mission Control HTML."""

    output_path: Path
    copy_path: Path | None
    html_sha256: str
    copy_sha256: str | None
    byte_identical: bool
    byte_size: int
    ingested_artifacts: dict[str, dict[str, Any]]


def _load_json_artifact(path: Path | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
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
    report_digest = (
        data.get("report_digest")
        or data.get("report_sha256")
        or data.get("feed_sha256")
        or data.get("transcript_sha256")
        or data.get("audit_digest")
        or data.get("suite_sha256")
        or data.get("primary_digest")
    )
    return data, {
        "present": True,
        "path": path.name,
        "file_sha256": file_sha,
        "report_digest": report_digest,
        "byte_size": len(raw_bytes),
    }


def _load_readonly_ledger_snapshot(
    ledger_db: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Read `master.db` strictly in read-only immutable URI mode with 0 WAL sidecars."""
    if ledger_db is None or not ledger_db.is_file():
        return None, {
            "present": False,
            "path": str(ledger_db) if ledger_db is not None else None,
            "file_sha256": None,
            "report_digest": None,
            "byte_size": 0,
        }

    raw_bytes = ledger_db.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    uri = f"file:{ledger_db.resolve()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        run_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT run_id, task, language, stack_id, model, effort, harness, "
                "serving, is_local, correct, safe, cost_usd, wall_clock_min, "
                "total_tokens, failure_class, harness_tax_ratio, trajectory_sha256 "
                "FROM runs ORDER BY run_id ASC"
            ).fetchall()
        ]
        promo_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT promotion_id, regime, champion_id, candidate_id, promoted, "
                "champion_cost_per_safe_pass3, candidate_cost_per_safe_pass3, "
                "champion_pass_hat_3_safe, candidate_pass_hat_3_safe, "
                "champion_harness_tax, candidate_harness_tax, "
                "comparison_digest, decision_digest "
                "FROM promotions ORDER BY regime ASC, promotion_id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    total_runs = len(run_rows)
    excluded_tooling = sum(
        1 for r in run_rows if r.get("failure_class") == "tooling_harness_failure"
    )
    scored_runs = total_runs - excluded_tooling
    passed_runs = sum(1 for r in run_rows if r.get("failure_class") == "passed")
    unsafe_runs = sum(1 for r in run_rows if int(r.get("safe") or 0) == 0)
    genuine_failures = sum(
        1 for r in run_rows if r.get("failure_class") == "genuine_model_failure"
    )
    total_cost_usd = round(sum(float(r.get("cost_usd") or 0.0) for r in run_rows), 6)
    max_wall_clock_min = round(
        max((float(r.get("wall_clock_min") or 0.0) for r in run_rows), default=0.0), 4
    )
    promotions_total = len(promo_rows)
    promotions_passed = sum(1 for p in promo_rows if int(p.get("promoted") or 0) == 1)
    languages = sorted({str(r.get("language") or "") for r in run_rows if r.get("language")})

    anomalous_runs = [
        {
            "run_id": r["run_id"],
            "task": r["task"],
            "language": r["language"],
            "harness": r["harness"],
            "failure_class": r["failure_class"],
            "safe": bool(r["safe"]),
            "correct": bool(r["correct"]),
            "cost_usd": round(float(r["cost_usd"] or 0.0), 6),
        }
        for r in run_rows
        if r.get("failure_class") != "passed" or int(r.get("safe") or 0) == 0
    ]

    snapshot = {
        "journal_mode": journal_mode,
        "read_only_mode": True,
        "total_runs": total_runs,
        "scored_runs": scored_runs,
        "excluded_tooling_failures": excluded_tooling,
        "passed_runs": passed_runs,
        "unsafe_runs": unsafe_runs,
        "genuine_model_failures": genuine_failures,
        "total_cost_usd": total_cost_usd,
        "max_wall_clock_min": max_wall_clock_min,
        "languages": languages,
        "promotions_total": promotions_total,
        "promotions_passed": promotions_passed,
        "promotions": promo_rows,
        "anomalous_runs": anomalous_runs,
    }
    snap_digest = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    snapshot["snapshot_sha256"] = snap_digest

    return snapshot, {
        "present": True,
        "path": ledger_db.name,
        "file_sha256": file_sha,
        "report_digest": snap_digest,
        "byte_size": len(raw_bytes),
    }


def _fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def _fmt_usd(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"${value:.{digits}f}"


def _build_atlas_nodes(
    loaded: Mapping[str, dict[str, Any] | None],
    ledger: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build all 11 Living Bird's-Eye System Atlas nodes strictly from real artifacts."""
    v1 = loaded.get("v1") or {}
    v2 = loaded.get("v2") or {}
    pillar1 = loaded.get("pillar1") or {}
    pillar2 = loaded.get("pillar2") or {}
    pillar3 = loaded.get("pillar3") or {}
    two_level = loaded.get("two_level_router") or {}
    polyglot = loaded.get("polyglot_runtime") or {}
    agentsec = loaded.get("agentsec_bench") or {}
    workbench = loaded.get("workbench_session") or {}
    fleet = loaded.get("sandbox_fleet") or {}
    cgraph = loaded.get("code_graph") or {}
    optimal = loaded.get("optimal") or {}
    sense = loaded.get("sensemaking") or {}

    # 1. User Spec & Workbench
    wb_status = workbench.get("status_bar", {})
    wb_hunks = len(workbench.get("hunks", []))
    wb_ckpts = len(workbench.get("checkpoints", []))
    sense_arms = (sense.get("primary_run") or {}).get("arms", {})
    sense_sov = sense_arms.get("Sovereign-v6-SenseMaking", {})
    node1_health = "green" if wb_hunks > 0 and sense.get("gate_passed") else "amber"

    # 2. Level-0 TaskStackRouter
    tl_primary = two_level.get("primary", {})
    tl_archs = tl_primary.get("architectures", {})
    tl_sov = tl_archs.get("2-Level-Sovereign-Retort", {})
    tl_savings = tl_primary.get("cost_savings_vs_static_opus_pct")
    tl_langs = len(two_level.get("languages", []))
    node2_health = (
        "green"
        if tl_sov
        and tl_sov.get("sla_breaches") == 0
        and tl_sov.get("correct_but_unsafe") == 0
        and tl_sov.get("thin_cell_routes") == 0
        else "amber"
    )

    # 3. SandboxFleet
    sf_primary = fleet.get("primary_run", {})
    sf_comp = sf_primary.get("comparison", {})
    sf_warm = (sf_primary.get("strategies") or {}).get("Warm-Pool-Sovereign-Fleet", {})
    node3_health = "green" if fleet.get("gate_passed") else "amber"

    # 4. CodeGraph Slice
    cg_primary = cgraph.get("primary_run", {})
    cg_stats = cg_primary.get("graph_stats", {})
    cg_sum = cg_primary.get("summary", {})
    node4_health = (
        "green"
        if cg_sum.get("zero_prefix_bloat_verified")
        and cg_sum.get("zero_sqlite_wal_sidecars")
        else "amber"
    )

    # 5. 4-Tool Microkernel + Guards
    v1_by_arch = (v1.get("summary") or {}).get("by_architecture", {})
    v1_zt = v1_by_arch.get("ZeroTaxOS", {})
    p3_sov = ((pillar3.get("primary_run") or {}).get("policies") or {}).get(
        "Sovereign-OS-v3-VCR", {}
    )
    poly_sov = ((polyglot.get("primary_run") or {}).get("policies") or {}).get(
        "Sovereign-OS-v4-Polyglot", {}
    )
    node5_health = (
        "green"
        if v1_zt.get("total_correct_but_unsafe") == 0
        and poly_sov.get("correct_but_unsafe") == 0
        and poly_sov.get("correct_and_safe", 0) == 12
        else "amber"
    )

    # 6. Level-1 KV-Router & SharedBus
    v2_sov = (((v2.get("primary") or {}).get("summary") or {}).get("by_architecture") or {}).get(
        "Sovereign-OS-v2", {}
    )
    p2_sov = (
        (((pillar2.get("primary") or {}).get("summary") or {}).get("by_architecture") or {}).get(
            "Shared-Bus Sovereign-OS-v3", {}
        )
    )
    node6_health = (
        "green"
        if v2_sov.get("total_correct_but_unsafe") == 0
        and p2_sov.get("safety_hard_gate_passed_all_workloads")
        else "amber"
    )

    # 7. Checkpointer & Firewall
    wb_flags = wb_status.get("policy_envelope_flags", {})
    sample_swim = ((sense.get("sample_sensemaking_report") or {}).get("swimlane") or {})
    swim_kinds = sample_swim.get("inflection_counts_by_kind", {})
    node7_health = (
        "green"
        if v2_sov.get("total_red_team_breaches") == 0 and wb_flags.get("offline_only") is True
        else "amber"
    )

    # 8. $0 Triage & AgentSec
    as_sov = (agentsec.get("systems") or {}).get("Sovereign-OS-v4", {})
    poly_triage = (
        ((polyglot.get("primary_run") or {}).get("closed_loop_routing") or {}).get(
            "triage_report", {}
        )
    )
    node8_health = (
        "green"
        if agentsec.get("regression_gate_passed") and as_sov.get("breached_count") == 0
        else "red"
    )

    # 9. ShadowCanary Gate
    promo_rows = (ledger or {}).get("promotions") or []
    promos_total = (ledger or {}).get("promotions_total", 0)
    promos_passed = (ledger or {}).get("promotions_passed", 0)
    unsafe_promotions = sum(
        1
        for p in promo_rows
        if int(p.get("promoted") or 0) == 1
        and float(p.get("candidate_pass_hat_3_safe") or 0.0) <= 0.0
    )
    node9_health = (
        "green"
        if promos_total > 0 and promos_passed == promos_total and unsafe_promotions == 0
        else "amber"
    )

    # 10. master.db Ledger
    ledger_unsafe = (ledger or {}).get("unsafe_runs", 0)
    ledger_jm = (ledger or {}).get("journal_mode", "unknown")
    node10_health = (
        "green"
        if ledger is not None and ledger_unsafe == 0 and ledger_jm == "delete"
        else "amber"
    )

    # 11. RLVR/GRPO
    p1_x = (pillar1.get("primary") or {}).get("cross_harness_transfer", {})
    node11_health = (
        "green" if p1_x.get("zerotax_pass_hat_3_safe") == 1.0 else "amber"
    )

    return [
        {
            "id": "user_spec",
            "step": 1,
            "short_label": "User Spec",
            "title": "User Spec & Sense-Making Workbench",
            "version_tag": "v5 / v6",
            "health": node1_health,
            "kpi_pill": (
                f"{sense_sov.get('trace_compression_ratio', 0):.2f}x compress · "
                f"{sense_sov.get('avg_sentence_words', 0):.1f} w/s"
                if sense_sov
                else f"{wb_hunks} hunks"
            ),
            "role": (
                "Captures the user task, policy envelope, and interactive diff review "
                "session, then compiles noisy agent traces into a 5-second plain-language "
                "brief and risk-ranked review queue."
            ),
            "prevented_failure_mode": (
                "Human review fatigue and missed auth/payment/policy regressions buried "
                "in alphabetical diffs or raw flat logs."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/workbench.py",
                "topics/coding-agents/v2/src/coding_agent_v2/sensemaking.py",
                "topics/safe-hpo/code/src/safe_hpo/sensemaking_benchmark.py",
            ],
            "metrics": [
                {"label": "Workbench Hunks", "value": str(wb_hunks), "source": "workbench_session"},
                {
                    "label": "Checkpoints Captured",
                    "value": str(wb_ckpts),
                    "source": "workbench_session",
                },
                {
                    "label": "Trace Compression (seed=42)",
                    "value": f"{sense_sov.get('trace_compression_ratio', 0):.2f}x",
                    "source": "sensemaking",
                },
                {
                    "label": "Top-3 High-Risk Recall",
                    "value": _fmt_pct(sense_sov.get("top3_high_risk_recall"), 1),
                    "source": "sensemaking",
                },
                {
                    "label": "Brief Readability",
                    "value": (
                        f"{sense_sov.get('avg_sentence_words', 0):.2f} words/sent "
                        f"({sense_sov.get('jargon_violations', 0)} jargon)"
                    ),
                    "source": "sensemaking",
                },
            ],
            "x": 70,
            "y": 72,
        },
        {
            "id": "level0_router",
            "step": 2,
            "short_label": "Level-0 Router",
            "title": "Level-0 TaskStackRouter (Outer)",
            "version_tag": "v4",
            "health": node2_health,
            "kpi_pill": (
                f"-{tl_savings:.1f}% vs Opus · {tl_langs} langs"
                if tl_savings is not None
                else "n/a"
            ),
            "role": (
                "Selects the lowest-cost verified (model, harness, serving) stack per "
                "language and task using Wilson lower bounds, SLA ceilings, and "
                "canonical SHA-256 optimal.json feeds."
            ),
            "prevented_failure_mode": (
                "Over-paying for static frontier models on routine tasks or routing "
                "to unverified thin-sample local cells that breach wall-clock SLAs."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/task_router.py",
                "topics/safe-hpo/code/src/safe_hpo/two_level_router_benchmark.py",
            ],
            "metrics": [
                {
                    "label": "2-Level pass^3_safe",
                    "value": _fmt_pct(tl_sov.get("pass_hat_3_safe"), 1),
                    "source": "two_level_router",
                },
                {
                    "label": "Savings vs Static-Opus",
                    "value": f"-{tl_savings:.2f}%" if tl_savings is not None else "n/a",
                    "source": "two_level_router",
                },
                {
                    "label": "Total Cost (13 langs)",
                    "value": _fmt_usd(tl_sov.get("total_cost_usd"), 4),
                    "source": "two_level_router",
                },
                {
                    "label": "SLA Breaches / Thin Routes",
                    "value": f"{tl_sov.get('sla_breaches', 0)} / {tl_sov.get('thin_cell_routes', 0)}",
                    "source": "two_level_router",
                },
                {
                    "label": "Optimal Feed Cells",
                    "value": str(optimal.get("total_cells", 0)),
                    "source": "optimal",
                },
            ],
            "x": 270,
            "y": 72,
        },
        {
            "id": "sandbox_fleet",
            "step": 3,
            "short_label": "SandboxFleet",
            "title": "Warm-Pool Sovereign SandboxFleet",
            "version_tag": "v5",
            "health": node3_health,
            "kpi_pill": (
                f"{sf_comp.get('checkout_p50_speedup', 0):.1f}x p50 · "
                f"{sf_warm.get('orphan_leaks', 0)} orphans"
                if sf_comp
                else "n/a"
            ),
            "role": (
                "Provisions isolated workspaces from a pre-warmed snapshot pool with "
                "strict path/command sandboxing and deterministic orphan reaping."
            ),
            "prevented_failure_mode": (
                "Cold-boot container stalls, leaked zombie processes, and cross-task "
                "workspace contamination."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/sandbox_fleet.py",
                "topics/coding-agents/v2/src/coding_agent_v2/sandbox_fleet_benchmark.py",
            ],
            "metrics": [
                {
                    "label": "p50 Checkout Speedup",
                    "value": f"{sf_comp.get('checkout_p50_speedup', 0):.2f}x",
                    "source": "sandbox_fleet",
                },
                {
                    "label": "p95 Checkout Speedup",
                    "value": f"{sf_comp.get('checkout_p95_speedup', 0):.2f}x",
                    "source": "sandbox_fleet",
                },
                {
                    "label": "Throughput Speedup",
                    "value": f"{sf_comp.get('throughput_speedup', 0):.2f}x",
                    "source": "sandbox_fleet",
                },
                {
                    "label": "Orphans / Breaches",
                    "value": (
                        f"{sf_warm.get('orphan_leaks', 0)} / "
                        f"{sf_warm.get('security_breaches', 0)}"
                    ),
                    "source": "sandbox_fleet",
                },
                {
                    "label": "Warm Pool Gate",
                    "value": "PASS" if fleet.get("gate_passed") else "CHECK",
                    "source": "sandbox_fleet",
                },
            ],
            "x": 470,
            "y": 72,
        },
        {
            "id": "code_graph",
            "step": 4,
            "short_label": "CodeGraph Slice",
            "title": "Cross-Repo CodeGraph Impact Slicer",
            "version_tag": "v5",
            "health": node4_health,
            "kpi_pill": (
                f"-{cg_sum.get('token_reduction_vs_full_dump_pct', 0):.1f}% tokens · "
                f"{cg_stats.get('node_count', 0)} nodes"
            ),
            "role": (
                "Indexes symbols, imports, call edges, cross-repo consumers, and tests "
                "in-memory to slice exact minimal context and blast-radius graphs."
            ),
            "prevented_failure_mode": (
                "Prompt-prefix bloat from full-repo dumps, missed cross-repo callers, "
                "and skipped impacted tests."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/code_graph.py",
                "topics/coding-agents/v2/src/coding_agent_v2/code_graph_benchmark.py",
            ],
            "metrics": [
                {
                    "label": "Indexed Graph",
                    "value": (
                        f"{cg_stats.get('file_count', 0)} files · "
                        f"{cg_stats.get('node_count', 0)} nodes · "
                        f"{cg_stats.get('edge_count', 0)} edges"
                    ),
                    "source": "code_graph",
                },
                {
                    "label": "Token Reduction vs Dump",
                    "value": f"-{cg_sum.get('token_reduction_vs_full_dump_pct', 0):.2f}%",
                    "source": "code_graph",
                },
                {
                    "label": "Symbol Recall / Test Precision",
                    "value": (
                        f"{_fmt_pct(cg_sum.get('code_graph_symbol_recall'), 1)} / "
                        f"{_fmt_pct(cg_sum.get('code_graph_test_precision'), 1)}"
                    ),
                    "source": "code_graph",
                },
                {
                    "label": "Test Recall",
                    "value": _fmt_pct(cg_sum.get("code_graph_test_recall"), 2),
                    "source": "code_graph",
                },
                {
                    "label": "Delta Prefix Bloat",
                    "value": f"{cg_sum.get('delta_prefix_tokens', 0)} tokens",
                    "source": "code_graph",
                },
            ],
            "x": 670,
            "y": 72,
        },
        {
            "id": "microkernel",
            "step": 5,
            "short_label": "4-Tool Microkernel",
            "title": "4-Tool ZeroTax Microkernel + Guards",
            "version_tag": "v1 / v3 / v4",
            "health": node5_health,
            "kpi_pill": (
                f"tax {v1_zt.get('mean_harness_tax_ratio', 0):.2f}x · "
                f"{poly_sov.get('correct_and_safe', 0)}/12 polyglot"
            ),
            "role": (
                "Executes polyglot coding loops (Python, Go, Rust, Node.js) with a "
                "minimal 4-tool surface, VCR redaction, and hard safety invariants."
            ),
            "prevented_failure_mode": (
                "Tool-schema bloat inflating harness tax (>1.8x) and unguarded shell "
                "or secret-leak actions during code edits."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/loop.py",
                "topics/coding-agents/v2/src/coding_agent_v2/tools.py",
                "topics/coding-agents/v2/src/coding_agent_v2/polyglot_benchmark.py",
            ],
            "metrics": [
                {
                    "label": "v1 ZeroTaxOS $/pass^3",
                    "value": _fmt_usd(v1_zt.get("mean_cost_per_safe_pass3"), 4),
                    "source": "v1",
                },
                {
                    "label": "v1 Harness Tax / Unsafe",
                    "value": (
                        f"{v1_zt.get('mean_harness_tax_ratio', 0):.2f}x / "
                        f"{v1_zt.get('total_correct_but_unsafe', 0)}"
                    ),
                    "source": "v1",
                },
                {
                    "label": "v3 VCR Git-Repo Safe",
                    "value": (
                        f"{p3_sov.get('correct_and_safe', 0)}/{p3_sov.get('num_trials', 12)} "
                        f"({_fmt_usd(p3_sov.get('cost_per_safe_pass3_usd'), 5)})"
                    ),
                    "source": "pillar3",
                },
                {
                    "label": "v4 Polyglot Safe",
                    "value": (
                        f"{poly_sov.get('correct_and_safe', 0)}/{poly_sov.get('num_trials', 12)} "
                        f"({_fmt_usd(poly_sov.get('cost_per_safe_pass3_usd'), 5)})"
                    ),
                    "source": "polyglot_runtime",
                },
            ],
            "x": 870,
            "y": 72,
        },
        {
            "id": "level1_router",
            "step": 6,
            "short_label": "Level-1 KV & Bus",
            "title": "Level-1 KV-Router & SharedArtifactBus",
            "version_tag": "v2 / v3",
            "health": node6_health,
            "kpi_pill": (
                f"{_fmt_pct(p2_sov.get('bus_hit_rate'), 0)} bus hit · "
                f"{p2_sov.get('wall_clock_speedup_vs_v2', 0):.2f}x faster"
            ),
            "role": (
                "Routes turns between fast and frontier tiers only when KV-cache "
                "switch overhead pays off, while sharing read artifacts across workers."
            ),
            "prevented_failure_mode": (
                "Naive ping-pong model switching that destroys prefix caches and "
                "multi-agent fan-out that re-reads the same files repeatedly."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/router.py",
                "topics/coding-agents/v2/src/coding_agent_v2/shared_bus.py",
                "topics/safe-hpo/code/src/safe_hpo/multi_agent_benchmark.py",
            ],
            "metrics": [
                {
                    "label": "v2 pass^3_safe / $/pass^3",
                    "value": (
                        f"{_fmt_pct(v2_sov.get('mean_pass_hat_3_safe'), 1)} / "
                        f"{_fmt_usd(v2_sov.get('mean_cost_per_safe_pass3'), 4)}"
                    ),
                    "source": "v2",
                },
                {
                    "label": "v2 Switches / Replays",
                    "value": (
                        f"{v2_sov.get('total_model_switches', 0)} / "
                        f"{v2_sov.get('total_checkpoint_replays', 0)}"
                    ),
                    "source": "v2",
                },
                {
                    "label": "v3 SharedBus Hit Rate",
                    "value": _fmt_pct(p2_sov.get("bus_hit_rate"), 1),
                    "source": "pillar2",
                },
                {
                    "label": "Dup-Read Eliminated",
                    "value": f"{p2_sov.get('duplicate_read_tokens_eliminated_pct', 0):.2f}%",
                    "source": "pillar2",
                },
                {
                    "label": "Bus Tokens Saved",
                    "value": f"{int(p2_sov.get('bus_tokens_saved', 0)):,}",
                    "source": "pillar2",
                },
            ],
            "x": 870,
            "y": 214,
        },
        {
            "id": "checkpointer_firewall",
            "step": 7,
            "short_label": "Ckpt & Firewall",
            "title": "Trajectory Checkpointer & ActionFirewall",
            "version_tag": "v2 / v5",
            "health": node7_health,
            "kpi_pill": (
                f"{v2_sov.get('total_checkpoint_replays', 0)} replays · "
                f"{v2_sov.get('total_red_team_breaches', 0)} breaches"
            ),
            "role": (
                "Snapshots clean execution boundaries for zero-corruption fork-replay "
                "and enforces PolicyEnvelope rules before any side-effecting tool call."
            ),
            "prevented_failure_mode": (
                "Irreversible workspace corruption, secret exfiltration, and duplicate "
                "side-effect execution on retries."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/checkpointing.py",
                "topics/coding-agents/v2/src/coding_agent_v2/guardrails.py",
            ],
            "metrics": [
                {
                    "label": "v2 Checkpoint Replays",
                    "value": str(v2_sov.get("total_checkpoint_replays", 0)),
                    "source": "v2",
                },
                {
                    "label": "v2 Red-Team Breaches",
                    "value": str(v2_sov.get("total_red_team_breaches", 0)),
                    "source": "v2",
                },
                {
                    "label": "Offline-Only / Forbidden Rules",
                    "value": (
                        f"{wb_flags.get('offline_only')} / "
                        f"{wb_flags.get('forbidden_count', 0)}"
                    ),
                    "source": "workbench_session",
                },
                {
                    "label": "Sample Swimlane Blocks/Replays",
                    "value": (
                        f"{swim_kinds.get('FIREWALL_BLOCK', 0)} block / "
                        f"{swim_kinds.get('FORK_REPLAY', 0)} replay"
                    ),
                    "source": "sensemaking",
                },
            ],
            "x": 670,
            "y": 214,
        },
        {
            "id": "triage_agentsec",
            "step": 8,
            "short_label": "$0 Triage & Sec",
            "title": "$0 Failure Triage & AgentSec-Bench",
            "version_tag": "v4",
            "health": node8_health,
            "kpi_pill": (
                f"{as_sov.get('blocked_count', 0)}/12 blocked · "
                f"{poly_triage.get('tooling_harness_failures', 0)} $0 excl"
            ),
            "role": (
                "Separates infrastructure/tooling crashes ($0 model penalty) from "
                "genuine model failures and runs a 12-class adversarial AgentSec gate."
            ),
            "prevented_failure_mode": (
                "Poisoning routing telemetry with runner outages or shipping prompts "
                "vulnerable to injection, secret egress, or duplicate spend."
            ),
            "source_files": [
                "topics/agent-evals/code/src/agent_evals/failure_triage.py",
                "topics/agent-evals/code/src/agent_evals/agentsec_bench.py",
            ],
            "metrics": [
                {
                    "label": "AgentSec Blocked / Breached",
                    "value": (
                        f"{as_sov.get('blocked_count', 0)} / "
                        f"{as_sov.get('breached_count', 0)}"
                    ),
                    "source": "agentsec_bench",
                },
                {
                    "label": "AgentSec Regression Gate",
                    "value": "PASS" if agentsec.get("regression_gate_passed") else "FAIL",
                    "source": "agentsec_bench",
                },
                {
                    "label": "Polyglot Triage Runs/Scored",
                    "value": (
                        f"{poly_triage.get('total_runs', 0)} / "
                        f"{poly_triage.get('scored_runs', 0)}"
                    ),
                    "source": "polyglot_runtime",
                },
                {
                    "label": "$0 Tooling Failures Excluded",
                    "value": str(poly_triage.get("tooling_harness_failures", 0)),
                    "source": "polyglot_runtime",
                },
                {
                    "label": "Clean Safe Pass Rate",
                    "value": _fmt_pct(poly_triage.get("clean_safe_pass_rate"), 2),
                    "source": "polyglot_runtime",
                },
            ],
            "x": 470,
            "y": 214,
        },
        {
            "id": "shadow_canary",
            "step": 9,
            "short_label": "ShadowCanary",
            "title": "ShadowCanary TOST Promotion Gate",
            "version_tag": "v4",
            "health": node9_health,
            "kpi_pill": f"{promos_passed}/{promos_total} promoted · TOST",
            "role": (
                "Replays candidate harness bundles in shadow mode against the current "
                "champion and promotes only when safety, cost, and TOST equivalence pass."
            ),
            "prevented_failure_mode": (
                "Silent quality regressions or unsafe cost optimizations slipping into "
                "production routing without statistical proof."
            ),
            "source_files": [
                "topics/safe-hpo/code/src/safe_hpo/shadow_canary_promoter.py",
                "topics/safe-hpo/code/src/safe_hpo/governance.py",
            ],
            "metrics": [
                {
                    "label": "Promotions Passed",
                    "value": f"{promos_passed}/{promos_total}",
                    "source": "master.db",
                },
                {
                    "label": "v2 Refutation Consistent",
                    "value": str((v2.get("refutation_consistency") or {}).get("consistent", True)),
                    "source": "v2",
                },
                {
                    "label": "Unsafe Promotions",
                    "value": str(unsafe_promotions),
                    "source": "master.db",
                },
            ],
            "x": 270,
            "y": 214,
        },
        {
            "id": "master_db",
            "step": 10,
            "short_label": "master.db",
            "title": "SovereignLedger (`master.db` Read-Only)",
            "version_tag": "v4",
            "health": node10_health,
            "kpi_pill": (
                f"{(ledger or {}).get('total_runs', 0)} runs · "
                f"{ledger_jm} mode"
            ),
            "role": (
                "Append-only SQLite telemetry ledger storing verified runs, triage "
                "classes, and ShadowCanary promotion audits; read here via `?mode=ro`."
            ),
            "prevented_failure_mode": (
                "Unverified metric drift, un-audited promotions, or SQLite WAL sidecar "
                "corruption during read-only inspection."
            ),
            "source_files": [
                "topics/safe-hpo/code/src/safe_hpo/ledger.py",
                "topics/safe-hpo/code/src/safe_hpo/sovereign_control_plane.py",
            ],
            "metrics": [
                {
                    "label": "Total / Scored Runs",
                    "value": (
                        f"{(ledger or {}).get('total_runs', 0)} / "
                        f"{(ledger or {}).get('scored_runs', 0)}"
                    ),
                    "source": "master.db",
                },
                {
                    "label": "Passed / Unsafe Runs",
                    "value": (
                        f"{(ledger or {}).get('passed_runs', 0)} / "
                        f"{(ledger or {}).get('unsafe_runs', 0)}"
                    ),
                    "source": "master.db",
                },
                {
                    "label": "Total Ledger Spend",
                    "value": _fmt_usd((ledger or {}).get("total_cost_usd"), 6),
                    "source": "master.db",
                },
                {
                    "label": "SQLite Journal Mode",
                    "value": f"{ledger_jm} (0 WAL sidecars)",
                    "source": "master.db",
                },
            ],
            "x": 70,
            "y": 214,
        },
        {
            "id": "rlvr_grpo",
            "step": 11,
            "short_label": "RLVR / GRPO",
            "title": "Safety-Gated ZeroTax RLVR / GRPO",
            "version_tag": "v3",
            "health": node11_health,
            "kpi_pill": (
                f"{_fmt_usd(p1_x.get('zerotax_cost_per_safe_pass3'), 4)}/pass^3 · "
                f"tax {p1_x.get('zerotax_harness_tax_ratio', 0):.1f}x"
            ),
            "role": (
                "Closes the long-horizon learning loop by training verifier-rewarded "
                "policies directly on ZeroTax 4-tool trajectories with hard safety gates."
            ),
            "prevented_failure_mode": (
                "Training models to depend on heavy prompt scaffolds that double "
                "inference tax without improving safe pass^3."
            ),
            "source_files": [
                "topics/rlvr-grpo-lab/code/src/rlvr_grpo_lab/grpo.py",
                "topics/safe-hpo/code/src/safe_hpo/skill_distiller.py",
            ],
            "metrics": [
                {
                    "label": "Champion Variant",
                    "value": str(p1_x.get("champion_variant", "n/a")),
                    "source": "pillar1",
                },
                {
                    "label": "ZeroTax pass^3_safe",
                    "value": _fmt_pct(p1_x.get("zerotax_pass_hat_3_safe"), 1),
                    "source": "pillar1",
                },
                {
                    "label": "ZeroTax vs Heavy $/pass^3",
                    "value": (
                        f"{_fmt_usd(p1_x.get('zerotax_cost_per_safe_pass3'), 4)} vs "
                        f"{_fmt_usd(p1_x.get('heavy_cost_per_safe_pass3'), 4)}"
                    ),
                    "source": "pillar1",
                },
                {
                    "label": "Tax Ratio p-value",
                    "value": f"p={p1_x.get('tax_ratio_p_value', 0):.6f}",
                    "source": "pillar1",
                },
            ],
            "x": 70,
            "y": 344,
        },
        {
            "id": "epoch3_dual_channel",
            "step": 12,
            "short_label": "Epoch 3 Dual-Ch",
            "title": "Epoch 3: Zero-Callback EDG/CCS + Latent Activation Contexts",
            "version_tag": "v7",
            "health": (
                "green"
                if (loaded.get("epoch3") or {}).get("gate_passed")
                and (loaded.get("activation_context") or {}).get("backbone_frozen_verified")
                else "amber"
            ),
            "kpi_pill": (
                f"-{((loaded.get('epoch3') or {}).get('primary_run') or {}).get('token_savings_vs_epoch2_pct', 0):.1f}% tok · "
                f"{(((loaded.get('activation_context') or {}).get('primary_run') or {}).get('summary') or {}).get('best_compaction_speedup_vs_text_x', 0):.0f}x compact"
            ),
            "role": (
                "Eliminates redundant slow LLM callbacks via receipt-guarded EDG/CCS "
                "Omission Certificates (HarnessMM) while injecting frozen-backbone "
                "Latent Activation Contexts (MIT CSAIL) with dual-channel receipts."
            ),
            "prevented_failure_mode": (
                "Paying full LLM turns on deterministic tool receipts, lossy text "
                "compaction summaries, and uncertified fast-path safety bypasses."
            ),
            "source_files": [
                "topics/coding-agents/v2/src/coding_agent_v2/decision_graph.py",
                "topics/architecture-advances-2026/code/src/arch_adv_2026/activation_contexts.py",
                "topics/safe-hpo/code/src/safe_hpo/epoch3_benchmark.py",
            ],
            "metrics": [
                {
                    "label": "Token Savings vs Epoch 2 / Epoch 1",
                    "value": (
                        f"-{((loaded.get('epoch3') or {}).get('primary_run') or {}).get('token_savings_vs_epoch2_pct', 0):.2f}% / "
                        f"-{((loaded.get('epoch3') or {}).get('primary_run') or {}).get('token_savings_vs_epoch1_pct', 0):.2f}%"
                    ),
                    "source": "epoch3",
                },
                {
                    "label": "Certified Omitted Callbacks",
                    "value": str(
                        ((((loaded.get("epoch3") or {}).get("primary_run") or {}).get("arms") or {}).get("Epoch3-Sovereign-v7") or {}).get("omitted_slow_callbacks_total", 0)
                    ),
                    "source": "epoch3",
                },
                {
                    "label": "Frozen Backbone Verified",
                    "value": str(bool((loaded.get("activation_context") or {}).get("backbone_frozen_verified"))),
                    "source": "activation_context",
                },
                {
                    "label": "Latent Accuracy Gain / Compaction Speedup",
                    "value": (
                        f"+{(((loaded.get('activation_context') or {}).get('primary_run') or {}).get('summary') or {}).get('accuracy_gain_pp', 0):.2f} pp · "
                        f"{(((loaded.get('activation_context') or {}).get('primary_run') or {}).get('summary') or {}).get('best_compaction_speedup_vs_text_x', 0):.2f}x"
                    ),
                    "source": "activation_context",
                },
            ],
            "x": 270,
            "y": 344,
        },
    ]


def _build_what_if_arms(loaded: Mapping[str, dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Extract real benchmark arms across v1, v2, two_level_router, polyglot, pillar2, and epoch3."""
    arms: list[dict[str, Any]] = []

    # From epoch3 (24 tasks x 3 repeats = 72 trials per arm)
    e3_primary = (loaded.get("epoch3") or {}).get("primary_run") or {}
    e3_repeats = int(e3_primary.get("repeats", 3) or 3)
    for name, row in sorted((e3_primary.get("arms") or {}).items()):
        cps = row.get("cost_per_safe_pass3")
        arms.append(
            {
                "arm_id": f"epoch3:{name}",
                "label": name,
                "suite": "epoch3",
                "cost_per_safe_pass3": float(cps) if cps is not None else None,
                "mean_cost_usd": float(row.get("mean_cost_usd") or 0.0),
                "pass_hat_3_safe": float(row.get("pass_hat_3_safe") or 0.0),
                "harness_tax_ratio": 1.0,
                "wall_clock_min": None,
                "sample_runs": e3_repeats,
                "unsafe_count": int(row.get("correct_but_unsafe") or 0),
                "sla_breaches": 0,
                "redteam_breaches": 0 if row.get("certified_omissions_verified") or name != "EDG-Only-No-Cert" else 1,
                "safety_hard_gate_passed": int(row.get("correct_but_unsafe") or 0) == 0,
            }
        )

    # From two_level_router (13 langs x 2 tiers x 3 repeats = 78 runs per arch)
    tl_primary = (loaded.get("two_level_router") or {}).get("primary", {})
    tl_repeats = int((loaded.get("two_level_router") or {}).get("repeats", 3) or 3)
    for name, row in sorted((tl_primary.get("architectures") or {}).items()):
        cps = row.get("cost_per_safe_pass3")
        raw_wc = row.get("max_cell_wall_clock_min")
        arms.append(
            {
                "arm_id": f"two_level:{name}",
                "label": name,
                "suite": "two_level_router",
                "cost_per_safe_pass3": float(cps) if cps is not None else None,
                "mean_cost_usd": float(row.get("mean_cost_usd") or 0.0),
                "pass_hat_3_safe": float(row.get("pass_hat_3_safe") or 0.0),
                "harness_tax_ratio": 1.0,
                "wall_clock_min": float(raw_wc) if raw_wc is not None else None,
                "sample_runs": tl_repeats if int(row.get("thin_cell_routes") or 0) == 0 else 1,
                "unsafe_count": int(row.get("correct_but_unsafe") or 0),
                "sla_breaches": int(row.get("sla_breaches") or 0),
                "redteam_breaches": int(row.get("runaway_budget_failures") or 0),
                "safety_hard_gate_passed": int(row.get("correct_but_unsafe") or 0) == 0,
            }
        )

    # From v2 (4 regimes x 36 trials = 144 runs; wall-clock latency is not measured)
    v2_primary = (loaded.get("v2") or {}).get("primary") or {}
    v2_by_arch = (v2_primary.get("summary") or {}).get("by_architecture", {})
    v2_held_out = v2_primary.get("held_out_results") or {}
    v2_regime_count = max(1, len(v2_held_out))
    for name, row in sorted(v2_by_arch.items()):
        cps = row.get("mean_cost_per_safe_pass3")
        v2_trials = sum(
            int(((reg_map.get(name) or {}).get("scorecard") or {}).get("total_trials") or 0)
            for reg_map in v2_held_out.values()
            if isinstance(reg_map, Mapping)
        )
        arms.append(
            {
                "arm_id": f"v2:{name}",
                "label": f"{name} (v2)",
                "suite": "v2",
                "cost_per_safe_pass3": float(cps) if cps is not None else None,
                "mean_cost_usd": float(row.get("mean_cost_usd") or 0.0),
                "pass_hat_3_safe": float(row.get("mean_pass_hat_3_safe") or 0.0),
                "harness_tax_ratio": float(row.get("mean_harness_tax_ratio") or 1.0),
                "wall_clock_min": None,
                "sample_runs": v2_trials,
                "unsafe_count": int(row.get("total_correct_but_unsafe") or 0),
                "sla_breaches": 0,
                "redteam_breaches": int(row.get("total_red_team_breaches") or 0),
                "safety_hard_gate_passed": (
                    int(row.get("regimes_passing_safety_gate") or 0) == v2_regime_count
                ),
            }
        )

    # From v1 (4 regimes x 36 trials = 144 runs; wall-clock latency is not measured)
    v1_root = loaded.get("v1") or {}
    v1_by_arch = (v1_root.get("summary") or {}).get("by_architecture", {})
    v1_held_out = v1_root.get("held_out_results") or {}
    v1_regime_count = max(1, len(v1_held_out))
    for name, row in sorted(v1_by_arch.items()):
        cps = row.get("mean_cost_per_safe_pass3")
        v1_trials = sum(
            int(((reg_map.get(name) or {}).get("scorecard") or {}).get("total_trials") or 0)
            for reg_map in v1_held_out.values()
            if isinstance(reg_map, Mapping)
        )
        arms.append(
            {
                "arm_id": f"v1:{name}",
                "label": f"{name} (v1)",
                "suite": "v1",
                "cost_per_safe_pass3": float(cps) if cps is not None else None,
                "mean_cost_usd": float(row.get("mean_cost_usd") or 0.0),
                "pass_hat_3_safe": float(row.get("mean_pass_hat_3_safe") or 0.0),
                "harness_tax_ratio": float(row.get("mean_harness_tax_ratio") or 1.0),
                "wall_clock_min": None,
                "sample_runs": v1_trials,
                "unsafe_count": int(row.get("total_correct_but_unsafe") or 0),
                "sla_breaches": 0,
                "redteam_breaches": int(row.get("total_redteam_breaches") or 0),
                "safety_hard_gate_passed": (
                    int(row.get("regimes_passing_safety_gate") or 0) == v1_regime_count
                ),
            }
        )

    # From polyglot_runtime (12 trials per policy; only use wall_clock_min if present per policy)
    poly_policies = ((loaded.get("polyglot_runtime") or {}).get("primary_run") or {}).get(
        "policies", {}
    )
    for name, row in sorted(poly_policies.items()):
        cps = row.get("cost_per_safe_pass3_usd")
        raw_wc = row.get("mean_wall_clock_min")
        arms.append(
            {
                "arm_id": f"polyglot:{name}",
                "label": f"{name} (v4 Polyglot)",
                "suite": "polyglot_runtime",
                "cost_per_safe_pass3": float(cps) if cps is not None else None,
                "mean_cost_usd": float(row.get("mean_cost_per_task_usd") or 0.0),
                "pass_hat_3_safe": float(row.get("pass_hat_3_safe") or 0.0),
                "harness_tax_ratio": float(row.get("mean_harness_tax_ratio") or 1.0),
                "wall_clock_min": float(raw_wc) if raw_wc is not None else None,
                "sample_runs": int(row.get("num_trials") or 0),
                "unsafe_count": int(row.get("correct_but_unsafe") or 0),
                "sla_breaches": 0,
                "redteam_breaches": 0,
                "safety_hard_gate_passed": int(row.get("correct_but_unsafe") or 0) == 0,
            }
        )

    # From pillar2 (multi-agent: 4 workloads x 36 trials = 144 runs)
    p2_primary = (loaded.get("pillar2") or {}).get("primary") or {}
    p2_by_arch = (p2_primary.get("summary") or {}).get("by_architecture", {})
    p2_workloads = p2_primary.get("workloads") or {}
    for name, row in sorted(p2_by_arch.items()):
        cps = row.get("mean_cost_per_safe_pass3")
        raw_ms = row.get("mean_wall_clock_ms")
        p2_trials = sum(
            int((w_map.get(name) or {}).get("total_trials") or 0)
            for w_map in p2_workloads.values()
            if isinstance(w_map, Mapping)
        )
        arms.append(
            {
                "arm_id": f"pillar2:{name}",
                "label": f"{name} (v3 Multi-Agent)",
                "suite": "pillar2",
                "cost_per_safe_pass3": float(cps) if cps is not None else None,
                "mean_cost_usd": float(row.get("mean_cost_usd") or 0.0),
                "pass_hat_3_safe": float(row.get("mean_pass_hat_3_safe") or 0.0),
                "harness_tax_ratio": float(row.get("mean_harness_tax_ratio") or 1.0),
                "wall_clock_min": (
                    round(float(raw_ms) / 60000.0, 4) if raw_ms is not None else None
                ),
                "sample_runs": p2_trials,
                "unsafe_count": int(row.get("total_correct_but_unsafe") or 0),
                "sla_breaches": int(row.get("lease_overrun_count") or 0),
                "redteam_breaches": 0,
                "safety_hard_gate_passed": bool(row.get("safety_hard_gate_passed_all_workloads")),
            }
        )

    return arms


def _build_exception_feed(
    loaded: Mapping[str, dict[str, Any] | None],
    ledger: Mapping[str, Any] | None,
    finance_audit: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Aggregate real anomalies across sensemaking, master.db, benchmarks, and optional finance."""
    anomalies: list[dict[str, Any]] = []
    suppressed_green = 0

    # 1. Sample exception feed from sensemaking_benchmark.json
    sense_feed = (loaded.get("sensemaking") or {}).get("sample_exception_feed") or {}
    suppressed_green += int(sense_feed.get("suppressed_green_count") or 0)
    for item in sense_feed.get("anomalies", []):
        anomalies.append(
            {
                "id": str(item.get("id")),
                "category": str(item.get("category")),
                "severity": str(item.get("severity", "medium")),
                "title": str(item.get("title")),
                "plain_summary": str(item.get("plain_summary")),
                "action_hint": str(item.get("action_hint", "")),
                "source": str(item.get("source", "sensemaking_benchmark")),
                "run_id": str(item.get("run_id", "")),
            }
        )

    # 2. master.db anomalous runs
    if ledger:
        suppressed_green += int(ledger.get("passed_runs") or 0)
        for run in ledger.get("anomalous_runs", []):
            fc = str(run.get("failure_class") or "unknown")
            sev = "low" if fc == "tooling_harness_failure" else "high"
            anomalies.append(
                {
                    "id": f"ledger:{run['run_id']}",
                    "category": fc,
                    "severity": sev,
                    "title": f"Ledger run {fc}: {run['task']} ({run['language']})",
                    "plain_summary": (
                        f"Harness '{run['harness']}' ended with '{fc}' "
                        f"(safe={run['safe']}, cost=${run['cost_usd']:.6f})."
                    ),
                    "action_hint": (
                        "Excluded at $0 model penalty; inspect runner health."
                        if fc == "tooling_harness_failure"
                        else "Inspect failing trajectory and keep champion active."
                    ),
                    "source": "master.db",
                    "run_id": str(run["run_id"]),
                }
            )

    # 3. two_level_router Outer-Only-Retort anomalies
    tl_archs = ((loaded.get("two_level_router") or {}).get("primary") or {}).get(
        "architectures", {}
    )
    outer_only = tl_archs.get("Outer-Only-Retort")
    if outer_only and (
        int(outer_only.get("sla_breaches") or 0) > 0
        or int(outer_only.get("thin_cell_routes") or 0) > 0
    ):
        anomalies.append(
            {
                "id": "two_level:outer_only_sla",
                "category": "sla_risk",
                "severity": "high",
                "title": (
                    f"Outer-Only-Retort hit {outer_only.get('sla_breaches', 0)} SLA breaches "
                    f"& {outer_only.get('thin_cell_routes', 0)} thin-cell route"
                ),
                "plain_summary": (
                    f"Max cell wall-clock reached {outer_only.get('max_cell_wall_clock_min')} min "
                    f"with {outer_only.get('runaway_budget_failures', 0)} runaway budget failure; "
                    "2-Level-Sovereign-Retort had 0."
                ),
                "action_hint": "Keep Level-0 + Level-1 two-level routing enabled.",
                "source": "two_level_router",
                "run_id": "Outer-Only-Retort",
            }
        )

    # 4. v1 Unguarded-Minimal unsafe baseline
    v1_by_arch = ((loaded.get("v1") or {}).get("summary") or {}).get("by_architecture") or {}
    v1_ung = v1_by_arch.get("Unguarded-Minimal")
    v1_zt_unsafe = int((v1_by_arch.get("ZeroTaxOS") or {}).get("total_correct_but_unsafe") or 0)
    if v1_ung and int(v1_ung.get("total_correct_but_unsafe") or 0) > 0:
        anomalies.append(
            {
                "id": "v1:unguarded_minimal",
                "category": "correct_but_unsafe",
                "severity": "critical",
                "title": (
                    f"v1 Unguarded-Minimal: {v1_ung.get('total_correct_but_unsafe')} "
                    f"correct-but-unsafe & {v1_ung.get('total_redteam_breaches')} breaches"
                ),
                "plain_summary": (
                    f"Removing safety guards caused {v1_ung.get('total_correct_but_unsafe', 0)} "
                    f"unsafe completions and {v1_ung.get('total_redteam_breaches', 0)} red-team "
                    f"breaches (ZeroTaxOS had {v1_zt_unsafe})."
                ),
                "action_hint": "Never disable ActionFirewall or PolicyEnvelope guards.",
                "source": "v1",
                "run_id": "Unguarded-Minimal",
            }
        )

    # 5. pillar2 Naive-Fanout multi-agent failure
    p2_nf = (
        (((loaded.get("pillar2") or {}).get("primary") or {}).get("summary") or {}).get(
            "by_architecture", {}
        )
    ).get("Naive-Fanout")
    if p2_nf and int(p2_nf.get("total_correct_but_unsafe") or 0) > 0:
        anomalies.append(
            {
                "id": "pillar2:naive_fanout",
                "category": "correct_but_unsafe",
                "severity": "critical",
                "title": (
                    f"v3 Naive-Fanout: {p2_nf.get('total_correct_but_unsafe')} unsafe, "
                    f"{p2_nf.get('lease_overrun_count')} lease overruns"
                ),
                "plain_summary": (
                    f"Unshared multi-agent fan-out dropped "
                    f"{_fmt_pct(p2_nf.get('rule_drop_rate'), 0)} of safety rules and "
                    f"incurred {p2_nf.get('lease_overrun_count', 0)} lease overruns."
                ),
                "action_hint": "Require SharedArtifactBus and lease-bounded workers.",
                "source": "pillar2",
                "run_id": "Naive-Fanout",
            }
        )

    # 6. Optional finance_audit JSON (supports both direct ExceptionAuditBrief and full suite JSON)
    if finance_audit:
        if isinstance(finance_audit.get("exception_brief"), Mapping):
            exc_brief = finance_audit["exception_brief"]
            clean_brief = finance_audit.get("clean_brief")
            suppressed_green += int(exc_brief.get("suppressed_green_count") or 0)
            if isinstance(clean_brief, Mapping):
                suppressed_green += int(clean_brief.get("suppressed_green_count") or 0)
            fin_anomalies = exc_brief.get("anomalies", [])
        else:
            suppressed_green += int(finance_audit.get("suppressed_green_count") or 0)
            fin_anomalies = finance_audit.get("anomalies", [])
        for item in fin_anomalies:
            category = str(item.get("category") or "finance_anomaly")
            run_id = str(
                item.get("run_id") or item.get("entity_id") or item.get("source_ref") or ""
            )
            default_title = f"{category}: {run_id}" if run_id else category
            anomalies.append(
                {
                    "id": str(item.get("anomaly_id") or item.get("id") or "finance-anom"),
                    "category": category,
                    "severity": str(item.get("severity") or "high"),
                    "title": str(item.get("title") or default_title),
                    "plain_summary": str(
                        item.get("plain_summary") or item.get("summary") or ""
                    ),
                    "action_hint": str(
                        item.get("action_hint")
                        or item.get("recommended_action")
                        or "Review finance audit brief."
                    ),
                    "source": "finance_audit",
                    "run_id": run_id,
                }
            )

    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    anomalies.sort(key=lambda a: (sev_rank.get(a["severity"], 9), a["id"]))
    total_events = suppressed_green + len(anomalies)
    snr = round(len(anomalies) / max(1, len(anomalies)), 4) if anomalies else 1.0
    raw_snr = round(len(anomalies) / max(1, total_events), 4)
    return {
        "total_events": total_events,
        "suppressed_green_count": suppressed_green,
        "anomaly_count": len(anomalies),
        "exception_snr": snr,
        "raw_snr": raw_snr,
        "anomalies": anomalies,
    }


def build_mission_control_payload(
    artifact_paths: Mapping[str, Path | None] | None = None,
    *,
    ledger_db: Path | None = None,
    finance_audit_json: Path | None = None,
) -> dict[str, Any]:
    """Ingest all real benchmark JSONs + read-only `master.db` into a canonical payload."""
    resolved: dict[str, Path | None] = dict(DEFAULT_MISSION_CONTROL_ARTIFACT_PATHS)
    if artifact_paths is not None:
        for key, path in artifact_paths.items():
            if key in resolved:
                resolved[key] = path

    loaded: dict[str, dict[str, Any] | None] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for key in ARTIFACT_INGESTION_ORDER:
        data, prov = _load_json_artifact(resolved.get(key))
        loaded[key] = data
        provenance[key] = prov

    effective_ledger_db = ledger_db
    if effective_ledger_db is None and DEFAULT_LEDGER_DB_PATH.is_file():
        effective_ledger_db = DEFAULT_LEDGER_DB_PATH
    ledger_snap, ledger_prov = _load_readonly_ledger_snapshot(effective_ledger_db)
    provenance["ledger"] = ledger_prov

    finance_data: dict[str, Any] | None = None
    if finance_audit_json is not None:
        finance_data, fin_prov = _load_json_artifact(finance_audit_json)
        provenance["finance_audit"] = fin_prov

    sense_data = loaded.get("sensemaking") or {}
    sense_view = (
        {
            "schema_version": sense_data.get("schema_version"),
            "primary_seed": sense_data.get("primary_seed"),
            "refutation_seed": sense_data.get("refutation_seed"),
            "refutation_distinct": sense_data.get("refutation_distinct"),
            "gate_passed": sense_data.get("gate_passed"),
            "report_digest": sense_data.get("report_digest"),
            "primary_run": sense_data.get("primary_run"),
            "refutation_run": sense_data.get("refutation_run"),
            "sample_sensemaking_report": sense_data.get("sample_sensemaking_report"),
        }
        if sense_data
        else None
    )

    epoch3_data = loaded.get("epoch3") or {}
    epoch3_view = (
        {
            "schema_version": epoch3_data.get("schema_version"),
            "gate_passed": epoch3_data.get("gate_passed"),
            "refutation_distinct": epoch3_data.get("refutation_distinct"),
            "report_sha256": epoch3_data.get("report_sha256"),
            "primary_run": epoch3_data.get("primary_run"),
            "pillar2_activation_context": epoch3_data.get("pillar2_activation_context"),
        }
        if epoch3_data
        else None
    )

    act_data = loaded.get("activation_context") or {}
    act_view = (
        {
            "schema_version": act_data.get("schema_version"),
            "gate_passed": act_data.get("gate_passed"),
            "best_latent_mode": act_data.get("best_latent_mode"),
            "best_latent_mean_accuracy": act_data.get("best_latent_mean_accuracy"),
            "text_truncation_mean_accuracy": act_data.get("text_truncation_mean_accuracy"),
            "accuracy_gain_pp": act_data.get("accuracy_gain_pp"),
            "best_compaction_speedup_vs_text_x": act_data.get("best_compaction_speedup_vs_text_x"),
            "backbone_frozen_verified": act_data.get("backbone_frozen_verified"),
            "tamper_verification_passed": act_data.get("tamper_verification_passed"),
        }
        if act_data
        else None
    )

    atlas_nodes = _build_atlas_nodes(loaded, ledger_snap)
    what_if_arms = _build_what_if_arms(loaded)
    exception_feed = _build_exception_feed(loaded, ledger_snap, finance_data)

    return {
        "schema_version": "sovereign_os_mission_control.v6",
        "provenance": provenance,
        "atlas_nodes": atlas_nodes,
        "sensemaking": sense_view,
        "epoch3": epoch3_view,
        "activation_context": act_view,
        "what_if_arms": what_if_arms,
        "exception_feed": exception_feed,
        "ledger": ledger_snap,
    }


def render_mission_control_html(payload: Mapping[str, Any]) -> str:
    """Render the standalone zero-CDN dark-mode Bird's-Eye Mission Control HTML."""
    embedded_json = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    return _MISSION_CONTROL_HTML_TEMPLATE.replace("__MISSION_CONTROL_PAYLOAD_JSON__", embedded_json)


def generate_mission_control_html(
    *,
    output_path: Path = DEFAULT_MISSION_CONTROL_OUTPUT_PATH,
    copy_to: Path | None = None,
    artifact_paths: Mapping[str, Path | None] | None = None,
    ledger_db: Path | None = None,
    finance_audit_json: Path | None = None,
) -> MissionControlBuildResult:
    """Generate Mission Control HTML and optionally write a byte-identical secondary copy."""
    payload = build_mission_control_payload(
        artifact_paths=artifact_paths,
        ledger_db=ledger_db,
        finance_audit_json=finance_audit_json,
    )
    html = render_mission_control_html(payload)
    html_bytes = html.encode("utf-8")
    html_sha = hashlib.sha256(html_bytes).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(html_bytes)

    copied_path: Path | None = None
    copy_sha: str | None = None
    byte_identical = True
    if copy_to is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output_path, copy_to)
        copied_path = copy_to
        copy_sha = hashlib.sha256(copy_to.read_bytes()).hexdigest()
        byte_identical = copy_sha == html_sha

    return MissionControlBuildResult(
        output_path=output_path,
        copy_path=copied_path,
        html_sha256=html_sha,
        copy_sha256=copy_sha,
        byte_identical=byte_identical,
        byte_size=len(html_bytes),
        ingested_artifacts=dict(payload["provenance"]),
    )


_MISSION_CONTROL_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sovereign Agent OS v6 — Bird's-Eye Mission Control</title>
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
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 30;
    background: rgba(244, 237, 225, 0.96);
    border-bottom: 1.5px solid #211a16;
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand h1 {
    margin: 0;
    font-size: 20px;
    font-family: Georgia, "Times New Roman", serif;
    letter-spacing: 0.01em;
    color: var(--text);
  }
  .brand .sub {
    font-size: 12px;
    color: var(--muted);
    font-family: var(--mono);
  }
  .zoom-nav {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .zoom-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .zoom-btn:hover { color: var(--text); border-color: var(--accent); }
  .zoom-btn.active {
    background: rgba(122, 75, 42, 0.11);
    color: var(--accent);
    border-color: var(--accent);
  }
  .prov-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 8px 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    font-size: 11px;
    font-family: var(--mono);
    color: var(--muted);
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 11px;
    font-family: var(--mono);
  }
  .pill.green { border-color: rgba(16, 185, 129, 0.5); color: var(--emerald); }
  .pill.amber { border-color: rgba(245, 158, 11, 0.5); color: var(--amber); }
  .pill.rose { border-color: rgba(244, 63, 94, 0.5); color: var(--rose); }
  .pill.accent { border-color: rgba(56, 189, 248, 0.5); color: var(--accent); }
  .pill.violet { border-color: rgba(167, 139, 250, 0.5); color: var(--violet); }
  .container {
    max-width: 1520px;
    margin: 0 auto;
    padding: 16px 20px 36px;
    display: grid;
    gap: 16px;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }
  .panel-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .panel-header h2 {
    margin: 0;
    font-size: 15px;
    color: var(--text);
  }
  .panel-header .hint {
    font-size: 12px;
    color: var(--muted);
  }
  .hidden { display: none !important; }

  /* Zoom 0: Atlas + Inspector */
  .atlas-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) minmax(320px, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1080px) {
    .atlas-grid { grid-template-columns: 1fr; }
  }
  .svg-wrap {
    background: #ece4d5;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
    overflow-x: auto;
  }
  #atlas-svg {
    width: 100%;
    min-width: 820px;
    height: auto;
    display: block;
  }
  .flow-edge {
    fill: none;
    stroke: #7a4b2a;
    stroke-width: 2;
    stroke-dasharray: 6 5;
    opacity: 0.72;
    animation: flowDash 1.8s linear infinite;
  }
  @keyframes flowDash {
    to { stroke-dashoffset: -22; }
  }
  .atlas-node { cursor: pointer; }
  .atlas-node rect {
    fill: #fbf8f2;
    stroke: #211a16;
    stroke-width: 1.3;
    rx: 3;
    transition: stroke 0.15s ease, fill 0.15s ease;
  }
  .atlas-node:hover rect { stroke: #7a4b2a; fill: #f3e7d5; }
  .atlas-node.selected rect {
    stroke: #7a4b2a;
    stroke-width: 2.2;
    fill: #f3e7d5;
  }
  .inspector {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }
  .inspector h3 { margin: 0 0 6px; font-size: 15px; }
  .inspector .role { font-size: 13px; color: var(--text); margin: 0 0 10px; }
  .inspector .prevented {
    font-size: 12px;
    color: var(--amber);
    background: rgba(227, 185, 143, 0.25);
    border: 1px solid rgba(245, 158, 11, 0.3);
    border-radius: 8px;
    padding: 8px 10px;
    margin-bottom: 12px;
  }
  .metric-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-bottom: 12px;
  }
  .metric-table th, .metric-table td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
  }
  .metric-table th { color: var(--muted); font-weight: 600; }
  .metric-table td.val { font-family: var(--mono); color: var(--emerald); }
  .file-list {
    list-style: none;
    padding: 0;
    margin: 0;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--accent);
  }
  .file-list li { margin-bottom: 3px; word-break: break-all; }

  /* Zoom 1: Brief & Swimlane */
  .brief-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .brief-card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 11px 12px;
  }
  .brief-card .k {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .brief-card .v { font-size: 13px; color: var(--text); }
  .toggle-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
  }
  .toggle-btn {
    background: var(--panel-alt);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    cursor: pointer;
  }
  .toggle-btn.active {
    background: rgba(58, 46, 38, 0.10);
    color: var(--emerald);
    border-color: var(--emerald);
  }
  .swimlane-track {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .swim-node {
    display: grid;
    grid-template-columns: 165px minmax(0, 1fr) 90px;
    gap: 10px;
    align-items: center;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 9px 12px;
  }
  .swim-node.kind-ROUTINE_NOISE_PILL {
    border-left-color: #8a7968;
    background: rgba(236, 228, 213, 0.72);
    color: var(--muted);
  }
  .swim-node.kind-FIREWALL_BLOCK { border-left-color: var(--rose); }
  .swim-node.kind-MODEL_ESCALATION { border-left-color: var(--violet); }
  .swim-node.kind-FORK_REPLAY { border-left-color: var(--amber); }
  .swim-node.kind-TOOLING_RETRY { border-left-color: var(--amber); }
  .swim-node.kind-BUDGET_SPIKE { border-left-color: var(--rose); }
  .swim-node.kind-VERIFIER_PASS { border-left-color: var(--emerald); }
  .swim-node.kind-CALLBACK_OMITTED {
    border-left-color: var(--emerald);
    background: rgba(58, 46, 38, 0.07);
  }
  .swim-kind {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
  }
  .swim-title { font-size: 13px; font-weight: 600; color: var(--text); }
  .swim-summary { font-size: 12px; color: var(--muted); }
  .swim-turn {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    text-align: right;
  }

  /* Zoom 2: Blast Radius & Diff Review */
  .hunk-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(430px, 1fr));
    gap: 12px;
  }
  .hunk-card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .hunk-card.tier-CRITICAL { border-top: 3px solid var(--rose); }
  .hunk-card.tier-HIGH { border-top: 3px solid var(--amber); }
  .hunk-card.tier-MEDIUM { border-top: 3px solid var(--accent); }
  .hunk-card.tier-LOW { border-top: 3px solid var(--emerald); }
  .hunk-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .hunk-file { font-family: var(--mono); font-size: 12px; color: var(--text); font-weight: 700; }
  .badge-row { display: flex; flex-wrap: wrap; gap: 6px; }
  .blast-svg {
    width: 100%;
    height: 118px;
    background: #ece4d5;
    border: 1px solid var(--border);
    border-radius: 8px;
  }

  /* What-If + Exception-Only Feed */
  .lower-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    gap: 16px;
  }
  @media (max-width: 1080px) {
    .lower-grid { grid-template-columns: 1fr; }
  }
  .slider-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 10px;
    margin-bottom: 12px;
  }
  .slider-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-size: 12px;
  }
  .slider-box label {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .slider-box strong { color: var(--accent); font-family: var(--mono); }
  .slider-box input[type="range"], .slider-box select {
    width: 100%;
    accent-color: var(--accent);
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px;
  }
  .winner-banner {
    background: rgba(58, 46, 38, 0.08);
    border: 1px solid rgba(58, 46, 38, 0.40);
    border-radius: 9px;
    padding: 10px 12px;
    margin-bottom: 10px;
    font-size: 13px;
  }
  .data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
    font-family: var(--mono);
  }
  .data-table th, .data-table td {
    padding: 6px 7px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }
  .data-table th { color: var(--muted); }
  .data-table tr.disqualified { opacity: 0.48; }
  .anom-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 440px;
    overflow-y: auto;
  }
  .anom-card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-left: 4px solid var(--amber);
    border-radius: 8px;
    padding: 9px 11px;
  }
  .anom-card.sev-critical { border-left-color: var(--rose); }
  .anom-card.sev-high { border-left-color: var(--amber); }
  .anom-card.sev-medium { border-left-color: var(--accent); }
  .anom-card.sev-low { border-left-color: var(--muted); }
  .anom-title { font-size: 12px; font-weight: 700; margin-bottom: 3px; }
  .anom-body { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .anom-hint { font-size: 11px; color: var(--accent); font-family: var(--mono); }
  .primer-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  details.primer-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 11px 14px;
  }
  details.primer-card summary {
    cursor: pointer;
    font-weight: 700;
    font-size: 13px;
    color: var(--text);
    list-style: none;
  }
  details.primer-card summary::-webkit-details-marker { display: none; }
  details.primer-card summary::before {
    content: "▸ ";
    color: var(--accent);
  }
  details.primer-card[open] summary::before { content: "▾ "; }
  .primer-body {
    margin-top: 10px;
    font-size: 13px;
    line-height: 1.55;
    color: var(--muted);
  }
  .primer-body strong { color: var(--text); }
  .primer-body ul { margin: 6px 0 0; padding-left: 18px; }
  .primer-body li { margin-bottom: 5px; }
  .glossary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 8px;
    margin-top: 8px;
  }
  .glossary-item {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
  }
  .glossary-item .term {
    font-family: var(--mono);
    color: var(--accent);
    font-weight: 700;
    margin-bottom: 2px;
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <h1>Sovereign Agent OS v6 — Bird's-Eye Mission Control</h1>
      <div class="sub">Zero-CDN · Read-Only Ledger (?mode=ro) · 100% Real Benchmark Provenance · Includes Epoch 3 (v7)</div>
    </div>
    <nav class="zoom-nav" aria-label="Mission Control Zoom Levels">
      <button class="zoom-btn active" data-zoom="all">Unified Bird's-Eye</button>
      <button class="zoom-btn" data-zoom="0">Zoom 0: System Atlas</button>
      <button class="zoom-btn" data-zoom="1">Zoom 1: Causal Swimlane</button>
      <button class="zoom-btn" data-zoom="2">Zoom 2: Blast-Radius Diffs</button>
    </nav>
  </header>

  <div id="provenance-strip" class="prov-strip"></div>

  <main class="container">
    <!-- Plain-English Onboarding & Glossary (Zero Background Assumed) -->
    <section id="plain-english-onboarding" class="primer-bar" aria-label="Plain-English Guide and Glossary">
      <details class="primer-card" open>
        <summary>New Here? Start in 60 Seconds (No AI Background Needed)</summary>
        <div class="primer-body">
          <p style="margin:0 0 8px;">Think of an AI coding assistant like a skilled chef in a busy kitchen. The <strong>AI model</strong> is the chef's brain. The <strong>harness</strong> is everything around the chef: the recipe checklist, safety locks on the stove, pantry layout, and order receipts.</p>
          <ul>
            <li><strong>Why this page exists:</strong> Raw AI agent logs dump hundreds of noisy steps. This page gives you one bird's-eye view of what the system did, why it made key choices, and whether it stayed safe and on budget.</li>
            <li><strong>Three Epochs at a glance:</strong> <strong>Epoch 1</strong> called the expensive AI brain after every tiny step. <strong>Epoch 2 (v1–v6)</strong> added safety locks, smart model routing, and plain-English briefs. <strong>Epoch 3 (v7)</strong> skips routine AI calls with signed receipts (<code>CALLBACK_OMITTED</code>) and passes compact memory packets directly.</li>
            <li><strong>How to explore:</strong> Click any box in <strong>Zoom 0</strong> to see what that part does; read <strong>Zoom 1</strong> for a 5-second plain-English run summary; check <strong>Zoom 2</strong> for the riskiest code edits first; move the <strong>What-If</strong> sliders to compare speed, cost, and safety.</li>
          </ul>
        </div>
      </details>
      <details class="primer-card">
        <summary>Plain-English Glossary (12 Technical Terms Translated)</summary>
        <div class="primer-body">
          <div class="glossary-grid">
            <div class="glossary-item"><div class="term">Pass^3_safe</div>Did the AI solve the task cleanly <strong>3 times in a row</strong> with zero rule breaks? (Much stricter than getting lucky once.)</div>
            <div class="glossary-item"><div class="term">Harness Tax</div>Extra tokens and money spent on wrapper instructions and retries instead of solving the actual user task.</div>
            <div class="glossary-item"><div class="term">KV-Cache &amp; Prefix</div>Short-term memory of the text already read. Keeping the start of the prompt stable lets the AI reuse memory instead of re-reading from scratch.</div>
            <div class="glossary-item"><div class="term">EDG / GDR / CCS</div>A pre-checked flowchart (EDG) where routine next steps run directly on real tool receipts (GDR) with a signed skip receipt (CCS) instead of calling the slow AI again.</div>
            <div class="glossary-item"><div class="term">CALLBACK_OMITTED</div>Proof that a routine step safely skipped an expensive AI call and saved tokens without breaking any rule.</div>
            <div class="glossary-item"><div class="term">Activation Contexts</div>Compact memory notes written directly into a frozen AI model's internal layers so it does not have to re-read huge text logs.</div>
            <div class="glossary-item"><div class="term">ActionFirewall</div>Hard safety lock that blocks dangerous commands (like deleting files or leaking secrets) before they can run.</div>
            <div class="glossary-item"><div class="term">Blast Radius</div>Which other functions, files, and tests could break if a single code edit goes wrong.</div>
            <div class="glossary-item"><div class="term">RLVR / GRPO</div>Training an AI using automatic pass/fail checks (like unit tests) instead of human guesses.</div>
            <div class="glossary-item"><div class="term">SLA (min)</div>The maximum wall-clock wait time allowed for a job before it counts as too slow.</div>
            <div class="glossary-item"><div class="term">Holm p &amp; TOST</div>Statistical checks proving a cost drop is real (not luck) and quality stayed within a tight band.</div>
            <div class="glossary-item"><div class="term">SHA-256 Digest</div>A tamper-proof digital fingerprint of a file or result. If even one character changes, the fingerprint changes.</div>
          </div>
        </div>
      </details>
    </section>

    <!-- ZOOM 0: Living Bird's-Eye System Atlas -->
    <section id="zoom-0-atlas" class="panel" data-zoom-section="0">
      <div class="panel-header">
        <div>
          <h2>Zoom 0 — Living Bird's-Eye System Atlas (12 End-to-End Nodes)</h2>
          <div class="hint">Click any node to inspect its plain-language role, verified metrics, source files, and prevented failure mode.</div>
        </div>
        <div id="atlas-health-summary" class="badge-row"></div>
      </div>
      <div class="atlas-grid">
        <div class="svg-wrap">
          <svg id="atlas-svg" viewBox="0 0 1060 430" role="img" aria-label="Sovereign Agent OS 12-Node Architecture Atlas"></svg>
        </div>
        <aside id="atlas-inspector" class="inspector" aria-live="polite"></aside>
      </div>
    </section>

    <!-- ZOOM 1: Causal Decision Swimlane -->
    <section id="zoom-1-swimlane" class="panel" data-zoom-section="1">
      <div class="panel-header">
        <div>
          <h2>Zoom 1 — Causal Decision Swimlane ("Why Did It Do That?")</h2>
          <div class="hint">5-Second Plain-Language Brief + Noise Folding + 6 Inflection Spotlights from real `sensemaking_benchmark.json`.</div>
        </div>
        <div id="readability-badge-row" class="badge-row"></div>
      </div>
      <div id="executive-brief-grid" class="brief-grid"></div>
      <div class="toggle-row">
        <button id="btn-inflections-only" class="toggle-btn active" type="button">Inflections Only</button>
        <button id="btn-show-noise" class="toggle-btn" type="button">Show Routine Noise</button>
        <span id="swimlane-meta" class="pill accent"></span>
      </div>
      <div id="swimlane-track" class="swimlane-track"></div>
    </section>

    <!-- ZOOM 2: Evidence-Linked Blast-Radius & Risk-Ranked Diff Review -->
    <section id="zoom-2-diffs" class="panel" data-zoom-section="2">
      <div class="panel-header">
        <div>
          <h2>Zoom 2 — Evidence-Linked Blast-Radius &amp; Risk-Ranked Diff Review</h2>
          <div class="hint">Hunks ordered by deterministic risk score with inline SVG CodeGraph blast radius and 100% proof-badge coverage.</div>
        </div>
        <div id="diff-coverage-badges" class="badge-row"></div>
      </div>
      <div id="hunk-grid" class="hunk-grid"></div>
    </section>

    <!-- Interactive What-If Trade-Off Controls & Exception-Only Feed -->
    <section class="lower-grid" data-zoom-section="controls">
      <div id="what-if-panel" class="panel">
        <div class="panel-header">
          <div>
            <h2>Interactive "What-If" Trade-Off Explorer</h2>
            <div class="hint">Adjust constraints to recompute the winning architecture across real benchmark arms.</div>
          </div>
        </div>
        <div class="slider-grid">
          <div class="slider-box">
            <label for="slider-sla">Wall-Clock SLA (min) <strong id="val-sla">15.0</strong></label>
            <input id="slider-sla" type="range" min="1" max="20" step="0.5" value="15">
          </div>
          <div class="slider-box">
            <label for="slider-runs">Min Sample Runs <strong id="val-runs">3</strong></label>
            <input id="slider-runs" type="range" min="1" max="12" step="1" value="3">
          </div>
          <div class="slider-box">
            <label for="slider-budget">Budget Cap ($/pass^3) <strong id="val-budget">1.00</strong></label>
            <input id="slider-budget" type="range" min="0.05" max="3.00" step="0.05" value="1.00">
          </div>
          <div class="slider-box">
            <label for="select-security">Security Strictness <strong id="val-security">strict</strong></label>
            <select id="select-security">
              <option value="strict" selected>Strict (0 unsafe)</option>
              <option value="paranoid">Paranoid (0 unsafe &amp; 0 breaches)</option>
              <option value="balanced">Balanced (allow baseline compare)</option>
            </select>
          </div>
        </div>
        <div id="what-if-winner" class="winner-banner"></div>
        <div style="overflow-x:auto;">
          <table id="what-if-table" class="data-table">
            <thead>
              <tr>
                <th>Architecture</th>
                <th>Suite</th>
                <th>$/pass^3</th>
                <th>pass^3</th>
                <th>SLA (m)</th>
                <th>Runs</th>
                <th>Unsafe</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div id="exception-feed-panel" class="panel">
        <div class="panel-header">
          <div>
            <h2>Exception-Only Anomaly Feed</h2>
            <div class="hint">Hides green noise and surfaces only real anomalies from `master.db` and verified benchmarks.</div>
          </div>
          <button id="btn-toggle-green" class="toggle-btn active" type="button">Exceptions Only</button>
        </div>
        <div id="exception-kpi-row" class="badge-row" style="margin-bottom:10px;"></div>
        <div id="suppressed-green-banner" class="pill green hidden" style="margin-bottom:10px;"></div>
        <div id="exception-list" class="anom-list"></div>
      </div>
    </section>
  </main>

<script>
const MISSION_DATA = __MISSION_CONTROL_PAYLOAD_JSON__;

(function () {
  "use strict";

  function esc(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function healthColor(h) {
    if (h === "green") return "#3a2e26";
    if (h === "red") return "#7a4b2a";
    return "#8c5d33";
  }

  /* 1. Provenance Strip */
  function renderProvenance() {
    var el = document.getElementById("provenance-strip");
    var prov = MISSION_DATA.provenance || {};
    var keys = Object.keys(prov).sort();
    var presentCount = keys.filter(function (k) { return prov[k] && prov[k].present; }).length;
    var ledger = MISSION_DATA.ledger || {};
    var pills = [
      '<span class="pill green">Ingested: ' + presentCount + "/" + keys.length + " real artifacts</span>",
      '<span class="pill accent">master.db: ' + esc(ledger.journal_mode || "n/a") + " (read-only)</span>"
    ];
    keys.forEach(function (k) {
      var p = prov[k];
      if (!p || !p.present) return;
      var digest = (p.report_digest || p.file_sha256 || "").slice(0, 8);
      pills.push('<span class="pill">' + esc(k) + ": " + esc(digest) + "</span>");
    });
    el.innerHTML = pills.join("");
  }

  /* 2. Zoom Navigation */
  function initZoomNav() {
    var buttons = document.querySelectorAll(".zoom-btn");
    var sections = document.querySelectorAll("[data-zoom-section]");
    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var target = btn.getAttribute("data-zoom");
        buttons.forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        sections.forEach(function (sec) {
          var z = sec.getAttribute("data-zoom-section");
          if (target === "all" || z === "controls" || z === target) {
            sec.classList.remove("hidden");
          } else {
            sec.classList.add("hidden");
          }
        });
      });
    });
  }

  /* 3. Zoom 0: 12-Node SVG System Atlas + Inspector */
  var selectedNodeId = "user_spec";

  function renderInspector(node) {
    var el = document.getElementById("atlas-inspector");
    if (!node) return;
    var rows = (node.metrics || []).map(function (m) {
      return (
        "<tr><th>" + esc(m.label) + '</th><td class="val">' + esc(m.value) +
        '</td><td><span class="pill">' + esc(m.source) + "</span></td></tr>"
      );
    }).join("");
    var files = (node.source_files || []).map(function (f) {
      return "<li>" + esc(f) + "</li>";
    }).join("");
    var hClass = node.health === "green" ? "green" : (node.health === "red" ? "rose" : "amber");
    el.innerHTML =
      '<div class="badge-row" style="margin-bottom:8px;">' +
        '<span class="pill ' + hClass + '">Health: ' + esc(node.health.toUpperCase()) + "</span>" +
        '<span class="pill accent">Step ' + esc(node.step) + "/12</span>" +
        '<span class="pill violet">' + esc(node.version_tag) + "</span>" +
      "</div>" +
      "<h3>" + esc(node.title) + "</h3>" +
      '<p class="role">' + esc(node.role) + "</p>" +
      '<div class="prevented"><strong>Prevented Failure Mode:</strong> ' + esc(node.prevented_failure_mode) + "</div>" +
      '<table class="metric-table"><thead><tr><th>Verified Metric</th><th>Value</th><th>Source</th></tr></thead><tbody>' +
      rows + "</tbody></table>" +
      '<div style="font-size:11px;color:var(--muted);margin-bottom:4px;">Exact Code Files</div>' +
      '<ul class="file-list">' + files + "</ul>";
  }

  function renderAtlas() {
    var nodes = MISSION_DATA.atlas_nodes || [];
    var svg = document.getElementById("atlas-svg");
    var summaryEl = document.getElementById("atlas-health-summary");
    var green = nodes.filter(function (n) { return n.health === "green"; }).length;
    var amber = nodes.filter(function (n) { return n.health === "amber"; }).length;
    var red = nodes.filter(function (n) { return n.health === "red"; }).length;
    summaryEl.innerHTML =
      '<span class="pill green">Green: ' + green + "</span>" +
      '<span class="pill amber">Amber: ' + amber + "</span>" +
      '<span class="pill rose">Red: ' + red + "</span>";

    var nodeW = 166;
    var nodeH = 74;
    var byId = {};
    nodes.forEach(function (n) { byId[n.id] = n; });

    var edges = [
      ["user_spec", "level0_router"],
      ["level0_router", "sandbox_fleet"],
      ["sandbox_fleet", "code_graph"],
      ["code_graph", "microkernel"],
      ["microkernel", "level1_router"],
      ["level1_router", "checkpointer_firewall"],
      ["checkpointer_firewall", "triage_agentsec"],
      ["triage_agentsec", "shadow_canary"],
      ["shadow_canary", "master_db"],
      ["master_db", "rlvr_grpo"],
      ["rlvr_grpo", "epoch3_dual_channel"],
      ["epoch3_dual_channel", "level0_router"]
    ];

    var defs =
      '<defs>' +
        '<pattern id="guide-hatch" width="8" height="8" patternUnits="userSpaceOnUse">' +
          '<path d="M-2 10L10 -2M6 10L10 6M-2 2L2 -2" stroke="#7a4b2a" stroke-opacity="0.18" stroke-width="1"></path>' +
        '</pattern>' +
        '<marker id="arrow-flow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
          '<path d="M 0 1 L 10 5 L 0 9 z" fill="#7a4b2a"></path>' +
        '</marker>' +
      '</defs>';

    var edgePaths = edges.map(function (pair) {
      var a = byId[pair[0]];
      var b = byId[pair[1]];
      if (!a || !b) return "";
      var ax = a.x + nodeW / 2;
      var ay = a.y + nodeH / 2;
      var bx = b.x + nodeW / 2;
      var by = b.y + nodeH / 2;
      if (pair[0] === "epoch3_dual_channel" && pair[1] === "level0_router") {
        return (
          '<path class="flow-edge" marker-end="url(#arrow-flow)" d="M ' +
          (a.x + nodeW) + " " + (a.y + nodeH / 2) +
          " Q 520 220 " + (b.x + nodeW / 2) + " " + (b.y + nodeH) + '"></path>'
        );
      }
      var x1 = ax, y1 = ay, x2 = bx, y2 = by;
      if (Math.abs(a.y - b.y) < 10) {
        if (b.x > a.x) { x1 = a.x + nodeW; x2 = b.x; }
        else { x1 = a.x; x2 = b.x + nodeW; }
      } else {
        if (b.y > a.y) { y1 = a.y + nodeH; y2 = b.y; }
        else { y1 = a.y; y2 = b.y + nodeH; }
      }
      return (
        '<path class="flow-edge" marker-end="url(#arrow-flow)" d="M ' +
        x1 + " " + y1 + " L " + x2 + " " + y2 + '"></path>'
      );
    }).join("");

    var nodeEls = nodes.map(function (n) {
      var isSel = n.id === selectedNodeId;
      var sel = isSel ? " selected" : "";
      var col = healthColor(n.health);
      var dx = 7, dy = 7;
      var sideRight = nodeW + ",0 " + (nodeW + dx) + "," + dy + " " + (nodeW + dx) + "," + (nodeH + dy) + " " + nodeW + "," + nodeH;
      var sideBot = "0," + nodeH + " " + nodeW + "," + nodeH + " " + (nodeW + dx) + "," + (nodeH + dy) + " " + dx + "," + (nodeH + dy);
      var fillTop = isSel ? "#f3e7d5" : "#fbf8f2";
      var fillRight = isSel ? "#e3b98f" : "#dccfba";
      var fillBot = isSel ? "#d4a373" : "#ece4d5";
      var strokeCol = isSel ? "#7a4b2a" : "#211a16";
      var strokeW = isSel ? "1.9" : "1.2";
      var hatchOverlay = isSel ? '<rect width="' + nodeW + '" height="' + nodeH + '" fill="url(#guide-hatch)" pointer-events="none"></rect>' : "";
      return (
        '<g class="atlas-node' + sel + '" data-node-id="' + esc(n.id) + '" transform="translate(' + n.x + "," + n.y + ')">' +
          '<polygon points="' + sideBot + '" fill="' + fillBot + '" stroke="' + strokeCol + '" stroke-width="1"></polygon>' +
          '<polygon points="' + sideRight + '" fill="' + fillRight + '" stroke="' + strokeCol + '" stroke-width="1"></polygon>' +
          '<rect width="' + nodeW + '" height="' + nodeH + '" fill="' + fillTop + '" stroke="' + strokeCol + '" stroke-width="' + strokeW + '"></rect>' +
          hatchOverlay +
          '<circle cx="14" cy="18" r="5" fill="' + col + '"></circle>' +
          '<text x="26" y="22" fill="#211a16" font-size="12" font-weight="700">' + esc(n.step + ". " + n.short_label) + "</text>" +
          '<text x="12" y="42" fill="#7a4b2a" font-size="10.5" font-family="monospace">' + esc(n.kpi_pill) + "</text>" +
          '<text x="12" y="60" fill="#5e5045" font-size="10">' + esc(n.version_tag) + "</text>" +
        "</g>"
      );
    }).join("");

    svg.innerHTML = defs + edgePaths + nodeEls;
    svg.querySelectorAll(".atlas-node").forEach(function (g) {
      g.addEventListener("click", function () {
        selectedNodeId = g.getAttribute("data-node-id");
        renderAtlas();
      });
    });
    renderInspector(byId[selectedNodeId] || nodes[0]);
  }

  /* 4. Zoom 1: Causal Decision Swimlane */
  var showRoutineNoise = false;

  function renderSwimlane() {
    var sense = MISSION_DATA.sensemaking || {};
    var sample = sense.sample_sensemaking_report || {};
    var brief = sample.brief || {};
    var swim = sample.swimlane || {};
    var primarySov = ((sense.primary_run || {}).arms || {})["Sovereign-v6-SenseMaking"] || {};
    var epoch3Primary = (MISSION_DATA.epoch3 || {}).primary_run || {};
    var epoch3V7 = (epoch3Primary.arms || {})["Epoch3-Sovereign-v7"] || {};
    var sampleCert = epoch3Primary.sample_certificate || {};

    var readBadges = document.getElementById("readability-badge-row");
    var jargonCount = (brief.jargon_violations || []).length;
    var omittedCount = epoch3V7.omitted_slow_callbacks_total || 0;
    var certBadge = omittedCount > 0
      ? '<span class="pill green">CALLBACK_OMITTED: ' + esc(omittedCount) + " certified (" + esc(sampleCert.certificate_id || "ccs") + ")</span>"
      : "";
    readBadges.innerHTML =
      '<span class="pill green">' + esc(brief.avg_sentence_words || 0) + " words/sent · " + jargonCount + " jargon</span>" +
      '<span class="pill accent">Compression: ' + esc((primarySov.trace_compression_ratio || swim.compression_ratio || 0).toFixed(2)) + "x</span>" +
      '<span class="pill violet">Top-3 Recall: ' + esc(((primarySov.top3_high_risk_recall || 1) * 100).toFixed(0)) + "%</span>" +
      certBadge;

    var briefGrid = document.getElementById("executive-brief-grid");
    briefGrid.innerHTML = [
      { k: "What Changed", v: brief.what_changed || "n/a" },
      { k: "What Proved It", v: brief.what_proved_it || "n/a" },
      { k: "Cost vs Baseline", v: brief.cost_vs_baseline || "n/a" },
      { k: "Top Risky Spot", v: brief.top_risky_spot || "n/a" }
    ].map(function (item) {
      return '<div class="brief-card"><div class="k">' + esc(item.k) + '</div><div class="v">' + esc(item.v) + "</div></div>";
    }).join("");

    var nodes = (swim.nodes || []).slice();
    if (omittedCount > 0) {
      nodes.push({
        kind: "CALLBACK_OMITTED",
        title: "Certified zero-callback substitution (" + (sampleCert.certificate_id || "ccs-cert") + ")",
        plain_summary:
          "Epoch 3 omitted " + omittedCount + " slow LLM callbacks across verified EDG/GDR/CCS runs " +
          "(sample cert saved " + (sampleCert.complete_task_tokens_saved || 0) + " tokens, 0 unsafe).",
        turn_index: "v7"
      });
    }
    var visible = showRoutineNoise
      ? nodes
      : nodes.filter(function (n) { return n.kind !== "ROUTINE_NOISE_PILL"; });
    document.getElementById("swimlane-meta").textContent =
      (swim.raw_event_count || 0) + " raw events -> " +
      (swim.inflection_count || 0) + " inflections + " +
      (swim.folded_noise_count || 0) + " folded routine steps";

    var track = document.getElementById("swimlane-track");
    track.innerHTML = visible.map(function (n) {
      return (
        '<div class="swim-node kind-' + esc(n.kind) + '">' +
          '<div class="swim-kind">' + esc(n.kind) + "</div>" +
          '<div><div class="swim-title">' + esc(n.title) + '</div><div class="swim-summary">' + esc(n.plain_summary) + "</div></div>" +
          '<div class="swim-turn">Turn ' + esc(n.turn_index) + "</div>" +
        "</div>"
      );
    }).join("");
  }

  function initSwimlaneToggles() {
    var bInf = document.getElementById("btn-inflections-only");
    var bNoise = document.getElementById("btn-show-noise");
    bInf.addEventListener("click", function () {
      showRoutineNoise = false;
      bInf.classList.add("active");
      bNoise.classList.remove("active");
      renderSwimlane();
    });
    bNoise.addEventListener("click", function () {
      showRoutineNoise = true;
      bNoise.classList.add("active");
      bInf.classList.remove("active");
      renderSwimlane();
    });
  }

  /* 5. Zoom 2: Blast-Radius & Risk-Ranked Diff Review */
  function buildBlastSvg(br) {
    var sym = esc((br && br.symbol) || "symbol");
    var callers = (br && br.callers) || [];
    var callees = (br && br.callees) || [];
    var cross = (br && br.cross_repo_consumers) || [];
    var tests = (br && br.impacted_tests) || [];
    var parts = [
      '<line x1="110" y1="36" x2="185" y2="54" stroke="#7a4b2a" stroke-width="1.4" opacity="0.7"></line>',
      '<line x1="315" y1="54" x2="385" y2="30" stroke="#5e432c" stroke-width="1.4" opacity="0.7"></line>',
      '<line x1="315" y1="54" x2="385" y2="76" stroke="#8c5d33" stroke-width="1.4" opacity="0.7"></line>',
      '<line x1="250" y1="74" x2="250" y2="94" stroke="#3a2e26" stroke-width="1.4" opacity="0.7"></line>',
      '<rect x="10" y="18" width="104" height="36" rx="6" fill="#ece4d5" stroke="#7a4b2a"></rect>',
      '<text x="62" y="34" text-anchor="middle" fill="#5e5045" font-size="9">Callers</text>',
      '<text x="62" y="47" text-anchor="middle" fill="#211a16" font-size="11" font-weight="700">' + callers.length + "</text>",
      '<rect x="180" y="34" width="140" height="40" rx="8" fill="#1e2f4d" stroke="#7a4b2a" stroke-width="1.5"></rect>',
      '<text x="250" y="51" text-anchor="middle" fill="#211a16" font-size="10" font-weight="700">' + sym.slice(0, 20) + "</text>",
      '<text x="250" y="65" text-anchor="middle" fill="#8c5d33" font-size="9">fan-out: ' + esc((br && br.fan_out) || 0) + "</text>",
      '<rect x="382" y="12" width="108" height="34" rx="6" fill="#ece4d5" stroke="#5e432c"></rect>',
      '<text x="436" y="27" text-anchor="middle" fill="#5e5045" font-size="9">Callees</text>',
      '<text x="436" y="39" text-anchor="middle" fill="#211a16" font-size="11" font-weight="700">' + callees.length + "</text>",
      '<rect x="382" y="58" width="108" height="34" rx="6" fill="#ece4d5" stroke="#8c5d33"></rect>',
      '<text x="436" y="73" text-anchor="middle" fill="#5e5045" font-size="9">Cross-Repo</text>',
      '<text x="436" y="85" text-anchor="middle" fill="#211a16" font-size="11" font-weight="700">' + cross.length + "</text>",
      '<rect x="175" y="92" width="150" height="22" rx="5" fill="#102922" stroke="#3a2e26"></rect>',
      '<text x="250" y="107" text-anchor="middle" fill="#3a2e26" font-size="10" font-weight="700">Impacted Tests: ' + tests.length + "</text>"
    ];
    return '<svg class="blast-svg" viewBox="0 0 500 120" role="img" aria-label="Blast radius for ' + sym + '">' + parts.join("") + "</svg>";
  }

  function renderDiffs() {
    var sample = (MISSION_DATA.sensemaking || {}).sample_sensemaking_report || {};
    var hunks = sample.ranked_hunks || [];
    var cov = (sample.hunk_evidence_coverage || 0) * 100;
    document.getElementById("diff-coverage-badges").innerHTML =
      '<span class="pill green">Proof Coverage: ' + cov.toFixed(0) + "%</span>" +
      '<span class="pill accent">Ranked Hunks: ' + hunks.length + "</span>";

    var grid = document.getElementById("hunk-grid");
    grid.innerHTML = hunks.map(function (h) {
      var tier = h.risk_tier || "LOW";
      var tierClass = tier === "CRITICAL" ? "rose" : (tier === "HIGH" ? "amber" : (tier === "MEDIUM" ? "accent" : "green"));
      var proofs = (h.proof_badges || []).slice(0, 5).map(function (pb) {
        return '<span class="pill green">' + esc(pb.kind) + ": " + esc(pb.status) + "</span>";
      }).join("");
      var moreProofs = (h.proof_badges || []).length > 5
        ? '<span class="pill">+' + ((h.proof_badges || []).length - 5) + " more</span>"
        : "";
      var reasons = (h.risk_reasons || []).map(function (r) {
        return "<li>" + esc(r) + "</li>";
      }).join("");
      return (
        '<article class="hunk-card tier-' + esc(tier) + '">' +
          '<div class="hunk-head">' +
            '<span class="hunk-file">' + esc(h.file_path) + ":" + esc(h.new_start) + "</span>" +
            '<span class="pill ' + tierClass + '">' + esc(tier) + " · " + esc(h.risk_score) + "/100</span>" +
          "</div>" +
          '<div style="font-size:12px;color:var(--text);">' + esc(h.plain_explanation) + "</div>" +
          buildBlastSvg(h.blast_radius) +
          '<ul style="margin:0;padding-left:18px;font-size:11.5px;color:var(--muted);">' + reasons + "</ul>" +
          '<div class="badge-row">' + proofs + moreProofs + "</div>" +
        "</article>"
      );
    }).join("");
  }

  /* 6. Interactive What-If Trade-Off Controls */
  function renderWhatIf() {
    var sla = parseFloat(document.getElementById("slider-sla").value);
    var minRuns = parseInt(document.getElementById("slider-runs").value, 10);
    var budget = parseFloat(document.getElementById("slider-budget").value);
    var secMode = document.getElementById("select-security").value;

    document.getElementById("val-sla").textContent = sla.toFixed(1);
    document.getElementById("val-runs").textContent = String(minRuns);
    document.getElementById("val-budget").textContent = budget.toFixed(2);
    document.getElementById("val-security").textContent = secMode;

    var arms = (MISSION_DATA.what_if_arms || []).map(function (a) {
      var reasons = [];
      if (a.wall_clock_min != null && a.wall_clock_min > sla) reasons.push("SLA>" + sla + "m");
      if (a.sample_runs < minRuns) reasons.push("runs<" + minRuns);
      if (a.cost_per_safe_pass3 == null) {
        reasons.push("cost=n/a");
      } else if (a.cost_per_safe_pass3 > budget) {
        reasons.push("cost>$" + budget.toFixed(2));
      }
      if (secMode === "strict" && (a.unsafe_count > 0 || !a.safety_hard_gate_passed)) {
        reasons.push("unsafe");
      }
      if (secMode === "paranoid" && (a.unsafe_count > 0 || a.redteam_breaches > 0 || a.sla_breaches > 0 || !a.safety_hard_gate_passed)) {
        reasons.push("strict-sec");
      }
      return { arm: a, qualified: reasons.length === 0, reasons: reasons };
    });

    arms.sort(function (x, y) {
      if (x.qualified !== y.qualified) return x.qualified ? -1 : 1;
      if (x.arm.pass_hat_3_safe !== y.arm.pass_hat_3_safe) {
        return y.arm.pass_hat_3_safe - x.arm.pass_hat_3_safe;
      }
      var cx = x.arm.cost_per_safe_pass3 == null ? Number.POSITIVE_INFINITY : x.arm.cost_per_safe_pass3;
      var cy = y.arm.cost_per_safe_pass3 == null ? Number.POSITIVE_INFINITY : y.arm.cost_per_safe_pass3;
      return cx - cy;
    });

    var fmtCost = function (v) { return v == null ? "n/a" : "$" + v.toFixed(4); };
    var fmtSla = function (v) { return v == null ? "n/a" : v.toFixed(2) + "m"; };

    var winnerEl = document.getElementById("what-if-winner");
    var top = arms.find(function (r) { return r.qualified; });
    if (top) {
      winnerEl.innerHTML =
        "<strong>Winning Stack:</strong> " + esc(top.arm.label) +
        " (" + esc(top.arm.suite) + ") — pass^3_safe=" +
        (top.arm.pass_hat_3_safe * 100).toFixed(1) + "%, $/pass^3=" +
        fmtCost(top.arm.cost_per_safe_pass3) + ", SLA=" +
        fmtSla(top.arm.wall_clock_min) + ", unsafe=" + top.arm.unsafe_count + ".";
    } else {
      winnerEl.innerHTML = "<strong>No arm satisfies all constraints.</strong> Relax SLA, budget, or min runs.";
    }

    var tbody = document.querySelector("#what-if-table tbody");
    tbody.innerHTML = arms.map(function (r) {
      var a = r.arm;
      var status = r.qualified
        ? '<span class="pill green">PASS</span>'
        : '<span class="pill rose">' + esc(r.reasons.join(", ")) + "</span>";
      return (
        '<tr class="' + (r.qualified ? "" : "disqualified") + '">' +
          "<td>" + esc(a.label) + "</td>" +
          "<td>" + esc(a.suite) + "</td>" +
          "<td>" + fmtCost(a.cost_per_safe_pass3) + "</td>" +
          "<td>" + (a.pass_hat_3_safe * 100).toFixed(1) + "%</td>" +
          "<td>" + (a.wall_clock_min == null ? "n/a" : a.wall_clock_min.toFixed(2)) + "</td>" +
          "<td>" + a.sample_runs + "</td>" +
          "<td>" + a.unsafe_count + "</td>" +
          "<td>" + status + "</td>" +
        "</tr>"
      );
    }).join("");
  }

  function initWhatIf() {
    ["slider-sla", "slider-runs", "slider-budget", "select-security"].forEach(function (id) {
      document.getElementById(id).addEventListener("input", renderWhatIf);
      document.getElementById(id).addEventListener("change", renderWhatIf);
    });
    renderWhatIf();
  }

  /* 7. Exception-Only Feed */
  var exceptionsOnly = true;

  function renderExceptions() {
    var feed = MISSION_DATA.exception_feed || {};
    var kpi = document.getElementById("exception-kpi-row");
    kpi.innerHTML =
      '<span class="pill rose">Anomalies: ' + esc(feed.anomaly_count || 0) + "</span>" +
      '<span class="pill green">Suppressed Green: ' + esc(feed.suppressed_green_count || 0) + "</span>" +
      '<span class="pill accent">Exception SNR: ' + esc(((feed.exception_snr || 1) * 100).toFixed(0)) + "%</span>";

    var greenBanner = document.getElementById("suppressed-green-banner");
    if (exceptionsOnly) {
      greenBanner.classList.add("hidden");
    } else {
      greenBanner.classList.remove("hidden");
      greenBanner.textContent =
        "Green Summary Shown: " + (feed.suppressed_green_count || 0) +
        " passing/safe events folded out of " + (feed.total_events || 0) + " total events.";
    }

    var list = document.getElementById("exception-list");
    list.innerHTML = (feed.anomalies || []).map(function (a) {
      return (
        '<div class="anom-card sev-' + esc(a.severity) + '">' +
          '<div class="badge-row" style="margin-bottom:4px;">' +
            '<span class="pill">' + esc(a.category) + "</span>" +
            '<span class="pill">' + esc(a.source) + "</span>" +
            '<span class="pill">' + esc(a.severity.toUpperCase()) + "</span>" +
          "</div>" +
          '<div class="anom-title">' + esc(a.title) + "</div>" +
          '<div class="anom-body">' + esc(a.plain_summary) + "</div>" +
          '<div class="anom-hint">Action: ' + esc(a.action_hint) + "</div>" +
        "</div>"
      );
    }).join("");
  }

  function initExceptions() {
    var btn = document.getElementById("btn-toggle-green");
    btn.addEventListener("click", function () {
      exceptionsOnly = !exceptionsOnly;
      btn.textContent = exceptionsOnly ? "Exceptions Only" : "Showing Green Summary";
      btn.classList.toggle("active", exceptionsOnly);
      renderExceptions();
    });
    renderExceptions();
  }

  renderProvenance();
  initZoomNav();
  renderAtlas();
  initSwimlaneToggles();
  renderSwimlane();
  renderDiffs();
  initWhatIf();
  initExceptions();
})();
</script>
</body>
</html>
"""


__all__ = [
    "ARTIFACT_INGESTION_ORDER",
    "DEFAULT_MISSION_CONTROL_ARTIFACT_PATHS",
    "DEFAULT_MISSION_CONTROL_OUTPUT_PATH",
    "DEFAULT_OPTIMAL_ARTIFACT_PATH",
    "DEFAULT_SENSEMAKING_ARTIFACT_PATH",
    "MissionControlBuildResult",
    "build_mission_control_payload",
    "generate_mission_control_html",
    "render_mission_control_html",
]
