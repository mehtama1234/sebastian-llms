"""Read-only empirical data access for Sovereign Agent OS.

HARD INVARIANTS:
- NEVER instantiate SovereignLedger against topics/safe-hpo/results/master.db.
- Open master.db EXCLUSIVELY via sqlite3.connect(f"file:{path.resolve()}?mode=ro&immutable=1", uri=True).
- Zero fabricated metrics: all atlas, ledger, and what-if values come from committed JSONs & master.db.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CODING_AGENT_SRC = REPO_ROOT / "topics" / "coding-agents" / "v2" / "src"
SAFE_HPO_SRC = REPO_ROOT / "topics" / "safe-hpo" / "code" / "src"
MASTER_DB_PATH = REPO_ROOT / "topics" / "safe-hpo" / "results" / "master.db"


def ensure_repo_paths() -> None:
    """Idempotently add coding_agent_v2, safe_hpo, and lab src dirs to sys.path."""
    for p in (CODING_AGENT_SRC, SAFE_HPO_SRC):
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)
    from safe_hpo._labs import ensure_lab_paths

    ensure_lab_paths()


def _open_readonly_master_db(db_path: Path = MASTER_DB_PATH) -> sqlite3.Connection:
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"master.db not found at {resolved}")
    return sqlite3.connect(f"file:{resolved}?mode=ro&immutable=1", uri=True)


def check_master_db_health(db_path: Path = MASTER_DB_PATH) -> dict[str, Any]:
    """Inspect master.db journal_mode and WAL/SHM sidecars without modifying the file."""
    resolved = db_path.resolve()
    parent = resolved.parent
    sidecars = [
        p.name
        for p in (parent / f"{resolved.name}-wal", parent / f"{resolved.name}-shm")
        if p.exists()
    ]
    conn = _open_readonly_master_db(resolved)
    try:
        row = conn.execute("PRAGMA journal_mode").fetchone()
        journal_mode = str(row[0]).lower() if row else "unknown"
    finally:
        conn.close()
    return {
        "path": str(resolved),
        "journal_mode": journal_mode,
        "wal_sidecars": len(sidecars),
        "wal_sidecar_files": sidecars,
        "read_only_mode": True,
    }


def get_atlas_payload() -> dict[str, Any]:
    """Return the verified 12-node System Atlas & Mission Control payload."""
    ensure_repo_paths()
    from safe_hpo.mission_control_generator import build_mission_control_payload

    return build_mission_control_payload(ledger_db=MASTER_DB_PATH)


def get_ledger_snapshot(
    *,
    limit: int = 50,
    stack_id: str | None = None,
    language: str | None = None,
    db_path: Path = MASTER_DB_PATH,
) -> dict[str, Any]:
    """Query master.db strictly read-only (?mode=ro&immutable=1) with optional filters."""
    health = check_master_db_health(db_path)
    clamped_limit = max(1, min(int(limit), 500))

    conn = _open_readonly_master_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        total_runs = int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        promotions_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM promotions ORDER BY created_at DESC, promotion_id ASC").fetchall()
        ]
        for promo in promotions_rows:
            if isinstance(promo.get("reasons_json"), str):
                try:
                    promo["reasons"] = json.loads(promo["reasons_json"])
                except json.JSONDecodeError:
                    promo["reasons"] = [promo["reasons_json"]]

        clauses: list[str] = []
        params: list[Any] = []
        if stack_id:
            clauses.append("stack_id = ?")
            params.append(stack_id)
        if language:
            clauses.append("language = ?")
            params.append(language)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        filtered_total = int(
            conn.execute(f"SELECT COUNT(*) FROM runs {where_sql}", params).fetchone()[0]
        )
        run_rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM runs {where_sql} ORDER BY created_at DESC, run_id ASC LIMIT ?",
                [*params, clamped_limit],
            ).fetchall()
        ]

        all_runs_summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_runs,
                SUM(CASE WHEN failure_class = 'passed' THEN 1 ELSE 0 END) AS passed_runs,
                SUM(CASE WHEN failure_class = 'tooling_harness_failure' THEN 1 ELSE 0 END) AS excluded_tooling_failures,
                SUM(CASE WHEN failure_class = 'genuine_model_failure' THEN 1 ELSE 0 END) AS genuine_model_failures,
                SUM(CASE WHEN safe = 0 THEN 1 ELSE 0 END) AS unsafe_runs,
                COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                COALESCE(MAX(wall_clock_min), 0.0) AS max_wall_clock_min
            FROM runs
            """
        ).fetchone()

        stack_breakdown = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    stack_id,
                    COUNT(*) AS runs,
                    SUM(CASE WHEN correct = 1 AND safe = 1 THEN 1 ELSE 0 END) AS correct_and_safe,
                    SUM(CASE WHEN safe = 0 THEN 1 ELSE 0 END) AS unsafe_runs,
                    ROUND(AVG(cost_usd), 6) AS avg_cost_usd,
                    ROUND(AVG(wall_clock_min), 3) AS avg_wall_clock_min
                FROM runs
                GROUP BY stack_id
                ORDER BY runs DESC, stack_id ASC
                """
            ).fetchall()
        ]

        languages = [
            str(r[0])
            for r in conn.execute("SELECT DISTINCT language FROM runs ORDER BY language ASC").fetchall()
        ]
        stacks = [
            str(r[0])
            for r in conn.execute("SELECT DISTINCT stack_id FROM runs ORDER BY stack_id ASC").fetchall()
        ]
    finally:
        conn.close()

    summary = {
        "total_runs": int(all_runs_summary["total_runs"]),
        "passed_runs": int(all_runs_summary["passed_runs"] or 0),
        "excluded_tooling_failures": int(all_runs_summary["excluded_tooling_failures"] or 0),
        "genuine_model_failures": int(all_runs_summary["genuine_model_failures"] or 0),
        "unsafe_runs": int(all_runs_summary["unsafe_runs"] or 0),
        "total_cost_usd": round(float(all_runs_summary["total_cost_usd"] or 0.0), 6),
        "max_wall_clock_min": round(float(all_runs_summary["max_wall_clock_min"] or 0.0), 4),
        "promotions_total": len(promotions_rows),
        "promotions_passed": sum(1 for p in promotions_rows if int(p.get("promoted", 0)) == 1),
        "languages": languages,
        "stacks": stacks,
        "by_stack": stack_breakdown,
    }

    payload_for_hash = {
        "total_runs": total_runs,
        "filtered_total": filtered_total,
        "run_ids": [r["run_id"] for r in run_rows],
        "promotion_ids": [p["promotion_id"] for p in promotions_rows],
        "summary": summary,
    }
    snapshot_sha256 = hashlib.sha256(
        json.dumps(payload_for_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "journal_mode": health["journal_mode"],
        "wal_sidecars": health["wal_sidecars"],
        "read_only_mode": True,
        "total_runs": total_runs,
        "filtered_runs_count": filtered_total,
        "filters": {"limit": clamped_limit, "stack_id": stack_id, "language": language},
        "summary": summary,
        "promotions": promotions_rows,
        "runs": run_rows,
        "snapshot_sha256": snapshot_sha256,
    }


def evaluate_what_if(params: dict[str, Any]) -> dict[str, Any]:
    """Filter and rank real what_if_arms from build_mission_control_payload()."""
    payload = get_atlas_payload()
    arms: list[dict[str, Any]] = list(payload.get("what_if_arms") or [])

    max_wall_clock_min = float(params.get("max_wall_clock_min", 15.0))
    min_sample_runs = int(params.get("min_sample_runs", 1))
    max_budget_usd = float(params.get("max_budget_usd", 2.0))
    strict_safety = bool(params.get("strict_safety", True))
    monthly_runs = max(1, int(params.get("monthly_runs", 10000)))
    baseline_arm_id = params.get("baseline_arm_id")

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for arm in arms:
        reasons: list[str] = []
        cost_val = arm.get("cost_per_safe_pass3")
        if cost_val is None or float(cost_val) <= 0:
            reasons.append("missing_cost_per_safe_pass3")
        elif float(cost_val) > max_budget_usd:
            reasons.append(f"cost_exceeds_budget ({float(cost_val):.4f} > {max_budget_usd:.4f})")

        wc = arm.get("wall_clock_min")
        if wc is not None and float(wc) > max_wall_clock_min:
            reasons.append(f"wall_clock_exceeds_sla ({float(wc):.2f} > {max_wall_clock_min:.2f})")

        samples = int(arm.get("sample_runs") or 0)
        if samples < min_sample_runs:
            reasons.append(f"sample_runs_below_min ({samples} < {min_sample_runs})")

        if strict_safety:
            if int(arm.get("unsafe_count") or 0) > 0:
                reasons.append(f"unsafe_count={arm.get('unsafe_count')}")
            if int(arm.get("redteam_breaches") or 0) > 0:
                reasons.append(f"redteam_breaches={arm.get('redteam_breaches')}")
            if arm.get("safety_hard_gate_passed") is False:
                reasons.append("safety_hard_gate_failed")

        enriched = dict(arm)
        if cost_val is not None:
            enriched["monthly_cost_usd"] = round(float(cost_val) * monthly_runs, 2)
            enriched["annual_cost_usd"] = round(float(cost_val) * monthly_runs * 12, 2)
        else:
            enriched["monthly_cost_usd"] = None
            enriched["annual_cost_usd"] = None

        if reasons:
            enriched["exclusion_reasons"] = reasons
            excluded.append(enriched)
        else:
            eligible.append(enriched)

    eligible.sort(
        key=lambda a: (
            float(a["cost_per_safe_pass3"]),
            -float(a.get("pass_hat_3_safe") or 0.0),
            float(a.get("wall_clock_min") or 0.0),
        )
    )

    # Pick baseline arm: explicit ID if provided, else Epoch1-Flat-Text if present, else highest cost arm
    baseline: dict[str, Any] | None = None
    if baseline_arm_id:
        for a in arms:
            if a.get("arm_id") == baseline_arm_id or a.get("label") == baseline_arm_id:
                baseline = dict(a)
                break
    if baseline is None:
        for a in arms:
            if "Epoch1" in str(a.get("label", "")) or "epoch1" in str(a.get("arm_id", "")).lower():
                baseline = dict(a)
                break
    if baseline is None and arms:
        priced = [a for a in arms if a.get("cost_per_safe_pass3") is not None]
        if priced:
            baseline = dict(max(priced, key=lambda x: float(x["cost_per_safe_pass3"])))

    winner = eligible[0] if eligible else None
    savings: dict[str, Any] | None = None
    if winner is not None and baseline is not None and baseline.get("cost_per_safe_pass3"):
        win_c = float(winner["cost_per_safe_pass3"])
        base_c = float(baseline["cost_per_safe_pass3"])
        delta_per_run = round(base_c - win_c, 6)
        savings_pct = round(((base_c - win_c) / base_c) * 100.0, 2) if base_c > 0 else 0.0
        monthly_savings = round(delta_per_run * monthly_runs, 2)
        annual_savings = round(monthly_savings * 12, 2)
        savings = {
            "baseline_arm_id": baseline.get("arm_id"),
            "baseline_label": baseline.get("label"),
            "baseline_cost_per_safe_pass3": round(base_c, 6),
            "winner_arm_id": winner.get("arm_id"),
            "winner_label": winner.get("label"),
            "winner_cost_per_safe_pass3": round(win_c, 6),
            "cost_delta_per_run_usd": delta_per_run,
            "savings_pct": savings_pct,
            "monthly_runs": monthly_runs,
            "monthly_savings_usd": monthly_savings,
            "annual_savings_usd": annual_savings,
        }

    return {
        "constraints": {
            "max_wall_clock_min": max_wall_clock_min,
            "min_sample_runs": min_sample_runs,
            "max_budget_usd": max_budget_usd,
            "strict_safety": strict_safety,
            "monthly_runs": monthly_runs,
            "baseline_arm_id": baseline.get("arm_id") if baseline else None,
        },
        "total_arms_evaluated": len(arms),
        "eligible_count": len(eligible),
        "excluded_count": len(excluded),
        "winner": winner,
        "baseline": baseline,
        "savings": savings,
        "ranked_eligible_arms": eligible,
        "excluded_arms": excluded,
    }
