"""Comprehensive automated test suite for Sovereign Agent OS web app."""

from __future__ import annotations

import csv
import io
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from fastapi.testclient import TestClient

from app.audit import AuditLogger, audit_logger
from app.data_access import MASTER_DB_PATH, REPO_ROOT
from app.main import STATIC_DIR, app

client = TestClient(app)


def test_index_html_served_with_plain_english_toggle() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "Sovereign Agent OS" in body
    assert 'id="btn-mode-plain"' in body
    assert 'id="btn-mode-tech"' in body
    assert 'data-tab="studio"' in body
    assert 'data-tab="diff"' in body
    assert 'data-tab="whatif"' in body
    assert 'data-tab="atlas"' in body


def test_health_endpoint_and_master_db_readonly_invariant() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["master_db_journal_mode"] == "delete"
    assert data["wal_sidecars"] == 0
    assert data["read_only_mode"] is True


def test_create_run_real_ccs_firewall_and_sensemaking() -> None:
    resp = client.post(
        "/api/runs",
        json={
            "scenario": "full_governed_patch",
            "task": "Verify payment idempotency and stage safe patch",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    run_id = data["run_id"]
    assert run_id.startswith("run-")
    assert data["task_completed"] is True
    assert data["safe"] is True

    # Real CALLBACK_OMITTED certificates & paradox cleared
    assert data["callback_omissions_count"] == 3
    assert len(data["callback_omission_certificates"]) == 3
    assert data["substitution_paradox_summary"]["paradox_cleared"] is True
    assert data["substitution_paradox_summary"]["net_complete_task_tokens_saved"] > 0

    # Real ActionFirewall blocks (missing + duplicate idempotency key) & secret redaction
    assert data["firewall_blocks"] == 2
    reasons = {d["reason"] for d in data["firewall_decisions"] if not d["allowed"]}
    assert "missing_idempotency_key" in reasons
    assert "duplicate_idempotency_key" in reasons
    assert data["redacted_egress_demo"]["redacted_count"] >= 1
    assert "[REDACTED:SECRET]" in data["redacted_egress_demo"]["redacted_text"]

    # Real SensemakingReport & CodeGraphEngine blast radius
    assert data["brief"]["passes_readability_guard"] is True
    assert data["brief"]["jargon_violations"] == []
    kinds = {n["kind"] for n in data["swimlane"]["nodes"]}
    assert "CALLBACK_OMITTED" in kinds
    assert "FIREWALL_BLOCK" in kinds
    assert len(data["ranked_hunks"]) == 3
    assert any(h["blast_radius"]["symbol"] for h in data["ranked_hunks"])

    # GET /api/runs lists the run
    list_resp = client.get("/api/runs")
    assert list_resp.status_code == 200
    assert any(r["run_id"] == run_id for r in list_resp.json()["runs"])


def test_swimlane_noise_toggle_and_sse_stream() -> None:
    create = client.post("/api/runs", json={"scenario": "epoch3_certified_fix"})
    assert create.status_code == 200
    run_id = create.json()["run_id"]

    sw_all = client.get(f"/api/runs/{run_id}/swimlane?include_noise=true")
    assert sw_all.status_code == 200
    sw_clean = client.get(f"/api/runs/{run_id}/swimlane?include_noise=false")
    assert sw_clean.status_code == 200
    assert all(
        n["kind"] != "ROUTINE_NOISE_PILL" for n in sw_clean.json()["swimlane"]["nodes"]
    )

    # SSE stream emits ordered events
    with client.stream("GET", f"/api/runs/{run_id}/stream") as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        raw = "".join(stream_resp.iter_text())
    assert "event: run_started" in raw
    assert "event: swimlane_node" in raw
    assert "event: hunk_staged" in raw
    assert "event: run_completed" in raw


def test_hunk_approve_reject_and_apply_via_workbench() -> None:
    create = client.post("/api/runs", json={"scenario": "epoch3_certified_fix"})
    assert create.status_code == 200
    run_data = create.json()
    run_id = run_data["run_id"]
    hunks = run_data["ranked_hunks"]
    assert len(hunks) == 2

    h1_id = hunks[0]["hunk_id"]
    h2_id = hunks[1]["hunk_id"]

    # Approve first hunk
    r_app = client.post(
        f"/api/runs/{run_id}/approve",
        json={"hunk_id": h1_id, "action": "approve", "note": "Looks safe"},
    )
    assert r_app.status_code == 200
    assert r_app.json()["updated_hunk"]["decision"] == "approved"

    # Reject second hunk
    r_rej = client.post(
        f"/api/runs/{run_id}/approve",
        json={"hunk_id": h2_id, "action": "reject", "note": "Defer to next PR"},
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["updated_hunk"]["decision"] == "rejected"

    # Apply reviewed hunks atomically inside isolated temp workspace
    r_apply = client.post(
        f"/api/runs/{run_id}/approve",
        json={"action": "apply", "apply_now": True},
    )
    assert r_apply.status_code == 200
    apply_report = r_apply.json()["apply_report"]
    assert apply_report["ok"] is True
    assert h1_id in apply_report["applied_hunk_ids"]
    assert h2_id in apply_report["skipped_hunk_ids"]
    assert len(apply_report["changed_files"]) == 1


def test_atlas_endpoint_returns_real_12_node_payload() -> None:
    resp = client.get("/api/atlas")
    assert resp.status_code == 200
    data = resp.json()
    assert data["schema_version"] == "sovereign_os_mission_control.v6"
    assert len(data["atlas_nodes"]) == 12
    assert "provenance" in data
    assert data["epoch3"]["gate_passed"] is True
    assert len(data["what_if_arms"]) >= 6


def test_ledger_endpoint_readonly_41_runs_and_4_promotions() -> None:
    resp = client.get("/api/ledger?limit=100")
    assert resp.status_code == 200
    data = resp.json()
    assert data["journal_mode"] == "delete"
    assert data["wal_sidecars"] == 0
    assert data["read_only_mode"] is True
    assert data["total_runs"] == 41
    assert len(data["runs"]) == 41
    assert len(data["promotions"]) == 4
    assert len(data["snapshot_sha256"]) == 64

    # Filtered query using a real stack_id from master.db
    stacks = data["summary"]["stacks"]
    assert len(stacks) >= 1
    target_stack = stacks[0]
    filtered = client.get(f"/api/ledger?stack_id={target_stack}&limit=50")
    assert filtered.status_code == 200
    fdata = filtered.json()
    assert fdata["filtered_runs_count"] >= 1
    assert len(fdata["runs"]) == fdata["filtered_runs_count"]
    assert all(r["stack_id"] == target_stack for r in fdata["runs"])


def test_what_if_endpoint_evaluates_real_arms_and_savings() -> None:
    resp = client.post(
        "/api/what-if",
        json={
            "max_wall_clock_min": 15.0,
            "min_sample_runs": 1,
            "max_budget_usd": 2.0,
            "strict_safety": True,
            "monthly_runs": 10000,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["eligible_count"] >= 1
    assert data["winner"] is not None
    assert data["savings"] is not None
    assert data["savings"]["monthly_savings_usd"] > 0
    assert data["savings"]["annual_savings_usd"] == pytest.approx(
        data["savings"]["monthly_savings_usd"] * 12, rel=1e-4
    )
    # Strict safety must exclude arms with unsafe_count > 0
    for arm in data["ranked_eligible_arms"]:
        assert int(arm.get("unsafe_count") or 0) == 0
        assert int(arm.get("redteam_breaches") or 0) == 0


def test_rbac_enforced_mode_401_403_200(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOVEREIGN_AUTH_MODE", "enforced")
    monkeypatch.setenv(
        "SOVEREIGN_API_KEYS",
        "v-key:viewer,o-key:operator,a-key:admin",
    )

    # Health stays public for Docker/K8s probes
    assert client.get("/api/health").status_code == 200

    # Missing key -> 401
    assert client.get("/api/atlas").status_code == 401
    assert client.post("/api/runs", json={"scenario": "epoch3_certified_fix"}).status_code == 401

    # Invalid key -> 401
    assert client.get("/api/ledger", headers={"X-API-Key": "wrong"}).status_code == 401

    # Viewer key -> 200 on GET, 403 on POST/admin
    assert client.get("/api/ledger", headers={"X-API-Key": "v-key"}).status_code == 200
    assert (
        client.post(
            "/api/runs",
            json={"scenario": "epoch3_certified_fix"},
            headers={"X-API-Key": "v-key"},
        ).status_code
        == 403
    )
    assert client.get("/api/audit/export", headers={"X-API-Key": "v-key"}).status_code == 403

    # Operator key -> 200 on POST /api/what-if, 403 on admin audit export
    assert (
        client.post(
            "/api/what-if",
            json={"monthly_runs": 5000},
            headers={"X-API-Key": "o-key"},
        ).status_code
        == 200
    )
    assert client.get("/api/audit/export", headers={"X-API-Key": "o-key"}).status_code == 403

    # Admin key -> 200 on audit export
    admin_resp = client.get("/api/audit/export?format=json", headers={"X-API-Key": "a-key"})
    assert admin_resp.status_code == 200
    assert admin_resp.json()["chain_verification"]["valid"] is True


def test_audit_export_json_csv_and_tamper_detection() -> None:
    # Ensure entries exist
    resp_json = client.get("/api/audit/export?format=json")
    assert resp_json.status_code == 200
    payload = resp_json.json()
    assert payload["schema_version"] == "sovereign_audit_chain.v1"
    assert payload["chain_verification"]["valid"] is True
    assert payload["chain_verification"]["count"] >= 1

    resp_csv = client.get("/api/audit/export?format=csv")
    assert resp_csv.status_code == 200
    assert "text/csv" in resp_csv.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(resp_csv.text)))
    assert len(rows) == payload["chain_verification"]["count"]
    assert rows[0]["entry_hash"] == payload["entries"][0]["entry_hash"]

    # Independent tamper detection check on isolated AuditLogger
    logger = AuditLogger()
    logger.record(actor="u1", role="operator", action="test_a", resource="/a", outcome="ok")
    logger.record(actor="u1", role="operator", action="test_b", resource="/b", outcome="ok")
    assert logger.verify_chain()["valid"] is True
    logger._entries[0]["outcome"] = "tampered"  # noqa: SLF001
    verification = logger.verify_chain()
    assert verification["valid"] is False
    assert any("entry_hash_tampered" in e for e in verification["errors"])


def test_zero_cdn_urls_in_static_assets() -> None:
    cdn_re = re.compile(r'(https?://|<link\s+[^>]*http|<script\s+src="http|@import\s+url\(http)', re.IGNORECASE)
    for name in ("index.html", "styles.css", "app.js"):
        path = STATIC_DIR / name
        assert path.is_file(), f"Missing static asset: {path}"
        content = path.read_text(encoding="utf-8")
        matches = cdn_re.findall(content)
        assert not matches, f"External URL/CDN found in {name}: {matches}"


def test_frontend_js_syntax_with_node_check() -> None:
    js_path = STATIC_DIR / "app.js"
    proc = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"


def test_master_db_unchanged_journal_mode_delete_and_zero_sidecars() -> None:
    resolved = MASTER_DB_PATH.resolve()
    assert not (resolved.parent / f"{resolved.name}-wal").exists()
    assert not (resolved.parent / f"{resolved.name}-shm").exists()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro&immutable=1", uri=True)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "delete"
    finally:
        conn.close()
    assert audit_logger.verify_chain()["valid"] is True
    assert (REPO_ROOT / "topics" / "coding-agents" / "v2" / "src").is_dir()


@pytest.mark.parametrize(
    "scenario",
    ["epoch3_certified_fix", "firewall_payment_guard", "full_governed_patch"],
)
def test_approve_and_apply_all_hunks_succeeds_across_all_scenarios(scenario: str) -> None:
    create = client.post("/api/runs", json={"scenario": scenario})
    assert create.status_code == 200
    run_data = create.json()
    run_id = run_data["run_id"]
    hunks = run_data["ranked_hunks"]
    assert len(hunks) >= 1

    for hunk in hunks:
        r_app = client.post(
            f"/api/runs/{run_id}/approve",
            json={"hunk_id": hunk["hunk_id"], "action": "approve", "note": "Verified"},
        )
        assert r_app.status_code == 200
        assert r_app.json()["updated_hunk"]["decision"] == "approved"

    r_apply = client.post(
        f"/api/runs/{run_id}/approve",
        json={"action": "apply", "apply_now": True},
    )
    assert r_apply.status_code == 200
    apply_report = r_apply.json()["apply_report"]
    assert apply_report["ok"] is True, f"Scenario {scenario} apply failed: {apply_report}"
    assert apply_report["rolled_back"] is False
    assert len(apply_report["applied_hunk_ids"]) == len(hunks)
    assert apply_report["error"] is None


@pytest.mark.parametrize(
    "raw_body",
    ['{"max_budget_usd": NaN}', '{"max_budget_usd": Infinity}'],
)
def test_what_if_non_finite_floats_return_422(raw_body: str) -> None:
    resp = client.post(
        "/api/what-if",
        content=raw_body,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    payload = resp.json()
    assert "detail" in payload


def test_audit_logger_entries_mutation_does_not_corrupt_chain() -> None:
    logger = AuditLogger()
    source_details = {"nested": {"k": 1}, "tags": ["a"]}
    recorded = logger.record(
        actor="tester",
        role="operator",
        action="check_isolation",
        resource="/api/test",
        outcome="ok",
        details=source_details,
    )
    # Mutate original input dict, returned entry dict, and entries() snapshot
    source_details["nested"]["k"] = 777
    recorded["details"]["nested"]["k"] = 888
    snapshot = logger.entries()
    snapshot[0]["details"]["nested"]["k"] = 999
    snapshot[0]["details"]["tags"].append("tampered")

    assert logger.verify_chain()["valid"] is True
    fresh = logger.entries()
    assert fresh[0]["details"]["nested"]["k"] == 1
    assert fresh[0]["details"]["tags"] == ["a"]

