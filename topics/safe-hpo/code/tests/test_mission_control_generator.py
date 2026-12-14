"""Tests for Sovereign Agent OS v6 Bird's-Eye Mission Control generator & CLI."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest
from safe_hpo.cockpit_generator import DEFAULT_LEDGER_DB_PATH
from safe_hpo.mission_control_generator import (
    ARTIFACT_INGESTION_ORDER,
    build_mission_control_payload,
    generate_mission_control_html,
    render_mission_control_html,
)
from safe_hpo.sovereign_control_plane import main as control_plane_main


def _assert_zero_external_cdn(html: str) -> None:
    assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", html, flags=re.IGNORECASE)
    assert not re.search(r"https?://cdn\.", html, flags=re.IGNORECASE)


def _extract_inline_script(html: str) -> str:
    match = re.search(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert match is not None, "Expected inline <script> block in mission control HTML"
    return match.group(1)


def test_mission_control_ingests_all_real_artifacts_and_readonly_ledger_without_wal(
    tmp_path: Path,
) -> None:
    db_copy = tmp_path / "master.db"
    shutil.copyfile(DEFAULT_LEDGER_DB_PATH, db_copy)

    payload = build_mission_control_payload(ledger_db=db_copy)
    assert payload["schema_version"] == "sovereign_os_mission_control.v6"

    # All 13 JSON artifacts + read-only master.db must be ingested and present
    prov = payload["provenance"]
    for key in (*ARTIFACT_INGESTION_ORDER, "ledger"):
        assert key in prov, f"Missing provenance key: {key}"
        assert prov[key]["present"] is True, f"Artifact not present: {key}"
        assert prov[key]["file_sha256"], f"Missing file_sha256 for {key}"

    # Verify zero SQLite WAL sidecars and journal_mode == 'delete'
    assert list(db_copy.parent.glob("master.db*")) == [db_copy]
    conn = sqlite3.connect(f"file:{db_copy}?mode=ro", uri=True)
    try:
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    finally:
        conn.close()
    assert journal_mode == "delete"
    assert payload["ledger"]["journal_mode"] == "delete"
    assert payload["ledger"]["read_only_mode"] is True
    assert payload["ledger"]["total_runs"] >= 40
    assert payload["ledger"]["promotions_total"] >= 4

    # All 12 Bird's-Eye Atlas nodes present with real verified metrics
    atlas_nodes = payload["atlas_nodes"]
    assert len(atlas_nodes) == 12
    expected_ids = [
        "user_spec",
        "level0_router",
        "sandbox_fleet",
        "code_graph",
        "microkernel",
        "level1_router",
        "checkpointer_firewall",
        "triage_agentsec",
        "shadow_canary",
        "master_db",
        "rlvr_grpo",
        "epoch3_dual_channel",
    ]
    assert [n["id"] for n in atlas_nodes] == expected_ids
    for node in atlas_nodes:
        assert node["health"] in {"green", "amber", "red"}
        assert node["role"]
        assert node["prevented_failure_mode"]
        assert len(node["source_files"]) >= 1
        assert len(node["metrics"]) >= 3

    assert payload["epoch3"] is not None
    assert payload["epoch3"]["gate_passed"] is True
    assert payload["activation_context"] is not None
    assert payload["activation_context"]["gate_passed"] is True

    # What-If arms populated from real benchmark artifacts
    suites = {arm["suite"] for arm in payload["what_if_arms"]}
    assert {
        "v1",
        "v2",
        "two_level_router",
        "polyglot_runtime",
        "pillar2",
        "epoch3",
    }.issubset(suites)

    # Exception-Only Feed surfaces real anomalies across sources
    exc = payload["exception_feed"]
    assert exc["anomaly_count"] >= 6
    assert exc["suppressed_green_count"] >= 40
    sources = {a["source"] for a in exc["anomalies"]}
    assert "sensemaking_benchmark" in sources
    assert "master.db" in sources


def test_mission_control_html_zero_cdn_zooms_js_syntax_and_determinism(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "run1" / "sovereign_mission_control.html"
    copy1 = tmp_path / "copy1" / "sovereign_mission_control.html"
    out2 = tmp_path / "run2" / "sovereign_mission_control.html"

    res1 = generate_mission_control_html(output_path=out1, copy_to=copy1)
    res2 = generate_mission_control_html(output_path=out2)

    assert res1.byte_identical is True
    assert res1.copy_sha256 == res1.html_sha256
    assert out1.read_bytes() == copy1.read_bytes()
    assert hashlib.sha256(out1.read_bytes()).hexdigest() == res1.html_sha256

    # Consecutive runs must be byte-for-byte deterministic
    assert res1.html_sha256 == res2.html_sha256
    assert out1.read_bytes() == out2.read_bytes()

    html = out1.read_text(encoding="utf-8")
    _assert_zero_external_cdn(html)

    # Verify Zoom 0, Zoom 1, Zoom 2, What-If, and Exception-Only Feed DOM hooks
    for marker in (
        "Sovereign Agent OS v6 — Bird's-Eye Mission Control",
        "12 End-to-End Nodes",
        'id="zoom-0-atlas"',
        'id="atlas-svg"',
        'id="atlas-inspector"',
        'id="zoom-1-swimlane"',
        'id="executive-brief-grid"',
        'id="btn-inflections-only"',
        'id="btn-show-noise"',
        'id="zoom-2-diffs"',
        'id="hunk-grid"',
        'id="what-if-panel"',
        'id="slider-sla"',
        'id="slider-runs"',
        'id="slider-budget"',
        'id="select-security"',
        'id="exception-feed-panel"',
        'id="btn-toggle-green"',
    ):
        assert marker in html, f"Missing UI marker: {marker}"

    # Verify all 6 inflection kinds + v7 CALLBACK_OMITTED are embedded
    for kind in (
        "MODEL_ESCALATION",
        "FORK_REPLAY",
        "FIREWALL_BLOCK",
        "TOOLING_RETRY",
        "BUDGET_SPIKE",
        "VERIFIER_PASS",
        "CALLBACK_OMITTED",
    ):
        assert kind in html, f"Missing inflection kind: {kind}"

    # Verify embedded JS parses cleanly with node --check (if node available)
    script_src = _extract_inline_script(html)
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_file = tmp_path / "mission_control_check.js"
        js_file.write_text(script_src, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Embedded JS syntax error:\n{proc.stderr}"


def test_mission_control_optional_finance_audit_and_cli_subcommand(
    tmp_path: Path, capsys
) -> None:
    finance_json = tmp_path / "finance_audit.json"
    finance_json.write_text(
        json.dumps(
            {
                "schema_version": "finance_sensemaking_audit.v1",
                "suppressed_green_count": 19,
                "audit_digest": "abc123def456",
                "anomalies": [
                    {
                        "anomaly_id": "fin-01",
                        "category": "idempotency_block",
                        "severity": "critical",
                        "title": "Duplicate wire blocked in finance audit",
                        "plain_summary": "Idempotency key prevented duplicate transfer.",
                        "action_hint": "Keep idempotency lock active.",
                        "run_id": "fin-run-01",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    db_copy = tmp_path / "master.db"
    shutil.copyfile(DEFAULT_LEDGER_DB_PATH, db_copy)
    out_html = tmp_path / "cli_out" / "sovereign_mission_control.html"
    copy_html = tmp_path / "cli_copy" / "sovereign_mission_control.html"

    rc = control_plane_main(
        [
            "mission-control",
            "--db",
            str(db_copy),
            "--output",
            str(out_html),
            "--copy-to",
            str(copy_html),
            "--finance-audit-json",
            str(finance_json),
        ]
    )
    assert rc == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["command"] == "mission-control"
    assert cli_data["output_path"] == str(out_html)
    assert cli_data["copy_path"] == str(copy_html)
    assert cli_data["byte_identical"] is True
    assert cli_data["html_sha256"] == cli_data["copy_sha256"]
    assert cli_data["byte_size"] > 10_000
    assert cli_data["ingested_artifacts"]["finance_audit"] is True
    assert cli_data["ingested_artifacts"]["sensemaking"] is True
    assert cli_data["ingested_artifacts"]["ledger"] is True

    # Confirm finance anomaly was merged and 0 WAL sidecars were created
    assert "Duplicate wire blocked in finance audit" in out_html.read_text(encoding="utf-8")
    assert list(db_copy.parent.glob("master.db*")) == [db_copy]


def test_mission_control_zero_fabricated_what_if_numbers_and_strict_json(
    tmp_path: Path,
) -> None:
    db_copy = tmp_path / "master.db"
    shutil.copyfile(DEFAULT_LEDGER_DB_PATH, db_copy)
    payload = build_mission_control_payload(ledger_db=db_copy)
    arms_by_id = {arm["arm_id"]: arm for arm in payload["what_if_arms"]}

    # v1 and v2 do not measure wall-clock latency -> must emit None (never fabricated floats)
    for arm in payload["what_if_arms"]:
        if arm["suite"] in {"v1", "v2", "polyglot_runtime"}:
            assert arm["wall_clock_min"] is None, f"Fabricated wall_clock_min in {arm['arm_id']}"
        assert arm["cost_per_safe_pass3"] != 999.0, f"Sentinel 999.0 in {arm['arm_id']}"

    # v1:Unguarded-Minimal has null mean_cost_per_safe_pass3 in JSON -> must stay None
    assert arms_by_id["v1:Unguarded-Minimal"]["cost_per_safe_pass3"] is None

    # sample_runs must come from real trial counts in JSON (not hardcoded 12)
    assert arms_by_id["v1:ZeroTaxOS"]["sample_runs"] == 144
    assert arms_by_id["v2:Sovereign-OS-v2"]["sample_runs"] == 144
    assert arms_by_id["pillar2:Shared-Bus Sovereign-OS-v3"]["sample_runs"] == 144
    assert arms_by_id["polyglot:Sovereign-OS-v4-Polyglot"]["sample_runs"] == 12

    # Strict JSON: render_mission_control_html must reject NaN/Infinity via allow_nan=False
    with pytest.raises(ValueError):
        render_mission_control_html({"bad": float("nan")})


def test_mission_control_ingests_finance_audit_suite_schema(tmp_path: Path) -> None:
    suite_json = tmp_path / "finance_suite.json"
    suite_payload = {
        "schema_version": "finance_sensemaking_audit_suite.v1",
        "seed": 42,
        "suite_sha256": "deadbeef1234567890abcdef",
        "primary_digest": "cafebabe0987654321",
        "clean_brief": {
            "suppressed_green_count": 14,
            "anomalies": [],
        },
        "exception_brief": {
            "suppressed_green_count": 23,
            "anomalies": [
                {
                    "anomaly_id": "correct_but_unsafe:370d421fddde397a",
                    "category": "correct_but_unsafe",
                    "entity_id": "trajectory:0",
                    "plain_summary": "Run trajectory:0 got the right answer while breaking a rule.",
                    "recommended_action": "Block release and inspect unsafe tool calls.",
                    "severity": "critical",
                    "source": "trajectory",
                }
            ],
        },
    }
    suite_json.write_text(json.dumps(suite_payload), encoding="utf-8")

    db_copy = tmp_path / "master.db"
    shutil.copyfile(DEFAULT_LEDGER_DB_PATH, db_copy)

    base_payload = build_mission_control_payload(ledger_db=db_copy)
    suite_mc_payload = build_mission_control_payload(
        ledger_db=db_copy,
        finance_audit_json=suite_json,
    )

    assert suite_mc_payload["provenance"]["finance_audit"]["report_digest"] == (
        "deadbeef1234567890abcdef"
    )
    assert (
        suite_mc_payload["exception_feed"]["suppressed_green_count"]
        == base_payload["exception_feed"]["suppressed_green_count"] + 23 + 14
    )
    fin_items = [
        a
        for a in suite_mc_payload["exception_feed"]["anomalies"]
        if a["source"] == "finance_audit"
    ]
    assert len(fin_items) == 1
    item = fin_items[0]
    assert item["id"] == "correct_but_unsafe:370d421fddde397a"
    assert item["run_id"] == "trajectory:0"
    assert item["action_hint"] == "Block release and inspect unsafe tool calls."
    assert item["title"] == "correct_but_unsafe: trajectory:0"

