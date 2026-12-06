"""Tests for Sovereign Agent OS v5 Cockpit v3 (Tabs 12-14) and `sovereign-os tui` CLI."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from safe_hpo.cockpit_generator import (
    DEFAULT_ARTIFACT_PATHS,
    DEFAULT_LEDGER_DB_PATH,
    build_cockpit_payload,
    generate_cockpit_html,
    render_cockpit_html,
)
from safe_hpo.sovereign_control_plane import main as control_plane_main


def _isolated_ledger_db(tmp_path: Path) -> Path:
    """Copy tracked master.db into tmp_path so tests never mutate repo SQLite journal mode."""
    db_copy = tmp_path / "isolated_master.db"
    if DEFAULT_LEDGER_DB_PATH.is_file():
        shutil.copyfile(DEFAULT_LEDGER_DB_PATH, db_copy)
    return db_copy


def _assert_zero_external_cdn(html: str) -> None:
    assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", html, flags=re.IGNORECASE)


def test_sovereign_os_tui_demo_non_interactive_json_and_transcript(
    tmp_path: Path, capsys
) -> None:
    export_path = tmp_path / "demo_transcript.json"
    rc = control_plane_main(
        [
            "tui",
            "--demo",
            "--non-interactive",
            "--no-ansi",
            "--width",
            "96",
            "--export-transcript",
            str(export_path),
            "--json",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["command"] == "tui"
    assert data["demo"] is True
    assert data["non_interactive"] is True
    assert data["hunk_count"] == 3
    assert data["checkpoint_count"] >= 3
    assert "\x1b[" not in data["frame"]
    assert "STATUS |" in data["frame"]
    assert "DIFF-REVIEW HUNK PANE" in data["frame"]
    assert export_path.is_file()

    saved = json.loads(export_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "sovereign_workbench_transcript.v1"
    assert saved["transcript_sha256"] == data["transcript_sha256"]
    assert saved["report_digest"] == saved["transcript_sha256"]


def test_cockpit_v3_ingests_pillars_1_2_3_and_preserves_legacy_contract(
    tmp_path: Path,
) -> None:
    # Generate a real workbench transcript into tmp_path so test is self-contained
    wb_json = tmp_path / "workbench_session_demo.json"
    rc = control_plane_main(
        [
            "tui",
            "--demo",
            "--non-interactive",
            "--export-transcript",
            str(wb_json),
            "--json",
        ]
    )
    assert rc == 0

    out_html = tmp_path / "cockpit_v3.html"
    copy_html = tmp_path / "copy" / "cockpit_v3.html"
    db_copy = _isolated_ledger_db(tmp_path)
    res = generate_cockpit_html(
        output_path=out_html,
        copy_to=copy_html,
        artifact_paths={"workbench_session": wb_json},
        ledger_db=db_copy,
    )
    assert out_html.is_file()
    assert copy_html.is_file()
    assert out_html.read_bytes() == copy_html.read_bytes()
    assert hashlib.sha256(out_html.read_bytes()).hexdigest() == res.html_sha256

    html = out_html.read_text(encoding="utf-8")
    _assert_zero_external_cdn(html)

    # Legacy compatibility string + all 15 legacy DOM IDs preserved
    assert "Sovereign Agent OS v3 — Signal-Desk Telemetry Cockpit" in html
    assert "Sovereign Agent OS v5 — Signal-Desk Telemetry Cockpit v3" in html
    for dom_id in (
        'id="pareto-chart"',
        'id="wf-pillar2-chart"',
        'id="crossover-chart"',
        'id="heatmap-chart"',
        'id="pillar1-table"',
        'id="pillar2-table"',
        'id="pillar3-summary-table"',
        'id="provenance-bar"',
        'id="two-level-table"',
        'id="polyglot-table"',
        'id="agentsec-table"',
        'id="ledger-receipts-table"',
        'id="champion-canary-diff-table"',
        'id="ledger-lang-filter"',
        'id="ledger-fc-filter"',
    ):
        assert dom_id in html, f"Missing legacy DOM ID: {dom_id}"

    # New Cockpit v3 Tabs 12, 13, 14 DOM IDs & interactive hooks
    for v3_marker in (
        'data-tab="workbench"',
        'data-tab="sandboxfleet"',
        'data-tab="codegraph"',
        'id="tab-workbench"',
        'id="wb-status-bar"',
        'id="wb-hunk-list"',
        'id="wb-checkpoint-scrubber"',
        'id="wb-checkpoint-diff"',
        'id="tab-sandboxfleet"',
        'id="sandbox-fleet-summary"',
        'id="sandbox-fleet-table"',
        'id="tab-codegraph"',
        'id="code-graph-summary"',
        'id="code-graph-table"',
        "wb-act-btn",
        "wb-ckpt-range",
        "sovereign_os_cockpit_payload.v3",
    ):
        assert v3_marker in html, f"Missing Cockpit v3 marker: {v3_marker}"

    # Real M1 (sandbox_fleet), M2 (code_graph), and M3 (workbench_session) digests embedded
    assert res.ingested_artifacts["workbench_session"]["present"] is True
    assert res.ingested_artifacts["sandbox_fleet"]["present"] is True
    assert res.ingested_artifacts["code_graph"]["present"] is True

    sf_data = json.loads(DEFAULT_ARTIFACT_PATHS["sandbox_fleet"].read_text(encoding="utf-8"))
    cg_data = json.loads(DEFAULT_ARTIFACT_PATHS["code_graph"].read_text(encoding="utf-8"))
    wb_data = json.loads(wb_json.read_text(encoding="utf-8"))

    assert sf_data["report_digest"] in html
    assert cg_data["report_digest"] in html
    assert cg_data["index_digest"] in html
    assert wb_data["transcript_sha256"] in html
    assert "Warm-Pool-Sovereign-Fleet" in html
    assert "CodeGraph-Budgeted-Slice" in html


def test_cockpit_v3_cli_flags_and_missing_v5_graceful_fallback(
    tmp_path: Path, capsys
) -> None:
    missing_payload = build_cockpit_payload(
        {
            "workbench_session": tmp_path / "missing_wb.json",
            "sandbox_fleet": tmp_path / "missing_sf.json",
            "code_graph": tmp_path / "missing_cg.json",
        },
        ledger_db=tmp_path / "missing_master.db",
    )
    assert missing_payload["schema_version"] == "sovereign_os_cockpit_payload.v3"
    assert missing_payload["workbench_session"] is None
    assert missing_payload["sandbox_fleet"] is None
    assert missing_payload["code_graph"] is None
    html = render_cockpit_html(missing_payload)
    _assert_zero_external_cdn(html)
    assert 'id="wb-hunk-list"' in html

    # Verify CLI `cockpit` subcommand accepts --workbench-json, --sandbox-fleet-json, --code-graph-json
    out_html = tmp_path / "cli_v3.html"
    copy_html = tmp_path / "cli_v3_copy.html"
    db_copy = _isolated_ledger_db(tmp_path)
    rc = control_plane_main(
        [
            "cockpit",
            "--db",
            str(db_copy),
            "--output",
            str(out_html),
            "--copy-to",
            str(copy_html),
            "--sandbox-fleet-json",
            str(DEFAULT_ARTIFACT_PATHS["sandbox_fleet"]),
            "--code-graph-json",
            str(DEFAULT_ARTIFACT_PATHS["code_graph"]),
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["command"] == "cockpit"
    assert cli_out["ingested_artifacts"]["sandbox_fleet"] is True
    assert cli_out["ingested_artifacts"]["code_graph"] is True
    assert out_html.read_bytes() == copy_html.read_bytes()
