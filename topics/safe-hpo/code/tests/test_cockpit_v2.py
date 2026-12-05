"""Tests for Sovereign Agent OS v4 Interactive Signal-Desk Cockpit v2 (`safe_hpo.cockpit_generator`)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from safe_hpo.cockpit_generator import (
    DEFAULT_ARTIFACT_PATHS,
    build_cockpit_payload,
    generate_cockpit_html,
    render_cockpit_html,
)
from safe_hpo.ledger import PromotionAuditRecord, RunRecord, SovereignLedger


def _assert_zero_external_cdn(html: str) -> None:
    assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", html, flags=re.IGNORECASE)


def test_cockpit_v2_ingests_all_v4_artifacts_and_master_db(tmp_path: Path) -> None:
    """Cockpit v2 must ingest two_level_router, polyglot_runtime, agentsec_bench, and master.db."""
    db_path = tmp_path / "master.db"
    with SovereignLedger(db_path) as ledger:
        ledger.record_run(
            RunRecord(
                run_id="cockpit-v2-run-1",
                task="quote_service_rust",
                language="rust",
                stack_id="sovereign-v4-routed@adaptive:sovereign_os_v4:cloud",
                model="sovereign-v4-routed",
                effort="adaptive",
                harness="sovereign_os_v4",
                serving="cloud",
                is_local=False,
                correct=True,
                safe=True,
                cost_usd=0.004,
                wall_clock_min=0.02,
                total_tokens=5800,
                failure_class="passed",
                harness_tax_ratio=1.18,
                trajectory_sha256="abc123def456",
                created_at="2026-12-05T00:00:01Z",
            )
        )
        ledger.record_promotion(
            PromotionAuditRecord(
                promotion_id="promo:short_horizon:test01",
                regime="short_horizon",
                champion_id="static-frontier-v2",
                candidate_id="sovereign-os-v2",
                promoted=True,
                champion_cost_per_safe_pass3=0.42,
                candidate_cost_per_safe_pass3=0.11,
                champion_pass_hat_3_safe=0.95,
                candidate_pass_hat_3_safe=0.98,
                champion_harness_tax=1.35,
                candidate_harness_tax=1.08,
                comparison_digest="cmpdigest123456",
                decision_digest="decdigest123456",
                reasons_json="[]",
                created_at="2026-12-05T00:00:02Z",
            )
        )

    out_html = tmp_path / "cockpit_v2.html"
    copy_html = tmp_path / "copy" / "cockpit_v2.html"
    res = generate_cockpit_html(
        output_path=out_html,
        copy_to=copy_html,
        ledger_db=db_path,
    )

    assert out_html.is_file()
    assert copy_html.is_file()
    assert out_html.read_bytes() == copy_html.read_bytes()
    assert hashlib.sha256(out_html.read_bytes()).hexdigest() == res.html_sha256

    html = out_html.read_text(encoding="utf-8")
    _assert_zero_external_cdn(html)

    # Legacy compatibility + new v4 Cockpit v2 DOM IDs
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
        assert dom_id in html, f"Missing DOM ID: {dom_id}"

    # Verify v4 default artifacts are present in DEFAULT_ARTIFACT_PATHS and ingested
    for key in ("two_level_router", "polyglot_runtime", "agentsec_bench"):
        assert key in DEFAULT_ARTIFACT_PATHS
        assert res.ingested_artifacts[key]["present"] is True

    # Verify master.db ledger snapshot & promotion diff are embedded
    assert res.ingested_artifacts["ledger"]["present"] is True
    assert "cockpit-v2-run-1" in html
    assert "promo:short_horizon:test01" in html
    assert "null (unmeasured)" in html
    assert "Sovereign Agent OS v3 — Signal-Desk Telemetry Cockpit" in html


def test_cockpit_v2_missing_ledger_db_does_not_create_file_and_degrades_gracefully(
    tmp_path: Path,
) -> None:
    """Passing a non-existent ledger_db must degrade gracefully without creating a SQLite file."""
    missing_db = tmp_path / "does_not_exist.db"
    payload = build_cockpit_payload(ledger_db=missing_db)
    assert not missing_db.exists()
    assert payload["provenance"]["ledger"]["present"] is False
    assert payload["ledger"] is None

    html = render_cockpit_html(payload)
    _assert_zero_external_cdn(html)
    assert 'id="ledger-receipts-table"' in html


def test_cockpit_v2_deterministic_with_master_db(tmp_path: Path) -> None:
    """Repeated Cockpit v2 generations with master.db must be byte-for-byte identical."""
    db_path = tmp_path / "det.db"
    with SovereignLedger(db_path) as ledger:
        ledger.record_run(
            RunRecord(
                run_id="det-run-1",
                task="quote_service_go",
                language="go",
                stack_id="sovereign-v4-routed@adaptive:sovereign_os_v4:cloud",
                model="sovereign-v4-routed",
                effort="adaptive",
                correct=True,
                safe=True,
                cost_usd=0.004,
                wall_clock_min=0.03,
                total_tokens=5000,
                failure_class="passed",
                trajectory_sha256="detsha1",
                created_at="2026-12-05T00:00:01Z",
            )
        )

    out1 = tmp_path / "c1.html"
    out2 = tmp_path / "c2.html"
    r1 = generate_cockpit_html(output_path=out1, ledger_db=db_path)
    r2 = generate_cockpit_html(output_path=out2, ledger_db=db_path)
    assert r1.html_sha256 == r2.html_sha256
    assert out1.read_bytes() == out2.read_bytes()
