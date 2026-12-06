"""Tests for Pillar 2B Interactive Signal-Desk Telemetry Cockpit (`safe_hpo.cockpit_generator`)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from safe_hpo.cli import main as cli_main
from safe_hpo.cockpit_generator import (
    DEFAULT_ARTIFACT_PATHS,
    DEFAULT_LEDGER_DB_PATH,
    build_cockpit_payload,
    generate_cockpit_html,
    render_cockpit_html,
)


def _isolated_ledger_db(tmp_path: Path) -> Path:
    """Copy tracked master.db into tmp_path so tests never mutate repo SQLite journal mode."""
    db_copy = tmp_path / "isolated_master.db"
    if DEFAULT_LEDGER_DB_PATH.is_file():
        shutil.copyfile(DEFAULT_LEDGER_DB_PATH, db_copy)
    return db_copy


def _assert_zero_external_cdn(html: str) -> None:
    """Assert the cockpit HTML has zero external CDN script, link, or @import URLs."""
    assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", html, flags=re.IGNORECASE)


def test_cockpit_handles_missing_optional_artifacts_gracefully(tmp_path: Path) -> None:
    """Cockpit generator must degrade gracefully when optional JSON artifacts are absent."""
    missing_map = {
        "v1": tmp_path / "missing_v1.json",
        "v2": tmp_path / "missing_v2.json",
        "pillar1": tmp_path / "missing_p1.json",
        "pillar2": tmp_path / "missing_p2.json",
        "pillar3": tmp_path / "missing_p3.json",
    }
    payload = build_cockpit_payload(missing_map, ledger_db=tmp_path / "missing_master.db")
    for key in ("v1", "v2", "pillar1", "pillar2", "pillar3"):
        assert payload["provenance"][key]["present"] is False
        assert payload[key] is None

    html = render_cockpit_html(payload)
    _assert_zero_external_cdn(html)
    assert "Sovereign Agent OS v3 — Signal-Desk Telemetry Cockpit" in html
    assert "const DATA =" in html


def test_cockpit_ingests_real_artifacts_and_copies_byte_for_byte(tmp_path: Path) -> None:
    """Generate cockpit from real repo artifacts and verify zero-CDN, SHA-256 provenance, and byte-identical copy."""
    out_html = tmp_path / "cockpit_primary.html"
    copy_html = tmp_path / "nested" / "cockpit_copy.html"
    db_copy = _isolated_ledger_db(tmp_path)

    res = generate_cockpit_html(output_path=out_html, copy_to=copy_html, ledger_db=db_copy)
    assert out_html.is_file()
    assert copy_html.is_file()

    primary_bytes = out_html.read_bytes()
    copy_bytes = copy_html.read_bytes()
    assert primary_bytes == copy_bytes
    assert hashlib.sha256(primary_bytes).hexdigest() == res.html_sha256

    html = primary_bytes.decode("utf-8")
    _assert_zero_external_cdn(html)

    # All required interactive visual panels must be present
    for expected_id in (
        'id="pareto-chart"',
        'id="wf-pillar2-chart"',
        'id="crossover-chart"',
        'id="heatmap-chart"',
        'id="pillar1-table"',
        'id="pillar2-table"',
        'id="pillar3-summary-table"',
        'id="provenance-bar"',
    ):
        assert expected_id in html

    # Every existing default artifact's file SHA-256 and report_digest must be embedded
    for key, path in DEFAULT_ARTIFACT_PATHS.items():
        if path.is_file():
            assert res.ingested_artifacts[key]["present"] is True
            file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            assert file_sha in html
            report_digest = json.loads(path.read_text(encoding="utf-8")).get("report_digest")
            if report_digest:
                assert report_digest in html


def test_cockpit_deterministic_output_across_runs(tmp_path: Path) -> None:
    """Two consecutive generations from identical inputs must produce byte-identical HTML."""
    out1 = tmp_path / "c1.html"
    out2 = tmp_path / "c2.html"
    db_copy = _isolated_ledger_db(tmp_path)
    r1 = generate_cockpit_html(output_path=out1, ledger_db=db_copy)
    r2 = generate_cockpit_html(output_path=out2, ledger_db=db_copy)
    assert r1.html_sha256 == r2.html_sha256
    assert out1.read_bytes() == out2.read_bytes()


def test_cli_build_cockpit_subcommand(tmp_path: Path) -> None:
    out_html = tmp_path / "cli_cockpit.html"
    copy_html = tmp_path / "cli_cockpit_copy.html"
    db_copy = _isolated_ledger_db(tmp_path)
    rc = cli_main(
        [
            "build-cockpit",
            "--output",
            str(out_html),
            "--copy-to",
            str(copy_html),
            "--ledger-db",
            str(db_copy),
        ]
    )
    assert rc == 0
    assert out_html.is_file()
    assert copy_html.is_file()
    assert out_html.read_bytes() == copy_html.read_bytes()
    _assert_zero_external_cdn(out_html.read_text(encoding="utf-8"))
