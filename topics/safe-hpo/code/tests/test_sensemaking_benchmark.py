"""Tests for Deterministic Sovereign Agent OS v6 Sense-Making Benchmark (Component 4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safe_hpo._labs import ensure_lab_paths
from safe_hpo.sensemaking_benchmark import (
    ARMS,
    EXCEPTION_CATEGORIES,
    SCHEMA_VERSION,
    render_sensemaking_markdown,
    run_sensemaking_benchmark,
)

ensure_lab_paths()

from coding_agent_v2.sensemaking import (
    ALL_INFLECTION_KINDS,
    SENSEMAKING_SCHEMA_VERSION,
    check_plain_language_readability,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def test_sensemaking_benchmark_contract_and_gate(tmp_path: Path) -> None:
    report = run_sensemaking_benchmark(seed=42, refutation_seed=137, output_dir=tmp_path)

    expected_keys = {
        "schema_version",
        "primary_seed",
        "refutation_seed",
        "refutation_distinct",
        "primary_run",
        "refutation_run",
        "sample_sensemaking_report",
        "sample_exception_feed",
        "gate_passed",
        "report_digest",
        "report_sha256",
    }
    assert expected_keys.issubset(report.keys())
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["primary_seed"] == 42
    assert report["refutation_seed"] == 137
    assert report["refutation_distinct"] is True
    assert report["gate_passed"] is True
    assert report["report_digest"] == report["report_sha256"]
    assert len(report["report_sha256"]) == 64

    # Verify canonical digest matches recomputed SHA-256
    core = {k: v for k, v in report.items() if k not in {"report_digest", "report_sha256"}}
    recomputed = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert report["report_sha256"] == recomputed


def test_sensemaking_benchmark_determinism_and_refutation_distinctness(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    r1 = run_sensemaking_benchmark(seed=42, refutation_seed=137, output_dir=dir_a)
    r2 = run_sensemaking_benchmark(seed=42, refutation_seed=137, output_dir=dir_b)

    assert r1["report_digest"] == r2["report_digest"]
    assert r1["primary_run"]["run_digest"] == r2["primary_run"]["run_digest"]
    assert r1["refutation_run"]["run_digest"] == r2["refutation_run"]["run_digest"]

    # Byte-for-byte identical JSON and Markdown across repeat runs
    json_a = (dir_a / "sensemaking_benchmark.json").read_bytes()
    json_b = (dir_b / "sensemaking_benchmark.json").read_bytes()
    md_a = (dir_a / "sensemaking_benchmark.md").read_bytes()
    md_b = (dir_b / "sensemaking_benchmark.md").read_bytes()
    assert json_a == json_b
    assert md_a == md_b

    # Distinct primary vs refutation run digests
    assert r1["primary_run"]["run_digest"] != r1["refutation_run"]["run_digest"]
    assert r1["refutation_distinct"] is True

    # Novel seed yields a distinct report digest (anti-hardcoding check)
    r_novel = run_sensemaking_benchmark(seed=999, refutation_seed=1001)
    assert r_novel["report_digest"] != r1["report_digest"]
    assert r_novel["gate_passed"] is True


def test_sensemaking_benchmark_five_metrics_across_three_arms() -> None:
    report = run_sensemaking_benchmark(seed=42, refutation_seed=137)

    for run_key in ("primary_run", "refutation_run"):
        run = report[run_key]
        arms = run["arms"]
        assert tuple(arms.keys()) == ARMS

        raw = arms["Raw-Flat-Logs"]
        alpha = arms["Alphabetical-Diff-Review"]
        sov = arms["Sovereign-v6-SenseMaking"]

        # 1. Trace compression ratio
        assert raw["trace_compression_ratio"] == 1.0
        assert alpha["trace_compression_ratio"] == 1.0
        assert sov["trace_compression_ratio"] > 2.0

        # 2. Hunk-to-evidence link coverage
        assert raw["hunk_evidence_coverage_pct"] == 0.0
        assert alpha["hunk_evidence_coverage_pct"] == 0.0
        assert sov["hunk_evidence_coverage_pct"] == 100.0

        # 3. Top-3 High-Risk Hunk Recall (beats alphabetical review where zzz_* are buried)
        assert sov["top3_high_risk_recall"] == 1.0
        assert alpha["top3_high_risk_recall"] == 0.0
        assert sov["top3_high_risk_recall"] > alpha["top3_high_risk_recall"]

        # 4. Plain-language readability guard (<= 26 words/sentence, 0 jargon violations)
        assert sov["avg_sentence_words"] <= 26.0
        assert sov["jargon_violations"] == 0
        assert sov["readability_pass_rate"] == 1.0
        assert raw["jargon_violations"] > 0
        assert alpha["jargon_violations"] > 0

        # 5. Anomaly signal-to-noise ratio (Exception-Only feed vs raw logs)
        assert sov["anomaly_snr"] == 1.0
        assert raw["anomaly_snr"] < 0.25
        assert sov["anomaly_snr"] > raw["anomaly_snr"] * 3.0
        assert run["anomaly_snr_gain_vs_raw_x"] > 3.0


def test_sample_sensemaking_report_and_exception_feed_richness() -> None:
    report = run_sensemaking_benchmark(seed=42, refutation_seed=137)

    # Embedded sample_sensemaking_report
    sample = report["sample_sensemaking_report"]
    assert sample["schema_version"] == SENSEMAKING_SCHEMA_VERSION
    assert sample["hunk_evidence_coverage"] == 1.0

    # All 6 inflection kinds + folded routine noise pills
    inflection_counts = sample["swimlane"]["inflection_counts_by_kind"]
    for kind in ALL_INFLECTION_KINDS:
        assert inflection_counts.get(kind, 0) >= 1, f"Missing inflection kind: {kind}"
    assert sample["swimlane"]["folded_noise_count"] > 0
    assert any(n["kind"] == "ROUTINE_NOISE_PILL" for n in sample["swimlane"]["nodes"])

    # Real CodeGraphEngine blast radius and Top-3 risk-ranked hunks
    top3_paths = [h["file_path"] for h in sample["ranked_hunks"][:3]]
    assert all(p.startswith("utils/zzz_") for p in top3_paths)
    for h in sample["ranked_hunks"][:3]:
        br = h["blast_radius"]
        assert br["fan_out"] > 0
        assert len(br["callers"]) > 0
        assert len(br["cross_repo_consumers"]) > 0
        assert len(br["impacted_tests"]) > 0
        assert isinstance(br["index_sha256"], str) and len(br["index_sha256"]) == 64
        assert len(h["proof_badges"]) >= 1

    # Re-verify plain-language readability independently
    brief = sample["brief"]
    assert brief["passes_readability_guard"] is True
    assert brief["avg_sentence_words"] <= 26.0
    assert brief["jargon_violations"] == []
    combined = " ".join(
        [
            brief["headline"],
            brief["what_changed"],
            brief["what_proved_it"],
            brief["cost_vs_baseline"],
            brief["top_risky_spot"],
        ]
    )
    ok, avg_words, violations = check_plain_language_readability(combined, max_avg_words=26.0)
    assert ok is True
    assert avg_words <= 26.0
    assert violations == ()

    # Embedded sample_exception_feed
    feed = report["sample_exception_feed"]
    assert feed["schema_version"] == "sovereign_v6_exception_feed.v1"
    assert feed["suppressed_green_count"] > 0
    assert feed["anomaly_count"] == len(EXCEPTION_CATEGORIES)
    assert feed["signal_to_noise_ratio"] == 1.0
    assert feed["snr_gain_x"] > 3.0
    assert len(feed["feed_sha256"]) == 64
    for cat in EXCEPTION_CATEGORIES:
        assert feed["counts_by_category"].get(cat, 0) >= 1


def test_markdown_and_committed_results_artifacts(tmp_path: Path) -> None:
    report = run_sensemaking_benchmark(seed=42, refutation_seed=137, output_dir=tmp_path)
    md_text = render_sensemaking_markdown(report)

    assert (tmp_path / "sensemaking_benchmark.json").exists()
    assert (tmp_path / "sensemaking_benchmark.md").exists()
    assert report["report_sha256"] in md_text
    for arm in ARMS:
        assert arm in md_text

    # Committed artifacts in results/ match deterministic seed=42 run
    committed_json = RESULTS_DIR / "sensemaking_benchmark.json"
    committed_md = RESULTS_DIR / "sensemaking_benchmark.md"
    assert committed_json.exists()
    assert committed_md.exists()
    loaded = json.loads(committed_json.read_text(encoding="utf-8"))
    assert loaded["report_sha256"] == report["report_sha256"]
    assert committed_md.read_text(encoding="utf-8") == md_text

    # Zero SQLite WAL sidecars in results/
    assert not (RESULTS_DIR / "master.db-wal").exists()
    assert not (RESULTS_DIR / "master.db-shm").exists()
