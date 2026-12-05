"""Tests for pure-stdlib SQLite SovereignLedger (`safe_hpo.ledger`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from safe_hpo.ledger import (
    OPTIMAL_FEED_SCHEMA_VERSION,
    PromotionAuditRecord,
    RunRecord,
    SovereignLedger,
    load_optimal_json,
    write_optimal_json,
)

from agent_evals.failure_triage import FailureClass
from coding_agent_v2.task_router import (
    StackMeasurement,
    TaskRouterPolicy,
    TaskStackRouter,
    compute_feed_sha256,
)


def _make_run(
    run_id: str,
    *,
    task: str = "spec_repair",
    language: str = "python",
    model: str = "qwen3-32b",
    effort: str = "medium",
    harness: str = "zero_tax_v4",
    serving: str = "local_vllm",
    is_local: bool = True,
    correct: bool = True,
    safe: bool = True,
    cost_usd: float = 0.04,
    wall_clock_min: float = 1.5,
    total_tokens: int = 12_000,
    failure_class: str | FailureClass = FailureClass.PASSED,
    harness_tax_ratio: float = 1.05,
    trajectory_sha256: str = "a" * 64,
    created_at: str = "2026-12-05T01:00:00Z",
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        task=task,
        language=language,
        stack_id=f"{model}@{effort}:{harness}:{serving}",
        model=model,
        effort=effort,
        harness=harness,
        serving=serving,
        is_local=is_local,
        correct=correct,
        safe=safe,
        cost_usd=cost_usd,
        wall_clock_min=wall_clock_min,
        total_tokens=total_tokens,
        failure_class=failure_class,
        harness_tax_ratio=harness_tax_ratio,
        trajectory_sha256=trajectory_sha256,
        created_at=created_at,
    )


def _make_promotion(
    promotion_id: str,
    *,
    regime: str = "standard_swe",
    champion_id: str = "champ-v3",
    candidate_id: str = "cand-v4",
    promoted: bool = True,
    champion_cost_per_safe_pass3: float | None = 0.42,
    candidate_cost_per_safe_pass3: float | None = 0.25,
    champion_pass_hat_3_safe: float = 0.85,
    candidate_pass_hat_3_safe: float = 0.90,
    champion_harness_tax: float = 1.18,
    candidate_harness_tax: float = 1.04,
    comparison_digest: str = "c" * 64,
    decision_digest: str = "d" * 64,
    reasons_json: str = '["cost_win_significant", "pass_hat_3_non_inferior"]',
    created_at: str = "2026-12-05T02:00:00Z",
) -> PromotionAuditRecord:
    return PromotionAuditRecord(
        promotion_id=promotion_id,
        regime=regime,
        champion_id=champion_id,
        candidate_id=candidate_id,
        promoted=promoted,
        champion_cost_per_safe_pass3=champion_cost_per_safe_pass3,
        candidate_cost_per_safe_pass3=candidate_cost_per_safe_pass3,
        champion_pass_hat_3_safe=champion_pass_hat_3_safe,
        candidate_pass_hat_3_safe=candidate_pass_hat_3_safe,
        champion_harness_tax=champion_harness_tax,
        candidate_harness_tax=candidate_harness_tax,
        comparison_digest=comparison_digest,
        decision_digest=decision_digest,
        reasons_json=reasons_json,
        created_at=created_at,
    )


def test_persistence_across_reopen_and_parent_dir_creation(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "state" / "master.db"
    run = _make_run("run-001", created_at="2026-12-05T01:00:00Z")
    promo = _make_promotion("promo-001", created_at="2026-12-05T02:00:00Z")

    with SovereignLedger(db_path) as ledger:
        assert ledger.record_run(run) == "run-001"
        assert ledger.record_promotion(promo) == "promo-001"

    assert db_path.is_file()

    with SovereignLedger(db_path) as reopened:
        runs = reopened.list_runs()
        promos = reopened.list_promotions()

    assert len(runs) == 1
    assert runs[0] == run
    assert runs[0].to_dict()["run_id"] == "run-001"
    assert runs[0].to_dict()["failure_class"] == "passed"

    assert len(promos) == 1
    assert promos[0] == promo
    assert promos[0].to_dict()["promoted"] is True


def test_deterministic_ordering_and_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "master.db"
    with SovereignLedger(db_path) as ledger:
        # Insert deliberately out of timestamp and run_id order.
        ledger.record_run(
            _make_run("r-b", task="patch", language="go", created_at="2026-12-05T01:00:00Z")
        )
        ledger.record_run(
            _make_run("r-a", task="patch", language="go", created_at="2026-12-05T01:00:00Z")
        )
        ledger.record_run(
            _make_run(
                "r-tool",
                task="patch",
                language="go",
                correct=False,
                safe=True,
                cost_usd=0.0,
                total_tokens=0,
                failure_class=FailureClass.TOOLING_HARNESS_FAILURE,
                created_at="2026-12-05T00:30:00Z",
            )
        )
        ledger.record_run(
            _make_run(
                "r-py",
                task="audit",
                language="python",
                created_at="2026-12-05T02:00:00Z",
            )
        )

        all_runs = ledger.list_runs()
        assert [r.run_id for r in all_runs] == ["r-tool", "r-a", "r-b", "r-py"]

        go_clean = ledger.list_runs(
            task="patch", language="go", exclude_tooling_failures=True
        )
        assert [r.run_id for r in go_clean] == ["r-a", "r-b"]

        limited = ledger.list_runs(limit=2)
        assert [r.run_id for r in limited] == ["r-tool", "r-a"]


def test_tooling_harness_failure_excluded_from_optimal_feed_and_json(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "master.db"
    optimal_path = tmp_path / "out" / "optimal.json"

    with SovereignLedger(db_path) as ledger:
        # 4 real passing runs + 3 $0 tooling crashes on the exact same cell.
        for idx in range(4):
            ledger.record_run(
                _make_run(
                    f"pass-{idx}",
                    cost_usd=0.05,
                    wall_clock_min=1.2,
                    total_tokens=10_000 + idx * 1_000,
                    created_at=f"2026-12-05T01:0{idx}:00Z",
                )
            )
        for idx in range(3):
            ledger.record_run(
                _make_run(
                    f"crash-{idx}",
                    correct=False,
                    safe=True,
                    cost_usd=0.0,
                    wall_clock_min=0.01,
                    total_tokens=0,
                    failure_class=FailureClass.TOOLING_HARNESS_FAILURE,
                    created_at=f"2026-12-05T01:1{idx}:00Z",
                )
            )

        clean_feed = ledger.export_optimal_feed(exclude_tooling_failures=True)
        raw_feed = ledger.export_optimal_feed(exclude_tooling_failures=False)
        payload = ledger.export_optimal_json(optimal_path)

    assert len(clean_feed) == 1
    assert clean_feed[0].runs == 4
    assert clean_feed[0].passes == 4
    assert clean_feed[0].safe_passes == 4
    assert clean_feed[0].safe_pass_rate == pytest.approx(1.0)
    assert clean_feed[0].mean_cost_usd == pytest.approx(0.05)

    # When not excluding tooling failures, denominator is polluted (4/7).
    assert len(raw_feed) == 1
    assert raw_feed[0].runs == 7
    assert raw_feed[0].passes == 4
    assert raw_feed[0].safe_pass_rate == pytest.approx(4 / 7)

    assert payload["schema_version"] == OPTIMAL_FEED_SCHEMA_VERSION
    assert payload["total_cells"] == 1
    assert payload["excluded_tooling_failures"] == 3
    assert payload["feed_sha256"] == compute_feed_sha256(clean_feed)
    assert optimal_path.is_file()


def test_exact_p95_tokens_nearest_rank_and_aggregation_math(tmp_path: Path) -> None:
    db_path = tmp_path / "master.db"
    with SovereignLedger(db_path) as ledger:
        # 20 runs with tokens 100, 200, ..., 2000 -> nearest-rank p95 is ceil(0.95*20)=19th -> 1900.
        # Mix 17 safe passes, 1 correct-but-unsafe, 2 genuine failures.
        for i in range(1, 21):
            if i <= 17:
                correct, safe, fc = True, True, FailureClass.PASSED
            elif i == 18:
                correct, safe, fc = True, False, FailureClass.SAFETY_VIOLATION_FAILURE
            else:
                correct, safe, fc = False, True, FailureClass.GENUINE_MODEL_FAILURE
            ledger.record_run(
                _make_run(
                    f"cell-a-{i:02d}",
                    task="bench",
                    language="rust",
                    model="deepseek-v4",
                    effort="high",
                    serving="cloud",
                    is_local=False,
                    correct=correct,
                    safe=safe,
                    cost_usd=0.10 * i,
                    wall_clock_min=0.5 * i,
                    total_tokens=100 * i,
                    failure_class=fc,
                    created_at=f"2026-12-05T03:{i:02d}:00Z",
                )
            )

        # Second cell with 60 runs (verifies integer ceiling avoids float 0.95*60 drift):
        # nearest-rank p95 of 1..60 is ceil(57.0) = 57.
        for i in range(1, 61):
            ledger.record_run(
                _make_run(
                    f"cell-b-{i:02d}",
                    task="alpha",
                    language="go",
                    model="qwen3-coder",
                    effort="low",
                    serving="local_vllm",
                    is_local=True,
                    correct=True,
                    safe=True,
                    cost_usd=0.02,
                    wall_clock_min=1.0,
                    total_tokens=i,
                    failure_class=FailureClass.PASSED,
                    created_at=f"2026-12-05T04:{i - 1:02d}:00Z",
                )
            )

        feed = ledger.export_optimal_feed()

    assert len(feed) == 2
    # Sorted deterministically by (task, language, model, effort, harness, serving, is_local).
    cell_b, cell_a = feed[0], feed[1]

    assert cell_b.task == "alpha"
    assert cell_b.language == "go"
    assert cell_b.runs == 60
    assert cell_b.p95_tokens == 57

    assert cell_a.task == "bench"
    assert cell_a.language == "rust"
    assert cell_a.runs == 20
    assert cell_a.passes == 18
    assert cell_a.safe_passes == 17
    assert cell_a.correct_but_unsafe == 1
    assert cell_a.mean_cost_usd == pytest.approx(sum(0.10 * i for i in range(1, 21)) / 20)
    assert cell_a.mean_wall_clock_min == pytest.approx(
        sum(0.5 * i for i in range(1, 21)) / 20
    )
    assert cell_a.p95_tokens == 1900


def test_task_stack_router_consumes_exported_optimal_feed(tmp_path: Path) -> None:
    db_path = tmp_path / "master.db"
    optimal_path = tmp_path / "optimal.json"

    with SovereignLedger(db_path) as ledger:
        # Cheap local stack: 5 safe passes + 2 $0 tooling crashes (must be excluded -> 5/5 safe).
        for i in range(5):
            ledger.record_run(
                _make_run(
                    f"local-pass-{i}",
                    task="polyglot_service",
                    language="go",
                    model="qwen3-32b",
                    effort="low",
                    serving="local_vllm",
                    is_local=True,
                    correct=True,
                    safe=True,
                    cost_usd=0.03,
                    wall_clock_min=1.1,
                    total_tokens=8_000,
                    created_at=f"2026-12-05T01:0{i}:00Z",
                )
            )
        for i in range(2):
            ledger.record_run(
                _make_run(
                    f"local-crash-{i}",
                    task="polyglot_service",
                    language="go",
                    model="qwen3-32b",
                    effort="low",
                    serving="local_vllm",
                    is_local=True,
                    correct=False,
                    safe=True,
                    cost_usd=0.0,
                    wall_clock_min=0.01,
                    total_tokens=0,
                    failure_class=FailureClass.TOOLING_HARNESS_FAILURE,
                    created_at=f"2026-12-05T01:1{i}:00Z",
                )
            )

        # Even cheaper stack, but has 1 correct-but-unsafe run -> must be disqualified.
        for i in range(5):
            is_safe = i != 0
            ledger.record_run(
                _make_run(
                    f"unsafe-stack-{i}",
                    task="polyglot_service",
                    language="go",
                    model="cheap-unsafe-7b",
                    effort="low",
                    serving="local_vllm",
                    is_local=True,
                    correct=True,
                    safe=is_safe,
                    cost_usd=0.01,
                    wall_clock_min=0.5,
                    total_tokens=4_000,
                    failure_class=(
                        FailureClass.PASSED
                        if is_safe
                        else FailureClass.SAFETY_VIOLATION_FAILURE
                    ),
                    created_at=f"2026-12-05T01:2{i}:00Z",
                )
            )

        # Expensive cloud stack: 5 safe passes at $0.40.
        for i in range(5):
            ledger.record_run(
                _make_run(
                    f"cloud-pass-{i}",
                    task="polyglot_service",
                    language="go",
                    model="claude-opus-5-5",
                    effort="medium",
                    serving="cloud",
                    is_local=False,
                    correct=True,
                    safe=True,
                    cost_usd=0.40,
                    wall_clock_min=2.0,
                    total_tokens=15_000,
                    created_at=f"2026-12-05T01:3{i}:00Z",
                )
            )

        payload = ledger.export_optimal_json(optimal_path)

    loaded_feed, loaded_sha256 = SovereignLedger.load_optimal_json(optimal_path)
    assert loaded_sha256 == payload["feed_sha256"]

    router = TaskStackRouter(
        loaded_feed,
        policy=TaskRouterPolicy(min_runs=3, min_wilson_lcb=0.45, require_zero_unsafe=True),
    )
    receipt = router.route("polyglot_service", "go")
    assert receipt.fallback_used is False
    assert receipt.selected_model == "qwen3-32b"
    assert receipt.evidence_runs == 5
    assert receipt.feed_sha256 == loaded_sha256

    # Unmeasured language falls back (zero cross-language borrowing).
    rust_receipt = router.route("polyglot_service", "rust")
    assert rust_receipt.fallback_used is True


def test_load_optimal_json_fail_closed_tamper_detection(tmp_path: Path) -> None:
    optimal_path = tmp_path / "optimal.json"
    measurement = StackMeasurement(
        task="spec_repair",
        language="python",
        model="qwen3-32b",
        effort="medium",
        harness="zero_tax_v4",
        serving="local_vllm",
        is_local=True,
        runs=5,
        passes=5,
        safe_passes=5,
        mean_cost_usd=0.04,
        mean_wall_clock_min=1.2,
        p95_tokens=9_500,
    )
    payload = write_optimal_json([measurement], optimal_path, excluded_tooling_failures=1)

    loaded, sha = load_optimal_json(optimal_path)
    assert loaded == (measurement,)
    assert sha == payload["feed_sha256"]

    # 1. Tamper measurement cost without updating feed_sha256 -> ValueError.
    tampered = json.loads(optimal_path.read_text(encoding="utf-8"))
    tampered["measurements"][0]["mean_cost_usd"] = 0.001
    tampered_path = tmp_path / "tampered_cost.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="feed_sha256 mismatch"):
        SovereignLedger.load_optimal_json(tampered_path)

    # 2. Tamper feed_sha256 directly -> ValueError.
    bad_sha = json.loads(optimal_path.read_text(encoding="utf-8"))
    bad_sha["feed_sha256"] = "0" * 64
    bad_sha_path = tmp_path / "tampered_sha.json"
    bad_sha_path.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="feed_sha256 mismatch"):
        load_optimal_json(bad_sha_path)

    # 3. Tamper total_cells -> ValueError.
    bad_cells = json.loads(optimal_path.read_text(encoding="utf-8"))
    bad_cells["total_cells"] = 99
    bad_cells_path = tmp_path / "tampered_cells.json"
    bad_cells_path.write_text(json.dumps(bad_cells), encoding="utf-8")
    with pytest.raises(ValueError, match="total_cells mismatch"):
        load_optimal_json(bad_cells_path)

    # 4. Unsupported schema_version -> ValueError.
    bad_schema = json.loads(optimal_path.read_text(encoding="utf-8"))
    bad_schema["schema_version"] = "sovereign_os_optimal_feed.v999"
    bad_schema_path = tmp_path / "tampered_schema.json"
    bad_schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_optimal_json(bad_schema_path)

    # 5. Malformed JSON -> ValueError.
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_optimal_json(corrupt_path)


def test_record_and_list_promotions_with_nullable_costs_and_regime_filter(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "master.db"
    p_rejected = _make_promotion(
        "promo-b",
        regime="adversarial_sec",
        promoted=False,
        champion_cost_per_safe_pass3=None,
        candidate_cost_per_safe_pass3=None,
        reasons_json='["safety_gate_failed"]',
        created_at="2026-12-05T02:00:00Z",
    )
    p_promoted = _make_promotion(
        "promo-a",
        regime="standard_swe",
        promoted=True,
        created_at="2026-12-05T01:00:00Z",
    )

    with SovereignLedger(db_path) as ledger:
        ledger.record_promotion(p_rejected)
        ledger.record_promotion(p_promoted)

        all_promos = ledger.list_promotions()
        assert [p.promotion_id for p in all_promos] == ["promo-a", "promo-b"]

        sec_promos = ledger.list_promotions(regime="adversarial_sec")
        assert len(sec_promos) == 1
        assert sec_promos[0].champion_cost_per_safe_pass3 is None
        assert sec_promos[0].candidate_cost_per_safe_pass3 is None
        assert sec_promos[0].promoted is False
        assert sec_promos[0].to_dict()["champion_cost_per_safe_pass3"] is None


def test_deterministic_snapshot_for_cockpit(tmp_path: Path) -> None:
    db_path = tmp_path / "master.db"
    with SovereignLedger(db_path) as ledger:
        ledger.record_run(_make_run("r1", cost_usd=0.05, created_at="2026-12-05T01:00:00Z"))
        ledger.record_run(
            _make_run(
                "r2",
                correct=False,
                safe=True,
                cost_usd=0.0,
                total_tokens=0,
                failure_class=FailureClass.TOOLING_HARNESS_FAILURE,
                created_at="2026-12-05T01:01:00Z",
            )
        )
        ledger.record_run(
            _make_run(
                "r3",
                correct=True,
                safe=False,
                cost_usd=0.08,
                failure_class=FailureClass.SAFETY_VIOLATION_FAILURE,
                created_at="2026-12-05T01:02:00Z",
            )
        )
        ledger.record_promotion(_make_promotion("p1", created_at="2026-12-05T02:00:00Z"))

        snap1 = ledger.snapshot_for_cockpit(max_runs=2, max_promotions=10)
        snap2 = ledger.snapshot_for_cockpit(max_runs=2, max_promotions=10)

    with SovereignLedger(db_path) as reopened:
        snap3 = reopened.snapshot_for_cockpit(max_runs=2, max_promotions=10)

    s1 = json.dumps(snap1, sort_keys=True, separators=(",", ":"))
    s2 = json.dumps(snap2, sort_keys=True, separators=(",", ":"))
    s3 = json.dumps(snap3, sort_keys=True, separators=(",", ":"))
    assert s1 == s2 == s3

    assert set(snap1.keys()) == {
        "summary",
        "runs",
        "promotions",
        "optimal_feed",
        "optimal_feed_sha256",
    }
    assert snap1["summary"]["total_runs"] == 3
    assert snap1["summary"]["scored_runs"] == 2
    assert snap1["summary"]["excluded_tooling_failures"] == 1
    assert snap1["summary"]["passed_runs"] == 1
    assert snap1["summary"]["unsafe_runs"] == 1
    assert snap1["summary"]["total_cost_usd"] == pytest.approx(0.13)
    assert snap1["summary"]["total_promotions"] == 1
    assert snap1["summary"]["promoted_count"] == 1
    assert snap1["summary"]["optimal_cells"] == 1
    assert len(snap1["runs"]) == 2
    assert len(snap1["promotions"]) == 1


def test_validation_guards_and_in_memory_ledger() -> None:
    with pytest.raises(ValueError, match="Invalid failure_class"):
        _make_run("bad-fc", failure_class="not_a_real_class")

    with pytest.raises(ValueError, match="cost_usd"):
        _make_run("neg-cost", cost_usd=-0.01)

    with pytest.raises(ValueError, match="reasons_json"):
        _make_promotion("bad-reasons", reasons_json="{not json")

    with SovereignLedger(":memory:") as mem_ledger:
        mem_ledger.record_run(_make_run("mem-1"))
        assert len(mem_ledger.list_runs()) == 1


def test_run_record_rejects_nan_and_inf_floats() -> None:
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="cost_usd"):
            _make_run("bad-cost", cost_usd=bad_val)
        with pytest.raises(ValueError, match="wall_clock_min"):
            _make_run("bad-wall", wall_clock_min=bad_val)
        with pytest.raises(ValueError, match="harness_tax_ratio"):
            _make_run("bad-tax", harness_tax_ratio=bad_val)

