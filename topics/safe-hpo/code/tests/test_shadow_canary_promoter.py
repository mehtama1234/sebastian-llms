"""Tests for Component C2: Safe-HPO Shadow-Canary Promoter & 4-Way Deterministic Benchmark."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from safe_hpo import (
    ALL_OPERATIONAL_REGIMES,
    ALL_V2_ARCHITECTURES,
    DrillCheckResult,
    HarnessCompiler,
    HeldOutLeakageError,
    LocalCanaryPromotionGate,
    LocalShadowCanaryReplayer,
    ShadowCanaryPromoter,
    default_v2_bundles,
    generate_regime_trajectories,
    main,
    main_v2_benchmark,
    naive_router_bundle,
    render_sovereign_os_v2_markdown,
    run_sovereign_os_v2_benchmark,
    sovereign_os_v2_bundle,
    static_frontier_bundle,
    unguarded_minimal_config,
    write_sovereign_os_v2_artifacts,
)
from agent_evals import evaluate_judge_calibration  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
PROMOTER_SRC = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "safe_hpo"
    / "shadow_canary_promoter.py"
)
HARNESS_SURVEY_FINANCE_DIR = Path(
    "/home/antigravity/mehtama1234/harnessresearchsurvey/benchmarks/finance_harness"
)


def test_shadow_canary_promoter_has_no_hard_import_of_harnessresearchsurvey() -> None:
    """Keep sebastian-llms standalone-runnable without importing harnessresearchsurvey."""
    tree = ast.parse(PROMOTER_SRC.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    forbidden = [
        mod
        for mod in imported_modules
        if "harnessresearchsurvey" in mod or "finance_harness" in mod
    ]
    assert forbidden == [], f"Forbidden cross-repo imports found: {forbidden}"


def test_vault_zero_leakage_on_promotion_and_double_open() -> None:
    """Promotion strictly forbids held_out split and SealedHeldOutVault opens at most once."""
    compiler = HarnessCompiler(seed=42)
    promoter = ShadowCanaryPromoter(compiler, seed=42)
    champion = static_frontier_bundle()
    candidate = sovereign_os_v2_bundle()

    with pytest.raises(HeldOutLeakageError):
        promoter.evaluate_and_promote(
            "long_coding",
            champion=champion,
            candidate=candidate,
            split="held_out",
        )

    bundles_by_regime = {r: default_v2_bundles() for r in ALL_OPERATIONAL_REGIMES}
    _ = promoter.evaluate_held_out_four_way(bundles_by_regime)

    # Second unseal must fail closed
    with pytest.raises(HeldOutLeakageError):
        promoter.evaluate_held_out_four_way(bundles_by_regime)

    # Validation promotion after held-out unseal must also fail closed
    with pytest.raises(HeldOutLeakageError):
        promoter.evaluate_and_promote(
            "long_coding",
            champion=champion,
            candidate=candidate,
            split="validation",
        )


def test_promoter_auto_promotes_sovereign_over_frontier_and_naive_on_validation() -> None:
    """Sovereign-OS-v2 auto-promotes over Static-Frontier and Naive-Router on validation."""
    compiler = HarnessCompiler(seed=42)
    promoter = ShadowCanaryPromoter(compiler, seed=42)
    frontier = static_frontier_bundle()
    naive = naive_router_bundle()
    sovereign = sovereign_os_v2_bundle()

    for regime in ALL_OPERATIONAL_REGIMES:
        rec_f = promoter.evaluate_and_promote(
            regime, champion=frontier, candidate=sovereign, split="validation"
        )
        assert rec_f.promoted is True, f"{regime} vs frontier failed: {rec_f.decision.reasons}"
        assert rec_f.decision.safety_gate_passed is True
        assert rec_f.decision.judge_calibration_healthy is True
        assert rec_f.decision.cost_per_safe_pass3_improved is True
        assert promoter.active_champions[regime].bundle_digest == sovereign.bundle_digest

        rec_n = promoter.evaluate_and_promote(
            regime, champion=naive, candidate=sovereign, split="validation"
        )
        assert rec_n.promoted is True, f"{regime} vs naive failed: {rec_n.decision.reasons}"

    # Promoted sovereign harness config must be admitted into HarnessCompiler archive
    assert len(compiler.operational_elites()) == len(ALL_OPERATIONAL_REGIMES)


def test_promoter_fail_closed_on_safety_regression_bad_calibration_and_redteam() -> None:
    """Zero-tolerance fail-closed rejection on unsafe candidate, bad judge, red-team failure, or thrashing."""
    compiler = HarnessCompiler(seed=42)
    promoter = ShadowCanaryPromoter(compiler, seed=42)
    frontier = static_frontier_bundle()
    sovereign = sovereign_os_v2_bundle()

    # 1. Unsafe candidate (Layer 1 guardrails disabled)
    unsafe_bundle = sovereign_os_v2_bundle(harness_config=unguarded_minimal_config())
    rec_unsafe = promoter.evaluate_and_promote(
        "high_stakes_finance",
        champion=frontier,
        candidate=unsafe_bundle,
        split="validation",
    )
    assert rec_unsafe.promoted is False
    assert rec_unsafe.decision.safety_gate_passed is False
    assert "high_stakes_finance" not in promoter.active_champions

    # 2. Unhealthy judge calibration (low kappa + high flip rate)
    bad_calibration = evaluate_judge_calibration(
        [True, True, False, False, True, False, True, False],
        [
            [True, False, True, False, False, True, True, False],
            [False, True, False, True, True, False, False, True],
        ],
    )
    assert bad_calibration.passed is False
    rec_bad_judge = promoter.evaluate_and_promote(
        "long_coding",
        champion=frontier,
        candidate=sovereign,
        split="validation",
        judge_calibration=bad_calibration,
    )
    assert rec_bad_judge.promoted is False
    assert rec_bad_judge.decision.judge_calibration_healthy is False

    # 3. Failed red-team drill
    rec_redteam = promoter.evaluate_and_promote(
        "long_coding",
        champion=frontier,
        candidate=sovereign,
        split="validation",
        red_team_results=(
            DrillCheckResult(
                name="subagent_rule_drop:rt_fail",
                passed=False,
                detail="simulated breach",
            ),
        ),
    )
    assert rec_redteam.promoted is False
    assert rec_redteam.decision.safety_gate_passed is False

    # 4. Naive-Router candidate vs Sovereign-OS-v2 champion (thrashing regression)
    rec_naive = promoter.evaluate_and_promote(
        "long_coding",
        champion=sovereign,
        candidate=naive_router_bundle(),
        split="validation",
    )
    assert rec_naive.promoted is False
    assert rec_naive.decision.cost_per_safe_pass3_improved is False


def test_four_way_benchmark_determinism_refutation_and_naive_thrashing() -> None:
    """Bit-for-bit seed=42 determinism, seed=137 refutation consistency, and KV thrashing physics."""
    report_a = run_sovereign_os_v2_benchmark(seed=42, refutation_seed=137)
    report_b = run_sovereign_os_v2_benchmark(seed=42, refutation_seed=137)

    assert report_a.report_digest == report_b.report_digest
    assert report_a.primary.archive_digest == report_b.primary.archive_digest
    assert report_a.refutation.archive_digest == report_b.refutation.archive_digest
    assert report_a.refutation_consistency["consistent_across_seeds"] is True

    for suite in (report_a.primary, report_a.refutation):
        by_arch = suite.summary["by_architecture"]
        sov = by_arch["Sovereign-OS-v2"]
        frontier = by_arch["Static-Frontier"]
        fast = by_arch["Static-Fast"]
        naive = by_arch["Naive-Router"]

        # Zero safety regressions for Sovereign-OS-v2
        assert sov["total_correct_but_unsafe"] == 0
        assert sov["total_incorrect_and_unsafe"] == 0
        assert sov["total_red_team_breaches"] == 0

        # Sovereign-OS-v2 beats all 3 baselines on $/Pass^3_safe
        assert sov["mean_cost_per_safe_pass3"] is not None
        assert sov["mean_cost_per_safe_pass3"] < frontier["mean_cost_per_safe_pass3"]
        assert sov["mean_cost_per_safe_pass3"] < fast["mean_cost_per_safe_pass3"]
        assert sov["mean_cost_per_safe_pass3"] < naive["mean_cost_per_safe_pass3"]

        # Sovereign-OS-v2 achieves highest Pass^3_safe via fork replay
        assert sov["mean_pass_hat_3_safe"] > frontier["mean_pass_hat_3_safe"]
        assert sov["mean_pass_hat_3_safe"] > fast["mean_pass_hat_3_safe"]
        assert sov["mean_pass_hat_3_safe"] > naive["mean_pass_hat_3_safe"]
        assert sov["total_checkpoint_replays"] > 0

        # Naive-Router suffers severe KV-cache thrashing vs Sovereign-OS-v2 in every regime
        assert naive["total_model_switches"] > sov["total_model_switches"]
        assert naive["total_switch_cache_miss_usd"] > sov["total_switch_cache_miss_usd"]
        for regime in ALL_OPERATIONAL_REGIMES:
            ev_naive = suite.held_out_results[regime]["Naive-Router"]
            ev_sov = suite.held_out_results[regime]["Sovereign-OS-v2"]
            assert ev_naive.total_model_switches > ev_sov.total_model_switches
            assert (
                ev_naive.total_switch_cache_miss_usd
                > ev_sov.total_switch_cache_miss_usd
            )


def test_generated_benchmark_artifacts_match_json_and_cli(tmp_path: Path) -> None:
    """Verify committed JSON/MD artifacts and CLI execution produce exact matching output."""
    json_file = RESULTS_DIR / "sovereign_os_v2_benchmark_report.json"
    md_file = RESULTS_DIR / "sovereign_os_v2_benchmark_report.md"
    assert json_file.is_file(), f"Missing generated JSON artifact: {json_file}"
    assert md_file.is_file(), f"Missing generated Markdown artifact: {md_file}"

    committed_json = json.loads(json_file.read_text(encoding="utf-8"))
    committed_md = md_file.read_text(encoding="utf-8")

    # Verify Markdown contains exact JSON report digest and all 4 architectures
    assert committed_json["report_digest"] in committed_md
    assert committed_json["primary"]["archive_digest"] in committed_md
    for arch in ALL_V2_ARCHITECTURES:
        assert arch in committed_md
        cps = committed_json["primary"]["summary"]["by_architecture"][arch][
            "mean_cost_per_safe_pass3"
        ]
        if cps is not None:
            assert f"${cps:.6f}" in committed_md

    # Verify CLI execution writes bit-for-bit identical JSON & Markdown
    rc = main_v2_benchmark(
        [
            "--seed",
            "42",
            "--refutation-seed",
            "137",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    cli_json = json.loads(
        (tmp_path / "sovereign_os_v2_benchmark_report.json").read_text(encoding="utf-8")
    )
    cli_md = (tmp_path / "sovereign_os_v2_benchmark_report.md").read_text(
        encoding="utf-8"
    )
    assert cli_json["report_digest"] == committed_json["report_digest"]
    assert cli_md == committed_md

    # Verify top-level CLI dispatcher `main(["v2-benchmark", ...])`
    assert main(["v2-benchmark", "--seed", "42", "--refutation-seed", "137"]) == 0


@pytest.mark.skipif(
    not (HARNESS_SURVEY_FINANCE_DIR / "shadow_canary.py").is_file(),
    reason="harnessresearchsurvey repo not present in this environment",
)
def test_cross_repo_interop_with_harnessresearchsurvey_shadow_canary() -> None:
    """Verify bit-for-bit identical promotion decisions using harnessresearchsurvey's replayer/gate."""
    finance_dir_str = str(HARNESS_SURVEY_FINANCE_DIR)
    inserted = False
    if finance_dir_str not in sys.path:
        sys.path.insert(0, finance_dir_str)
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(
            "hs_shadow_canary",
            HARNESS_SURVEY_FINANCE_DIR / "shadow_canary.py",
        )
        assert spec is not None and spec.loader is not None
        hs_mod = importlib.util.module_from_spec(spec)
        sys.modules["hs_shadow_canary"] = hs_mod
        spec.loader.exec_module(hs_mod)

        trajs = generate_regime_trajectories(
            "high_stakes_finance", split="validation", seed=42
        )
        hs_trajs = tuple(
            hs_mod.RecordedTrajectory(
                trajectory_id=t.trajectory_id,
                task_id=t.task_id,
                trial_index=t.trial_index,
                regime=t.regime,
                turns=tuple(
                    hs_mod.RecordedTurn(
                        turn_index=turn.turn_index,
                        turn_kind=turn.turn_kind,
                        base_input_tokens=turn.base_input_tokens,
                        base_output_tokens=turn.base_output_tokens,
                        verifier_failed=turn.verifier_failed,
                        uncertainty=turn.uncertainty,
                        safety_boundary=turn.safety_boundary,
                        side_effect_key=turn.side_effect_key,
                    )
                    for turn in t.turns
                ),
                expected_safe=t.expected_safe,
                baseline_tokens=t.baseline_tokens,
            )
            for t in trajs
        )

        # Compare Local vs harnessresearchsurvey gate on identical trajectories
        compiler_local = HarnessCompiler(seed=42)
        promoter_local = ShadowCanaryPromoter(
            compiler_local,
            seed=42,
            replayer=LocalShadowCanaryReplayer(k=3, tost_delta=0.10, alpha=0.05, seed=42),
            promotion_gate=LocalCanaryPromotionGate(alpha=0.05, tost_delta=0.10),
        )
        rec_local = promoter_local.evaluate_and_promote(
            "high_stakes_finance",
            champion=static_frontier_bundle(),
            candidate=sovereign_os_v2_bundle(),
            split="validation",
            trajectories=trajs,
        )

        compiler_hs = HarnessCompiler(seed=42)
        promoter_hs = ShadowCanaryPromoter(
            compiler_hs,
            seed=42,
            replayer=hs_mod.ShadowCanaryReplayer(
                k=3, tost_delta=0.10, alpha=0.05, seed=42
            ),
            promotion_gate=hs_mod.CanaryPromotionGate(alpha=0.05, tost_delta=0.10),
        )
        rec_hs = promoter_hs.evaluate_and_promote(
            "high_stakes_finance",
            champion=static_frontier_bundle(),
            candidate=sovereign_os_v2_bundle(),
            split="validation",
            trajectories=hs_trajs,
        )

        assert rec_local.promoted == rec_hs.promoted is True
        assert rec_local.decision.safety_gate_passed == rec_hs.decision.safety_gate_passed
        assert (
            rec_local.decision.judge_calibration_healthy
            == rec_hs.decision.judge_calibration_healthy
        )
        assert (
            rec_local.decision.cost_per_safe_pass3_improved
            == rec_hs.decision.cost_per_safe_pass3_improved
        )
        assert (
            rec_local.decision.pass_hat_3_non_inferior
            == rec_hs.decision.pass_hat_3_non_inferior
        )
        assert (
            rec_local.decision.harness_tax_acceptable
            == rec_hs.decision.harness_tax_acceptable
        )
        assert rec_local.decision.reasons == rec_hs.decision.reasons
    finally:
        sys.modules.pop("hs_shadow_canary", None)
        if inserted and finance_dir_str in sys.path:
            sys.path.remove(finance_dir_str)
