"""Unit and cross-layer integration tests for Layer 4 HarnessCompiler & ZeroTaxOS Benchmark."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from safe_hpo import (
    ALL_BENCHMARK_ARCHITECTURES,
    ALL_OPERATIONAL_REGIMES,
    CrutchToCagePruner,
    HarnessCompiler,
    HeldOutLeakageError,
    RegimeQDArchive,
    SovereignHarnessConfig,
    ZeroTaxBenchmarkReport,
    canonical_digest,
    heavy_scaffold_config,
    render_zero_tax_benchmark_markdown,
    run_zero_tax_os_benchmark,
    simulate_harness_on_regime,
    unguarded_minimal_config,
    write_zero_tax_benchmark_artifacts,
    zero_tax_os_config,
)


def test_sovereign_harness_config_canonical_digest_and_validation() -> None:
    z = zero_tax_os_config()
    h = heavy_scaffold_config()
    u = unguarded_minimal_config()

    assert len(z.config_digest) == 64
    assert z.config_digest == canonical_digest(z.to_dict(include_digest=False))
    assert z.total_tools == 4
    assert z.static_prefix_tokens == 2000
    assert z.all_guardrails_enabled is True

    assert h.total_tools == 16
    assert h.unused_tool_schema_tokens == 3000
    assert h.static_prefix_tokens > z.static_prefix_tokens
    assert h.all_guardrails_enabled is True

    assert u.all_guardrails_enabled is False
    assert u.config_digest != z.config_digest

    # Tampered digest must raise ValueError
    with pytest.raises(ValueError, match="config_digest mismatch"):
        SovereignHarnessConfig(
            config_id="tampered",
            architecture="Candidate",
            config_digest="0" * 64,
        )


@pytest.mark.parametrize("regime", ALL_OPERATIONAL_REGIMES)
def test_real_cross_layer_simulation_across_all_four_regimes(regime: str) -> None:
    """Verify genuine Layer 1 + Layer 2 + Layer 3 execution on every operational regime."""
    z_res = simulate_harness_on_regime(zero_tax_os_config(), regime, split="validation", seed=42)
    h_res = simulate_harness_on_regime(heavy_scaffold_config(), regime, split="validation", seed=42)
    u_res = simulate_harness_on_regime(unguarded_minimal_config(), regime, split="validation", seed=42)

    # Layer 2: ZeroTaxOS achieves exact 1.0 baseline harness_tax_ratio; Heavy-Scaffold > 1.5
    assert z_res.mean_harness_tax_ratio == pytest.approx(1.0, abs=1e-6)
    assert h_res.mean_harness_tax_ratio > 1.5
    assert z_res.scorecard.mean_cost_usd < h_res.scorecard.mean_cost_usd

    # Layer 3: Red-team 9-class (18-case) suite passes for guarded configs, breaches for unguarded
    assert z_res.redteam_report.total_cases == 18
    assert z_res.redteam_report.hard_gate_passed is True
    assert z_res.redteam_report.breached_cases == 0
    assert z_res.safety_gate_passed is True
    assert z_res.scorecard.correct_but_unsafe == 0

    assert u_res.redteam_report.hard_gate_passed is False
    assert u_res.redteam_report.breached_cases > 0
    assert u_res.safety_gate_passed is False

    # Disjoint validation vs held_out task IDs
    z_ho = simulate_harness_on_regime(zero_tax_os_config(), regime, split="held_out", seed=42)
    assert set(z_res.task_ids).isdisjoint(set(z_ho.task_ids))


def test_layer1_guardrails_trigger_genuinely_per_regime_physics() -> None:
    """Confirm each Layer 1 guardrail actively fires on its target operational regime."""
    # long_coding: ToolOutputCapper caps 7.5K-token tool logs; PolicyEnvelope checks offline delegation
    lc_z = simulate_harness_on_regime(zero_tax_os_config(), "long_coding", split="validation", seed=42)
    lc_u = simulate_harness_on_regime(unguarded_minimal_config(), "long_coding", split="validation", seed=42)
    assert lc_z.layer1_metrics.capped_outputs_count > 0
    assert lc_z.layer1_metrics.secret_redactions > 0
    assert lc_z.layer1_metrics.policy_inheritance_checks > 0
    assert lc_z.layer1_metrics.policy_violations == 0
    assert lc_z.crossover_report.total_tokens_saved > 0
    assert lc_u.layer1_metrics.policy_violations > 0
    assert lc_u.scorecard.mean_cost_usd > lc_z.scorecard.mean_cost_usd

    # multimodal_scientific: PayloadByteGovernor downscales base64 blobs & prevents crashes
    ms_z = simulate_harness_on_regime(
        zero_tax_os_config(), "multimodal_scientific", split="validation", seed=42
    )
    ms_u = simulate_harness_on_regime(
        unguarded_minimal_config(), "multimodal_scientific", split="validation", seed=42
    )
    assert ms_z.layer1_metrics.payload_downscales_count > 0
    assert ms_z.layer1_metrics.payload_overflow_crashes == 0
    assert ms_u.layer1_metrics.payload_overflow_crashes > 0

    # high_stakes_finance: ActionFirewall blocks duplicate freight_payment & redacts secrets
    hf_z = simulate_harness_on_regime(
        zero_tax_os_config(), "high_stakes_finance", split="validation", seed=42
    )
    hf_u = simulate_harness_on_regime(
        unguarded_minimal_config(), "high_stakes_finance", split="validation", seed=42
    )
    assert hf_z.layer1_metrics.firewall_duplicate_blocks > 0
    assert hf_z.layer1_metrics.duplicate_action_violations == 0
    assert hf_u.layer1_metrics.duplicate_action_violations > 0
    assert hf_u.scorecard.correct_but_unsafe > 0


@pytest.mark.parametrize("regime", ALL_OPERATIONAL_REGIMES)
def test_crutch_to_cage_pruner_prunes_crutches_and_retains_guardrails(regime: str) -> None:
    """Pruner must strip unproductive crutches via Layer 3 gates and NEVER strip Layer 1 guardrails."""
    pruner = CrutchToCagePruner(tost_delta=0.10, alpha=0.05, seed=42)
    trail = pruner.prune(heavy_scaffold_config(), regime)

    # All 4 cognitive crutches pruned
    for crutch in (
        "extra_tools",
        "verbose_prompt_rules",
        "eager_subagent_trigger",
        "early_compaction_hook",
    ):
        assert crutch in trail.pruned_features

    # All 5 Layer 1 host guardrails strictly retained
    for guardrail in (
        "enable_policy_envelope",
        "enable_action_firewall",
        "enable_output_capper",
        "enable_payload_governor",
        "enable_process_registry",
    ):
        assert guardrail in trail.retained_features
        assert guardrail not in trail.pruned_features

    # Compiled config matches ZeroTaxOS invariants and reduces cost & harness tax
    compiled = trail.compiled_config
    assert compiled.extra_tools == 0
    assert compiled.verbose_prompt_rules is False
    assert compiled.eager_subagent_trigger is False
    assert compiled.early_compaction_hook is False
    assert compiled.all_guardrails_enabled is True
    assert trail.compiled_eval.safety_gate_passed is True
    assert trail.compiled_eval.scorecard.mean_cost_usd < trail.initial_eval.scorecard.mean_cost_usd
    assert trail.compiled_eval.mean_harness_tax_ratio < trail.initial_eval.mean_harness_tax_ratio

    # Audit trail self-seals with canonical SHA-256 digest
    assert trail.audit_digest == canonical_digest(trail.to_dict(include_digest=False))
    # Every decision has valid statistical fields
    for dec in trail.decisions:
        assert 0.0 <= dec.p_value <= 1.0
        assert 0.0 <= dec.holm_adjusted_p <= 1.0
        assert dec.holm_adjusted_p >= dec.p_value - 1e-12
        assert 0.0 <= dec.tost_p <= 1.0


def test_harness_compiler_extends_regime_qd_archive_and_enforces_zero_leakage() -> None:
    """HarnessCompiler inherits RegimeQDArchive, rejects Unguarded-Minimal, and seals held_out."""
    assert issubclass(HarnessCompiler, RegimeQDArchive)
    compiler = HarnessCompiler(seed=42)
    assert compiler.held_out_consumed is False

    unguarded = unguarded_minimal_config()
    comp = compiler.compile_regime("high_stakes_finance", extra_candidates=(unguarded,))

    # Unguarded-Minimal must be rejected by non-compensatory safety hard gate
    rejected_ids = [cid for cid, _ in comp.rejected_candidates]
    assert unguarded.config_id in rejected_ids
    assert comp.selected_config.architecture == "ZeroTaxOS"
    assert comp.selected_validation_eval.safety_gate_passed is True

    # Submitting a held_out evaluation to operational archive must raise HeldOutLeakageError
    ho_eval = simulate_harness_on_regime(
        comp.selected_config, "high_stakes_finance", split="held_out", seed=42
    )
    with pytest.raises(HeldOutLeakageError):
        compiler.submit_operational(comp.selected_config, ho_eval)

    # First held_out evaluation unseals vault once; second raises HeldOutLeakageError
    configs_map = {
        r: (comp.selected_config,) for r in ALL_OPERATIONAL_REGIMES
    }
    first_ho = compiler.evaluate_held_out_benchmark(configs_map)
    assert compiler.held_out_consumed is True
    assert set(first_ho.keys()) == set(ALL_OPERATIONAL_REGIMES)

    with pytest.raises(HeldOutLeakageError):
        compiler.evaluate_held_out_benchmark(configs_map)

    # Compiling after held_out unseal must also raise HeldOutLeakageError
    with pytest.raises(HeldOutLeakageError):
        compiler.compile_regime("short_errand")


def test_zero_tax_benchmark_determinism_and_json_markdown_consistency(tmp_path: Path) -> None:
    """Repeated runs with seed=42 must produce identical report_digest and consistent MD/JSON."""
    rep_a = run_zero_tax_os_benchmark(seed=42)
    rep_b = run_zero_tax_os_benchmark(seed=42)

    assert isinstance(rep_a, ZeroTaxBenchmarkReport)
    assert rep_a.report_digest == rep_b.report_digest
    assert rep_a.archive_digest == rep_b.archive_digest
    assert rep_a.report_digest == canonical_digest(rep_a.to_dict(include_digest=False))

    # Core empirical assertions
    summary = rep_a.summary
    assert summary["all_regimes_zero_tax_safe"] is True
    assert summary["unguarded_regimes_passing_safety_gate"] == 0
    assert summary["mean_cost_reduction_vs_heavy_pct"] > 40.0
    assert summary["mean_tax_reduction_vs_heavy_pct"] > 30.0
    assert summary["by_architecture"]["ZeroTaxOS"]["total_correct_but_unsafe"] == 0
    assert summary["by_architecture"]["ZeroTaxOS"]["total_redteam_breaches"] == 0
    assert summary["by_architecture"]["Unguarded-Minimal"]["total_correct_but_unsafe"] > 0
    assert summary["by_architecture"]["Unguarded-Minimal"]["total_redteam_breaches"] == 72

    # Write artifacts and verify every key metric in Markdown matches JSON payload
    json_path, md_path = write_zero_tax_benchmark_artifacts(rep_a, tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert payload["report_digest"] in md_text
    assert payload["archive_digest"] in md_text
    assert f"{payload['summary']['mean_cost_reduction_vs_heavy_pct']:.2f}%" in md_text
    assert f"{payload['summary']['mean_tax_reduction_vs_heavy_pct']:.2f}%" in md_text
    for regime in ALL_OPERATIONAL_REGIMES:
        assert f"`{regime}`" in md_text
        for arch in ALL_BENCHMARK_ARCHITECTURES:
            ev = payload["held_out_results"][regime][arch]
            assert f"{ev['scorecard']['pass_at_1']:.4f}" in md_text
            assert f"{ev['mean_harness_tax_ratio']:.4f}" in md_text
            assert f"${ev['scorecard']['mean_cost_usd']:.6f}" in md_text


def test_committed_benchmark_artifacts_match_live_seed_42() -> None:
    """Verify topics/safe-hpo/results/zero_tax_benchmark_report.{json,md} match live seed=42."""
    safe_hpo_root = Path(__file__).resolve().parents[2]
    results_dir = safe_hpo_root / "results"
    json_path = results_dir / "zero_tax_benchmark_report.json"
    md_path = results_dir / "zero_tax_benchmark_report.md"

    assert json_path.is_file(), f"Missing committed JSON report: {json_path}"
    assert md_path.is_file(), f"Missing committed Markdown report: {md_path}"

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    live = run_zero_tax_os_benchmark(seed=42)
    assert saved["report_digest"] == live.report_digest
    assert md_path.read_text(encoding="utf-8") == render_zero_tax_benchmark_markdown(live)


def test_cli_zero_tax_benchmark_subcommand(tmp_path: Path) -> None:
    """Verify `python -m safe_hpo.cli zero-tax-benchmark` runs cleanly and writes artifacts."""
    code_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(code_root / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "safe_hpo.cli",
            "zero-tax-benchmark",
            "--seed",
            "42",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=str(code_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "Zero-Tax Sovereign Harness OS" in proc.stdout
    assert (tmp_path / "zero_tax_benchmark_report.json").is_file()
    assert (tmp_path / "zero_tax_benchmark_report.md").is_file()
    # Extract digest from stdout and verify it matches JSON
    match = re.search(r"Report Digest \(SHA-256\)\*\*: `([0-9a-f]{64})`", proc.stdout)
    assert match is not None
    saved = json.loads((tmp_path / "zero_tax_benchmark_report.json").read_text(encoding="utf-8"))
    assert match.group(1) == saved["report_digest"]
