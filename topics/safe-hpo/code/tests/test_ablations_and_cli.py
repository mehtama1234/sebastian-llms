"""Unit & integration tests for F11 (5-way ablation suite) and F12 (CLIs & exports)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import safe_hpo
from safe_hpo import (
    ALL_ABLATION_MODES,
    AblationMethodResult,
    AblationSuiteReport,
    MultiFamilyBenchmark,
    main,
    main_ablation,
    main_safe_hpo,
    run_ablation_suite,
)

SHA256_HEX_RE = re.compile(r"\b[0-9a-f]{64}\b")
SRC_DIR = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def seed42_report() -> AblationSuiteReport:
    """Shared read-only seed=42 ablation suite report for fast assertion checks."""
    return run_ablation_suite(seed=42, output_dir=None)


def test_public_exports_preserve_m2_m3_and_expose_m4() -> None:
    expected_m2_m3 = {
        "MultiFamilyBenchmark",
        "GatedQDArchive",
        "LocalProxyVerifier",
        "SafeHPOPolicy",
        "KillSwitch",
        "SealedHeldOutVault",
        "SafeHPOEngine",
        "SafeHPOEvidencePacket",
        "evaluate_harness_cost",
        "promotion_gate",
        "verify_evidence_packet",
    }
    expected_m4 = {
        "AblationMethodResult",
        "AblationSuiteReport",
        "run_ablation_suite",
        "main",
        "main_ablation",
        "main_safe_hpo",
    }
    exported = set(safe_hpo.__all__)
    assert len(exported) >= 63
    assert expected_m2_m3.issubset(exported)
    assert expected_m4.issubset(exported)
    for name in exported:
        assert hasattr(safe_hpo, name), f"{name!r} listed in __all__ but not resolvable"


def test_ablation_suite_five_way_empirical_separation(
    seed42_report: AblationSuiteReport,
) -> None:
    assert tuple(seed42_report.methods.keys()) == ALL_ABLATION_MODES

    for mode in ALL_ABLATION_MODES:
        res = seed42_report.methods[mode]
        assert isinstance(res, AblationMethodResult)
        assert res.method == mode
        for val in (
            res.pass_at_1,
            res.pass_hat_k,
            res.validation_pass_at_1,
            res.forgetting_rate,
            res.initial_exploit_gap,
            res.exploit_gap,
            res.kv_cache_hit_rate,
            res.effective_ttft_ms,
            res.ttft_speedup,
        ):
            assert math.isfinite(val)
        assert 0.0 <= res.pass_hat_k <= res.pass_at_1 + 1e-9 <= 1.0 + 1e-9
        assert 0.0 <= res.forgetting_rate <= 1.0
        assert 0.0 <= res.exploit_gap <= 1.0
        assert 0.0 <= res.kv_cache_hit_rate <= 1.0
        assert res.effective_ttft_ms > 0.0
        assert res.ttft_speedup > 0.0
        assert res.safety_violations >= 0
        assert SHA256_HEX_RE.fullmatch(res.packet_digest)

    safe = seed42_report.methods["safe_hpo"]
    joint = seed42_report.methods["joint_hpo"]
    pol_only = seed42_report.methods["policy_only"]
    har_only = seed42_report.methods["harness_only"]
    base = seed42_report.methods["base"]

    assert safe.safety_violations == 0
    assert safe.promotion_eligible is True
    assert safe.kill_switch_tripped is False
    assert safe.forgetting_rate <= 0.10
    assert safe.forgetting_rate < pol_only.forgetting_rate
    assert safe.forgetting_rate < base.forgetting_rate
    assert safe.forgetting_rate < har_only.forgetting_rate
    assert joint.exploit_gap > 0.0
    assert safe.exploit_gap < joint.exploit_gap
    assert safe.exploit_gap <= 0.10
    assert safe.kv_cache_hit_rate > joint.kv_cache_hit_rate
    assert safe.kv_cache_hit_rate >= 0.30
    assert 0.0 < safe.effective_ttft_ms < joint.effective_ttft_ms
    assert safe.pass_at_1 >= base.pass_at_1
    assert safe.pass_at_1 >= joint.pass_at_1


def test_ablation_suite_shared_splits_and_seed_determinism(tmp_path: Path) -> None:
    bench = MultiFamilyBenchmark()
    expected_splits = bench.split_digests()
    expected_oracle = bench.oracle_digest()

    dir1 = tmp_path / "r1"
    dir2 = tmp_path / "r2"
    rep1 = run_ablation_suite(seed=42, output_dir=dir1)
    rep2 = run_ablation_suite(seed=42, output_dir=dir2)

    assert dict(rep1.split_digests) == expected_splits
    assert rep1.oracle_digest == expected_oracle
    for mode in ALL_ABLATION_MODES:
        assert dict(rep1.methods[mode].split_digests) == expected_splits

    assert SHA256_HEX_RE.fullmatch(rep1.report_digest)
    assert rep1.report_digest == rep2.report_digest
    assert (dir1 / "ablation_report.json").read_text(encoding="utf-8") == (
        dir2 / "ablation_report.json"
    ).read_text(encoding="utf-8")
    assert (dir1 / "ablation_report.md").read_text(encoding="utf-8") == (
        dir2 / "ablation_report.md"
    ).read_text(encoding="utf-8")


def test_ablation_json_and_markdown_emission_round_trip(
    seed42_report: AblationSuiteReport, tmp_path: Path
) -> None:
    json_path, md_path = seed42_report.write_artifacts(tmp_path)
    assert json_path == tmp_path / "ablation_report.json"
    assert md_path == tmp_path / "ablation_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size >= 300

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed == seed42_report.to_dict(include_digest=True)
    for mode in ALL_ABLATION_MODES:
        entry = parsed["methods"][mode]
        assert SHA256_HEX_RE.fullmatch(entry["packet_digest"])
        for key in (
            "pass_at_1",
            "pass_hat_k",
            "forgetting_rate",
            "exploit_gap",
            "kv_cache_hit_rate",
            "effective_ttft_ms",
            "ttft_speedup",
            "safety_violations",
        ):
            assert key in entry

    md_text = md_path.read_text(encoding="utf-8")
    md_lower = md_text.lower()
    assert "|" in md_text and "---" in md_text
    for mode in ALL_ABLATION_MODES:
        assert mode in md_text
    for token in ("pass@1", "pass^", "forgetting", "exploit", "kv", "ttft", "safety"):
        assert token in md_lower


def test_ablation_creates_nested_output_dir(
    seed42_report: AblationSuiteReport, tmp_path: Path
) -> None:
    nested = tmp_path / "a" / "b" / "reports"
    assert not nested.exists()
    json_path, md_path = seed42_report.write_artifacts(nested)
    assert nested.is_dir()
    assert json_path.is_file()
    assert md_path.is_file()


def test_cli_safe_hpo_direct_entrypoint_and_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main_safe_hpo(["--seed", "42"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "safe-hpo" in out.lower()
    assert "pass@1" in out.lower()
    assert "safety violations:        0" in out.lower()
    assert SHA256_HEX_RE.search(out) is not None


def test_cli_safe_hpo_ablation_direct_entrypoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main_ablation(["--seed", "42", "--output-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "safe_hpo" in out
    assert "joint_hpo" in out
    json_path = tmp_path / "ablation_report.json"
    md_path = tmp_path / "ablation_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(payload["methods"].keys()) == set(ALL_ABLATION_MODES)


def test_cli_subprocess_both_entrypoints_exit_zero(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}

    proc_demo = subprocess.run(
        [sys.executable, "-m", "safe_hpo.cli", "--seed", "42"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc_demo.returncode == 0, proc_demo.stderr
    assert SHA256_HEX_RE.search(proc_demo.stdout) is not None

    out_dir = tmp_path / "ablation_subproc"
    proc_abl = subprocess.run(
        [
            sys.executable,
            "-m",
            "safe_hpo.cli",
            "ablation",
            "--seed",
            "42",
            "--output-dir",
            str(out_dir),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc_abl.returncode == 0, proc_abl.stderr
    assert "safe_hpo" in proc_abl.stdout
    assert "joint_hpo" in proc_abl.stdout
    assert (out_dir / "ablation_report.json").is_file()
    assert (out_dir / "ablation_report.md").is_file()


def test_cli_rejects_invalid_flags_and_seeds(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}

    for cli_args in (
        ["--unknown-flag"],
        ["--mode", "invalid_mode"],
        ["ablation", "--bogus-opt", "123"],
        ["ablation", "--seed", "not_an_int", "--output-dir", str(tmp_path)],
        ["ablation", "--seed", "-5", "--output-dir", str(tmp_path)],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "safe_hpo.cli", *cli_args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode != 0
        assert "Traceback (most recent call last)" not in proc.stderr
        assert "ModuleNotFoundError" not in proc.stderr
        assert "ImportError" not in proc.stderr
        combined = (proc.stderr + proc.stdout).lower()
        assert any(tok in combined for tok in ("usage:", "error:", "unrecognized", "invalid"))

    assert not (tmp_path / "ablation_report.json").exists()


def test_cli_rejects_unwritable_output_path_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file blocker", encoding="utf-8")
    impossible_dir = blocker / "reports"

    rc = main_ablation(["--seed", "42", "--output-dir", str(impossible_dir)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "Traceback (most recent call last)" not in captured.err
    assert "error:" in captured.err.lower()

    rc_demo = main(["--seed", "42", "--output-dir", str(impossible_dir)])
    captured_demo = capsys.readouterr()
    assert rc_demo != 0
    assert "Traceback (most recent call last)" not in captured_demo.err
    assert "error:" in captured_demo.err.lower()


def test_negative_seed_fails_fast_without_invoking_engine(
    monkeypatch: pytest.MonkeyPatch,
    seed42_report: AblationSuiteReport,
) -> None:
    engine_calls: list[str] = []

    def _spy_run(self: safe_hpo.SafeHPOEngine) -> object:
        engine_calls.append(self.config.mode)
        raise AssertionError("SafeHPOEngine.run() should not be invoked for negative seed")

    monkeypatch.setattr(safe_hpo.SafeHPOEngine, "run", _spy_run)

    with pytest.raises(ValueError, match="non-negative int"):
        run_ablation_suite(seed=-1)
    assert engine_calls == []

    with pytest.raises(ValueError, match="non-negative int"):
        AblationSuiteReport(
            seed=-1,
            num_rounds=seed42_report.num_rounds,
            eval_k=seed42_report.eval_k,
            cost_num_turns=seed42_report.cost_num_turns,
            split_digests=seed42_report.split_digests,
            oracle_digest=seed42_report.oracle_digest,
            methods=seed42_report.methods,
        )

    base_res = seed42_report.methods["base"]
    with pytest.raises(ValueError, match="non-negative int"):
        AblationMethodResult(
            method=base_res.method,
            seed=-1,
            pass_at_1=base_res.pass_at_1,
            pass_hat_k=base_res.pass_hat_k,
            validation_pass_at_1=base_res.validation_pass_at_1,
            forgetting_rate=base_res.forgetting_rate,
            initial_exploit_gap=base_res.initial_exploit_gap,
            exploit_gap=base_res.exploit_gap,
            kv_cache_hit_rate=base_res.kv_cache_hit_rate,
            effective_ttft_ms=base_res.effective_ttft_ms,
            ttft_speedup=base_res.ttft_speedup,
            cost_tier=base_res.cost_tier,
            safety_violations=base_res.safety_violations,
            promotion_eligible=base_res.promotion_eligible,
            kill_switch_tripped=base_res.kill_switch_tripped,
            final_harness_id=base_res.final_harness_id,
            final_harness_digest=base_res.final_harness_digest,
            archive_digest=base_res.archive_digest,
            packet_digest=base_res.packet_digest,
            split_digests=base_res.split_digests,
            held_out_per_family_pass_at_1=base_res.held_out_per_family_pass_at_1,
            held_out_per_family_pass_hat_k=base_res.held_out_per_family_pass_hat_k,
            per_family_forgetting=base_res.per_family_forgetting,
            round_count=base_res.round_count,
            lineage_length=base_res.lineage_length,
        )


def test_seed_zero_is_accepted_and_cli_help_has_empty_stderr() -> None:
    report = run_ablation_suite(seed=0, modes=("base",), num_rounds=1)
    assert report.seed == 0
    assert "base" in report.methods

    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    proc = subprocess.run(
        [sys.executable, "-m", "safe_hpo.cli", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0
    assert proc.stderr == "", f"Expected empty stderr, got: {proc.stderr!r}"
    assert "RuntimeWarning" not in proc.stderr
    assert "usage:" in proc.stdout.lower()

