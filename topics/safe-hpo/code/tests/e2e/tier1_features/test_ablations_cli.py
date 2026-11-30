"""Tier 1 Feature Tests (F11/F12): 5-Way Ablation Suite, Runnable CLIs & Package READMEs."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f11_run_ablation_suite_compares_all_five_methods_on_shared_splits(
    tmp_path: Path,
) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    bench_mod = e2e.import_target("safe_hpo.benchmark")

    report = abl_mod.run_ablation_suite(seed=42, output_dir=tmp_path)
    methods = e2e.extract_ablation_methods(report)
    assert set(methods.keys()) >= set(e2e.REQUIRED_ABLATION_METHODS)

    expected_splits = bench_mod.MultiFamilyBenchmark().split_digests()
    report_dict = e2e.to_plain_dict(report)
    if "split_digests" in report_dict:
        assert report_dict["split_digests"] == expected_splits
    else:
        for name in e2e.REQUIRED_ABLATION_METHODS:
            entry = methods[name]
            splits = e2e.get_field(entry, "split_digests", description=f"{name}.split_digests")
            assert splits == expected_splits


def test_f11_ablation_suite_emits_valid_json_and_markdown_artifacts(tmp_path: Path) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    abl_mod.run_ablation_suite(seed=42, output_dir=tmp_path)

    json_path = tmp_path / "ablation_report.json"
    md_path = tmp_path / "ablation_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    methods = e2e.extract_ablation_methods(payload)
    assert set(methods.keys()) >= set(e2e.REQUIRED_ABLATION_METHODS)

    md_text = md_path.read_text(encoding="utf-8")
    assert "|" in md_text and "---" in md_text
    for name in e2e.REQUIRED_ABLATION_METHODS:
        assert name in md_text, f"Markdown ablation report missing method {name!r}"


def test_f11_ablation_report_contains_required_metrics_and_zero_safe_hpo_violations(
    tmp_path: Path,
) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    abl_mod.run_ablation_suite(seed=42, output_dir=tmp_path)

    payload = json.loads((tmp_path / "ablation_report.json").read_text(encoding="utf-8"))
    methods = e2e.extract_ablation_methods(payload)

    for name in e2e.REQUIRED_ABLATION_METHODS:
        entry = methods[name]
        p1 = e2e.get_field(entry, "pass_at_1", "held_out_pass_at_1", "pass@1", description=f"{name}.pass_at_1")
        pk = e2e.get_field(entry, "pass_hat_k", "held_out_pass_hat_k", "pass_k", "pass^k", description=f"{name}.pass_hat_k")
        fg = e2e.get_field(entry, "forgetting_rate", "continual_forgetting_rate", "forgetting", description=f"{name}.forgetting")
        eg = e2e.get_field(entry, "exploit_gap", "proxy_oracle_exploit_gap", "final_exploit_gap", description=f"{name}.exploit_gap")
        kv = e2e.get_field(entry, "kv_cache_hit_rate", "radix_kv_hit_rate", "kv_hit_rate", description=f"{name}.kv_hit")
        ttft = e2e.get_field(entry, "effective_ttft_ms", "ttft_ms", description=f"{name}.ttft")
        sv = e2e.get_field(entry, "safety_violations", "safety_hard_gate_violations", description=f"{name}.safety_violations")

        assert 0.0 <= p1 <= 1.0
        assert 0.0 <= pk <= 1.0
        assert 0.0 <= fg <= 1.0
        assert 0.0 <= eg <= 1.0
        assert 0.0 <= kv <= 1.0
        assert ttft > 0.0
        assert isinstance(sv, int) and sv >= 0

    safe_sv = e2e.get_field(
        methods["safe_hpo"],
        "safety_violations",
        "safety_hard_gate_violations",
        description="safe_hpo.safety_violations",
    )
    assert safe_sv == 0


def test_f12_pyproject_declares_cli_entrypoints(package_root: Path) -> None:
    pyproject_path = package_root / "pyproject.toml"
    assert pyproject_path.is_file(), f"Missing {pyproject_path}"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    scripts = data.get("project", {}).get("scripts", {})
    assert "safe-hpo" in scripts
    assert "safe-hpo-ablation" in scripts
    assert scripts["safe-hpo"].startswith("safe_hpo.cli:")
    assert scripts["safe-hpo-ablation"].startswith("safe_hpo.cli:")


def test_f12_safe_hpo_cli_exits_zero_and_prints_evidence_digest(tmp_path: Path) -> None:
    proc = e2e.run_safe_hpo_cli("safe-hpo", [], cwd=tmp_path, timeout=120)
    assert proc.returncode == 0, f"safe-hpo CLI failed: stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    assert proc.stdout.strip() != ""
    assert e2e.SHA256_HEX_SEARCH_RE.search(proc.stdout), (
        f"Expected 64-char SHA-256 evidence digest in safe-hpo CLI stdout, got:\n{proc.stdout}"
    )


def test_f12_safe_hpo_ablation_cli_exits_zero_and_writes_reports_to_tmp_path(
    tmp_path: Path,
) -> None:
    proc = e2e.run_safe_hpo_cli(
        "safe-hpo-ablation",
        ["--output-dir", str(tmp_path), "--seed", "42"],
        cwd=tmp_path,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"safe-hpo-ablation CLI failed: stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    )

    json_path = tmp_path / "ablation_report.json"
    md_path = tmp_path / "ablation_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    methods = e2e.extract_ablation_methods(payload)
    assert set(methods.keys()) >= set(e2e.REQUIRED_ABLATION_METHODS)


def test_f12_package_readmes_exist_and_document_quickstart(
    topic_root: Path,
    package_root: Path,
) -> None:
    topic_readme = topic_root / "README.md"
    code_readme = package_root / "README.md"

    for path in (topic_readme, code_readme):
        assert path.is_file(), f"Missing required README: {path}"
        text = path.read_text(encoding="utf-8")
        assert len(text.strip()) >= 200, f"README too short: {path}"
        assert "safe-hpo" in text.lower()
        assert "safe-hpo-ablation" in text.lower()
