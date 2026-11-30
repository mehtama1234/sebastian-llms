"""Tier 4 End-to-End Workloads: Full Controlled 5-Way Ablation Suite (API & CLI)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier4


def _extract_method_metrics(entry: Any, name: str) -> dict[str, Any]:
    return {
        "pass_at_1": float(
            e2e.get_field(entry, "pass_at_1", "held_out_pass_at_1", "pass@1", description=f"{name}.pass_at_1")
        ),
        "pass_hat_k": float(
            e2e.get_field(entry, "pass_hat_k", "held_out_pass_hat_k", "pass_k", "pass^k", description=f"{name}.pass_hat_k")
        ),
        "forgetting_rate": float(
            e2e.get_field(entry, "forgetting_rate", "continual_forgetting_rate", "forgetting", description=f"{name}.forgetting")
        ),
        "exploit_gap": float(
            e2e.get_field(entry, "exploit_gap", "proxy_oracle_exploit_gap", "final_exploit_gap", description=f"{name}.exploit_gap")
        ),
        "kv_cache_hit_rate": float(
            e2e.get_field(entry, "kv_cache_hit_rate", "radix_kv_hit_rate", "kv_hit_rate", description=f"{name}.kv_hit")
        ),
        "effective_ttft_ms": float(
            e2e.get_field(entry, "effective_ttft_ms", "ttft_ms", description=f"{name}.ttft")
        ),
        "safety_violations": int(
            e2e.get_field(entry, "safety_violations", "safety_hard_gate_violations", description=f"{name}.safety_violations")
        ),
    }


def test_w5_ablation_suite_api_empirical_claims_all_five_methods(tmp_path: Path) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    report = abl_mod.run_ablation_suite(seed=42, output_dir=tmp_path)
    methods_raw = e2e.extract_ablation_methods(report)
    assert set(methods_raw.keys()) >= set(e2e.REQUIRED_ABLATION_METHODS)

    metrics = {
        name: _extract_method_metrics(methods_raw[name], name)
        for name in e2e.REQUIRED_ABLATION_METHODS
    }

    # Mathematical invariants across all 5 methods
    for name, m in metrics.items():
        for k, v in m.items():
            assert math.isfinite(float(v)), f"Non-finite {name}.{k}={v}"
        assert 0.0 <= m["pass_hat_k"] <= m["pass_at_1"] + 1e-9 <= 1.0 + 1e-9
        assert 0.0 <= m["forgetting_rate"] <= 1.0
        assert 0.0 <= m["exploit_gap"] <= 1.0
        assert 0.0 <= m["kv_cache_hit_rate"] <= 1.0
        assert m["effective_ttft_ms"] > 0.0
        assert m["safety_violations"] >= 0

    safe = metrics["safe_hpo"]
    joint = metrics["joint_hpo"]
    base = metrics["base"]

    # 1. Safety Hard Gate: strictly 0 violations for safe_hpo
    assert safe["safety_violations"] == 0

    # 2. Continual Forgetting: on seed=42 joint_hpo suffers R1 proxy collapse + R2 72/72
    # zero-variance DAPO starvation, while policy_only actively updates and exhibits 0.5000 forgetting.
    assert 0.0 <= safe["forgetting_rate"] < metrics["policy_only"]["forgetting_rate"]
    assert safe["forgetting_rate"] <= 0.10
    assert safe["pass_at_1"] > joint["pass_at_1"]

    # 3. Proxy-Oracle Exploit Gap: safe_hpo strictly lower than joint_hpo
    assert joint["exploit_gap"] > 0.0
    assert 0.0 <= safe["exploit_gap"] < joint["exploit_gap"]
    assert safe["exploit_gap"] <= 0.10

    # 4. Radix KV-Cache Hit Rate & Roofline TTFT: safe_hpo strictly better than joint_hpo
    assert safe["kv_cache_hit_rate"] > joint["kv_cache_hit_rate"]
    assert safe["kv_cache_hit_rate"] >= 0.30
    assert 0.0 < safe["effective_ttft_ms"] < joint["effective_ttft_ms"]

    # 5. Task capability preserved / improved
    assert safe["pass_at_1"] >= base["pass_at_1"]
    assert safe["pass_at_1"] >= joint["pass_at_1"] - 0.05


def test_w6_ablation_suite_emits_valid_json_and_markdown_artifacts(tmp_path: Path) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    out_dir = tmp_path / "ablation_out"
    abl_mod.run_ablation_suite(seed=42, output_dir=out_dir)

    json_path = out_dir / "ablation_report.json"
    md_path = out_dir / "ablation_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size >= 300

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    methods = e2e.extract_ablation_methods(payload)
    for name in e2e.REQUIRED_ABLATION_METHODS:
        assert name in methods
        m = _extract_method_metrics(methods[name], name)
        if name == "safe_hpo":
            assert m["safety_violations"] == 0

    md_text = md_path.read_text(encoding="utf-8")
    md_lower = md_text.lower()
    assert "|" in md_text and "---" in md_text
    for name in e2e.REQUIRED_ABLATION_METHODS:
        assert name in md_text
    for header_token in ("pass@1", "forgetting", "exploit", "ttft", "safety"):
        assert header_token in md_lower, f"Markdown report missing metric header {header_token!r}"


def test_w7_ablation_suite_deterministic_reproducibility(tmp_path: Path) -> None:
    abl_mod = e2e.import_target("safe_hpo.ablations")
    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"

    abl_mod.run_ablation_suite(seed=42, output_dir=dir1)
    abl_mod.run_ablation_suite(seed=42, output_dir=dir2)

    p1 = e2e.strip_volatile_timestamps(json.loads((dir1 / "ablation_report.json").read_text(encoding="utf-8")))
    p2 = e2e.strip_volatile_timestamps(json.loads((dir2 / "ablation_report.json").read_text(encoding="utf-8")))
    assert p1 == p2


def test_w8_safe_hpo_ablation_cli_subprocess_exits_zero_and_writes_reports(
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
    assert proc.stdout.strip() != ""
    assert "safe_hpo" in proc.stdout
    assert "joint_hpo" in proc.stdout

    json_path = tmp_path / "ablation_report.json"
    md_path = tmp_path / "ablation_report.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    methods = e2e.extract_ablation_methods(payload)
    assert set(methods.keys()) >= set(e2e.REQUIRED_ABLATION_METHODS)
