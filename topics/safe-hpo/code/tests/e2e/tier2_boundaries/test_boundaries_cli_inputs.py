"""Tier 2 Boundary & Negative Tests: CLI Argument Validation, Config Bounds & Filesystem Edge Cases."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import safe_hpo_e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def _assert_no_import_failure(proc: Any) -> None:
    """Ensure a non-zero CLI exit is not caused by missing/unimportable safe_hpo."""
    stderr = proc.stderr or ""
    assert "ModuleNotFoundError" not in stderr, f"CLI failed with ModuleNotFoundError:\n{stderr}"
    assert "ImportError" not in stderr, f"CLI failed with ImportError:\n{stderr}"


def _assert_clean_argparse_error(proc: Any) -> None:
    """Ensure an argument-validation CLI exit is a clean argparse error, not a traceback."""
    _assert_no_import_failure(proc)
    stderr = proc.stderr or ""
    combined = (stderr + (proc.stdout or "")).strip()
    assert "Traceback (most recent call last)" not in stderr, (
        f"CLI argument error produced an unhandled Python traceback:\n{stderr}"
    )
    assert combined != "", "Expected argparse usage/error message on invalid CLI arguments."
    lowered = combined.lower()
    assert any(token in lowered for token in ("usage:", "error:", "unrecognized", "invalid")), (
        f"Expected argparse-style usage/error output, got:\n{combined}"
    )


def test_b20_safe_hpo_cli_unknown_flag_exits_nonzero(tmp_path: Path) -> None:
    proc = e2e.run_safe_hpo_cli(
        "safe-hpo",
        ["--definitely-not-a-real-flag"],
        cwd=tmp_path,
        timeout=60,
    )
    assert proc.returncode != 0
    _assert_clean_argparse_error(proc)


def test_b21_safe_hpo_ablation_cli_unknown_flag_exits_nonzero(tmp_path: Path) -> None:
    proc = e2e.run_safe_hpo_cli(
        "safe-hpo-ablation",
        ["--bogus-option", "123"],
        cwd=tmp_path,
        timeout=60,
    )
    assert proc.returncode != 0
    _assert_clean_argparse_error(proc)


def test_b22_safe_hpo_ablation_cli_invalid_seed_type_exits_nonzero(tmp_path: Path) -> None:
    proc = e2e.run_safe_hpo_cli(
        "safe-hpo-ablation",
        ["--seed", "not_an_int", "--output-dir", str(tmp_path)],
        cwd=tmp_path,
        timeout=60,
    )
    assert proc.returncode != 0
    _assert_clean_argparse_error(proc)
    assert not (tmp_path / "ablation_report.json").exists()


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"group_size": 0},
        {"learning_rate": -1.0},
        {"algorithm": "invalid_algo"},
    ],
)
def test_b23_policy_step_config_invalid_bounds_rejected(
    bad_kwargs: dict[str, Any],
    benchmark: Any,
    make_harness_config: Callable[..., Any],
) -> None:
    policy_mod = e2e.import_target("safe_hpo.policy_step")
    vr_mod = e2e.import_target("safe_hpo.verifier_repair")

    tasks = benchmark.tasks_for_round(0, "train", include_previous=True)
    harness = make_harness_config()
    verifier = vr_mod.LocalProxyVerifier()
    policy = policy_mod.SafeHPOPolicy()
    ref = policy.clone()

    with pytest.raises((ValueError, AssertionError, KeyError)):
        cfg = policy_mod.PolicyStepConfig(**bad_kwargs)
        policy_mod.run_policy_step(policy, ref, tasks, harness, verifier, cfg, round_idx=0)


def test_b24_ablation_cli_creates_nested_nonexistent_output_dir(tmp_path: Path) -> None:
    nested_dir = tmp_path / "nested" / "sub" / "reports"
    assert not nested_dir.exists()

    proc = e2e.run_safe_hpo_cli(
        "safe-hpo-ablation",
        ["--output-dir", str(nested_dir), "--seed", "42"],
        cwd=tmp_path,
        timeout=180,
    )
    assert proc.returncode == 0, f"CLI failed on nested output dir: stderr={proc.stderr!r}"
    assert (nested_dir / "ablation_report.json").is_file()
    assert (nested_dir / "ablation_report.md").is_file()


def test_b25_ablation_cli_unwritable_file_as_output_dir_exits_nonzero(tmp_path: Path) -> None:
    # A regular file as parent path fails deterministically even under UID 0 (root).
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("blocker", encoding="utf-8")
    impossible_dir = blocker / "reports"

    proc = e2e.run_safe_hpo_cli(
        "safe-hpo-ablation",
        ["--output-dir", str(impossible_dir), "--seed", "42"],
        cwd=tmp_path,
        timeout=60,
    )
    assert proc.returncode != 0
    _assert_no_import_failure(proc)
    assert (proc.stderr + proc.stdout).strip() != ""
