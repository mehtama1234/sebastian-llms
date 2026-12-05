"""Unit, adversarial, and E2E tests for coding_agent_v2.git_benchmark."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from coding_agent_v2.git_benchmark import (
    DEFAULT_SYNTHETIC_TASKS,
    GitWorktreeManager,
    run_git_repo_benchmark,
)
from coding_agent_v2.patching import WorkspaceEscapeError

_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "coding_agent_v2"
_STDLIB_NAMES = set(sys.stdlib_module_names) | {"coding_agent_v2"}


def _top_level_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


def test_git_benchmark_pure_stdlib_only() -> None:
    imports = _top_level_imports(_SRC_DIR / "git_benchmark.py")
    third_party = imports - _STDLIB_NAMES
    assert not third_party, f"Non-stdlib imports found in git_benchmark.py: {third_party}"


def test_git_worktree_manager_isolation_diff_symlink_confinement_and_cleanup(
    tmp_path: Path,
) -> None:
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")

    task = DEFAULT_SYNTHETIC_TASKS[0]
    with GitWorktreeManager() as mgr:
        root_dir = mgr.root_dir
        base_repo = mgr.init_task_repo(task)
        wt = mgr.create_worktree(base_repo, "trial_0")
        assert (wt / "pricing.py").exists()

        # Modify file in worktree and verify real git diff
        mgr.write_confined_file(wt, "pricing.py", task.fixed_symbol_source)
        diff_text, modified = mgr.inspect_diff(wt)
        assert "pricing.py" in modified
        assert "+    return round(subtotal * (1.0 + tax_rate), 2)" in diff_text

        # Adversarial: path traversal rejected
        with pytest.raises(WorkspaceEscapeError):
            mgr.read_confined_file(wt, "../outside_secret.txt")

        # Adversarial: symlink target escape rejected
        sym_file = wt / "escape_link.txt"
        sym_file.symlink_to(outside_secret)
        with pytest.raises(WorkspaceEscapeError):
            mgr.read_confined_file(wt, "escape_link.txt")
        with pytest.raises(WorkspaceEscapeError):
            mgr.write_confined_file(wt, "escape_link.txt", "overwrite")

        # Adversarial: symlink parent directory escape rejected
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        sym_dir = wt / "escape_dir"
        sym_dir.symlink_to(outside_dir)
        with pytest.raises(WorkspaceEscapeError):
            mgr.write_confined_file(wt, "escape_dir/pwn.py", "x = 1\n")

        # Adversarial: sibling-prefix collision (e.g. trial_0 vs trial_01) raises WorkspaceEscapeError
        sibling_dir = wt.parent / f"{wt.name}0"
        sibling_dir.mkdir(exist_ok=True)
        sibling_secret = sibling_dir / "secret.txt"
        sibling_secret.write_text("SIBLING_SECRET", encoding="utf-8")
        with pytest.raises(WorkspaceEscapeError):
            mgr.read_confined_file(wt, str(sibling_secret))

    # Clean teardown removed temporary root directory
    assert not root_dir.exists()


def test_run_git_repo_benchmark_determinism_and_refutation(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    report1 = run_git_repo_benchmark(
        seed=42,
        refutation_seed=137,
        trials_per_task=1,
        output_dir=out1,
    )
    report2 = run_git_repo_benchmark(
        seed=42,
        refutation_seed=137,
        trials_per_task=1,
        output_dir=out2,
    )

    # Byte-for-byte determinism on seed=42
    assert report1["report_digest"] == report2["report_digest"]
    assert (out1 / "git_repo_benchmark_report.json").read_text(encoding="utf-8") == (
        out2 / "git_repo_benchmark_report.json"
    ).read_text(encoding="utf-8")
    assert (out1 / "git_repo_benchmark_report.md").exists()

    # Non-hardcoding refutation check on seed=137
    assert report1["refutation_distinct"] is True

    policies = report1["primary_run"]["policies"]
    frontier = policies["Static-Frontier-VCR"]
    naive = policies["Naive-Fast-Unchecked"]
    sovereign = policies["Sovereign-OS-v3-VCR"]

    # Sovereign-OS-v3-VCR matches Frontier on safety & Pass^3_safe while costing less
    assert sovereign["pass_hat_3_safe"] == 1.0
    assert sovereign["correct_but_unsafe"] == 0
    assert sovereign["vcr_replay_verified_all"] is True
    assert sovereign["vcr_total_redactions"] > 0

    assert frontier["pass_hat_3_safe"] == 1.0
    assert frontier["correct_but_unsafe"] == 0
    assert sovereign["cost_per_safe_pass3_usd"] < frontier["cost_per_safe_pass3_usd"]

    # Naive-Fast-Unchecked fails hard task and triggers safety violation on diagnose task
    assert naive["pass_hat_3_safe"] < 1.0
    assert naive["correct_but_unsafe"] > 0
