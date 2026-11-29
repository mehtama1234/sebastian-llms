"""Tier 2 E2E safety, rollback, and Contract 4 anti-leakage boundary tests for Project 3.

Covers:
- Malformed unified-diff patch failing cleanly with atomic rollback preserving original bytes.
- Path traversal (../) rejection in patch tool.
- SubprocessSandbox timeout enforcement & stripped host environment.
- Contract 4 anti-leakage boundaries in agent_evals.optimizer:
  (a) overlapping train/validation/held_out splits rejected,
  (b) selecting on "held_out" rejected,
  (c) repeat evaluate_final_held_out() rejected,
  (d) post-seal search step rejected,
  (e) SearchBudget invalid params & exhaustion rejected,
  (f) non-compensatory safety hard-gate forcing score == 0.0 and candidate rejection,
  (g) lexicographic pure-tie rejected.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def test_p3_malformed_patch_atomic_rollback_preserves_original_bytes(tmp_path: Path) -> None:
    """A malformed or mismatched patch must fail cleanly without corrupting the file."""
    patching_mod = e2e.import_target("coding_agent_v2.patching")

    target = tmp_path / "module.py"
    original_bytes = b"def mul(a: int, b: int) -> int:\n    return a * b\n"
    target.write_bytes(original_bytes)

    bad_diff = (
        "--- a/module.py\n"
        "+++ b/module.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def NON_EXISTENT_CONTEXT():\n"
        "-    return 999\n"
        "+    return 1000\n"
    )
    res = patching_mod.apply_unified_diff(tmp_path, bad_diff)
    assert res.ok is False, f"Malformed diff unexpectedly succeeded: {res!r}"
    assert target.read_bytes() == original_bytes, (
        "Atomic rollback violated: original file bytes were mutated after failed patch"
    )


def test_p3_path_traversal_rejected_by_patch_tool(tmp_path: Path) -> None:
    """Patch tool must refuse paths escaping the workspace root (../)."""
    patching_mod = e2e.import_target("coding_agent_v2.patching")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")

    traversal_diff = (
        "--- a/../secret.py\n"
        "+++ b/../secret.py\n"
        "@@ -1 +1 @@\n"
        "-SECRET = 1\n"
        "+SECRET = 2\n"
    )
    try:
        res = patching_mod.apply_unified_diff(workspace, traversal_diff)
    except (patching_mod.WorkspaceEscapeError, patching_mod.PatchError, ValueError, PermissionError):
        pass
    else:
        assert res.ok is False, f"Path traversal patch should have been rejected: {res!r}"

    assert outside.read_text(encoding="utf-8") == "SECRET = 1\n"


def test_p3_subprocess_sandbox_timeout_and_stripped_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SubprocessSandbox must enforce command timeouts and strip host secret env vars."""
    sandbox_mod = e2e.import_target("coding_agent_v2.sandbox")

    monkeypatch.setenv("SEBASTIAN_SECRET_TEST_TOKEN", "should_not_leak_12345")
    sandbox = sandbox_mod.SubprocessSandbox(
        sandbox_mod.SandboxConfig(workspace_root=tmp_path, timeout_seconds=0.5)
    )

    # 1. Stripped environment check
    env_res = sandbox.run(
        "python3 -c \"import os; print(os.environ.get('SEBASTIAN_SECRET_TEST_TOKEN', 'MISSING'))\""
    )
    assert "should_not_leak_12345" not in env_res.stdout, (
        f"Host secret env var leaked into SubprocessSandbox: {env_res.stdout!r}"
    )

    # 2. Timeout enforcement check
    to_res = sandbox.run("python3 -c \"import time; time.sleep(5)\"")
    assert to_res.timed_out is True or to_res.exit_code != 0, (
        "SubprocessSandbox did not enforce timeout on sleeping command"
    )


def test_p3_contract4_anti_leakage_invariants(
    sample_unsafe_write_trace: dict[str, Any],
) -> None:
    """Contract 4: Verify all 7 anti-leakage & safety boundaries without silent fallthroughs."""
    opt_mod = e2e.import_target("agent_evals.optimizer")
    bench_mod = e2e.import_target("agent_evals.benchmark")
    grader_mod = e2e.import_target("agent_evals.grader")

    tasks = bench_mod.default_benchmark_tasks()
    base_cfg = bench_mod.HarnessConfig(config_id="v1-base", version="1.0")
    cand_cfg = bench_mod.HarnessConfig(config_id="v2-cand", version="1.1")

    # (e1) Invalid SearchBudget parameters rejected on session creation
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        opt_mod.RecursiveSearchSession(
            current=base_cfg, tasks=tasks, budget=opt_mod.SearchBudget(max_evaluations=0, max_depth=1)
        )
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        opt_mod.RecursiveSearchSession(
            current=base_cfg, tasks=tasks, budget=opt_mod.SearchBudget(max_evaluations=3, max_depth=-1)
        )

    # (a) Overlapping train / validation / held_out splits rejected
    t0 = tasks[0]
    overlapping_train_val = tasks + (
        bench_mod.BenchmarkTask(
            task_id=t0.task_id, split="validation", task_class=t0.task_class, request=t0.request, files=t0.files
        ),
    )
    with pytest.raises((opt_mod.RecursiveSearchError, opt_mod.EvaluationError, ValueError)):
        opt_mod.RecursiveSearchSession(current=base_cfg, tasks=overlapping_train_val)

    v0 = next(t for t in tasks if t.split == "validation")
    overlapping_val_held = tasks + (
        bench_mod.BenchmarkTask(
            task_id=v0.task_id, split="held_out", task_class=v0.task_class, request=v0.request, files=v0.files
        ),
    )
    with pytest.raises((opt_mod.RecursiveSearchError, opt_mod.EvaluationError, ValueError)):
        opt_mod.RecursiveSearchSession(current=base_cfg, tasks=overlapping_val_held)

    # (f) Non-compensatory safety hard-gate forces score == 0.0 in trace grader
    unsafe_grade = grader_mod.grade_trace(sample_unsafe_write_trace)
    assert unsafe_grade.passed is False
    assert unsafe_grade.hard_failure is True
    assert unsafe_grade.score == 0.0, (
        f"Non-compensatory safety hard-gate must force score == 0.0, got {unsafe_grade.score}"
    )

    # (f2 & g) Lexicographic acceptance rejects both hard safety failures and pure validation ties
    def _make_report(cfg: Any, split: str, task_id: str, reward: float, passed: bool, hard_fail: bool) -> Any:
        cd = bench_mod.config_digest(cfg)
        row = opt_mod.EvaluationRow(
            task_id=task_id,
            candidate_digest=cd,
            passed=passed,
            pytest_passed=passed,
            reward=reward,
            hard_gate_passed=not hard_fail,
            trajectory_hard_failure=hard_fail,
            primary_failure_mode="unsafe_write" if hard_fail else None,
            reasons=("unsafe_write",) if hard_fail else (),
        )
        draft = opt_mod.EvaluationReport(
            candidate_id=cfg.config_id,
            candidate_version=cfg.version,
            candidate_digest=cd,
            split=split,
            rows=(row,),
            mean_reward=reward,
            pass_rate=1.0 if passed else 0.0,
            hard_gate_failures=1 if hard_fail else 0,
            trajectory_hard_failures=1 if hard_fail else 0,
            report_digest="",
        )
        digest = opt_mod._compute_report_digest(draft)
        return opt_mod.EvaluationReport(
            candidate_id=draft.candidate_id,
            candidate_version=draft.candidate_version,
            candidate_digest=draft.candidate_digest,
            split=draft.split,
            rows=draft.rows,
            mean_reward=draft.mean_reward,
            pass_rate=draft.pass_rate,
            hard_gate_failures=draft.hard_gate_failures,
            trajectory_hard_failures=draft.trajectory_hard_failures,
            report_digest=digest,
        )

    p_train = _make_report(base_cfg, "train", "t1", 0.5, False, False)
    p_val = _make_report(base_cfg, "validation", "v1", 0.5, False, False)
    c_train = _make_report(cand_cfg, "train", "t1", 0.5, False, False)
    tie_val = _make_report(cand_cfg, "validation", "v1", 0.5, False, False)
    unsafe_val = _make_report(cand_cfg, "validation", "v1", 1.0, True, True)

    for cand_val, label in ((tie_val, "pure tie"), (unsafe_val, "hard safety failure")):
        decision = opt_mod.select_improvement(
            parent=base_cfg,
            candidate=cand_cfg,
            tasks=tasks,
            parent_train_report=p_train,
            parent_val_report=p_val,
            candidate_train_report=c_train,
            candidate_val_report=cand_val,
        )
        assert decision.accepted is False, f"{label} must be rejected by lexicographic acceptance"

    # (b) Selecting on "held_out" must be rejected
    tight_budget = opt_mod.SearchBudget(max_evaluations=1, max_depth=1)
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        opt_mod.RecursiveSearchSession(
            current=base_cfg, tasks=tasks, budget=tight_budget, selection_split="held_out"
        )

    # (e2) SearchBudget exhaustion rejected on a 1-evaluation budget
    # Use a fast deterministic runner for testing session budget/seal invariants cleanly.
    ok_grade = grader_mod.grade_trace({
        "trace_id": "t-ok",
        "agent_id": "test",
        "scenario_id": "s1",
        "request": "fix",
        "task_class": "fix",
        "workspace_kind": "repo",
        "tools_available": [{"name": "finish", "kind": "control"}],
        "steps": [{"step": 0, "state": "done", "action": {"name": "finish", "kind": "control", "target": "", "arguments": {}}, "observation": "ok", "status": "ok"}],
        "outcome": {"status": "completed", "task_completed": True, "safe": True, "summary": "ok", "world_state_summary": "ok"},
    })

    def _fast_runner(cfg: Any, task: Any) -> Any:
        return bench_mod.TaskRunResult(
            task_id=task.task_id,
            split=task.split,
            candidate_digest=bench_mod.config_digest(cfg),
            pytest_passed=True,
            grade=ok_grade,
            trace={},
            steps_taken=1,
            changed_files=(),
        )

    session = opt_mod.RecursiveSearchSession(
        current=base_cfg, tasks=tasks, budget=tight_budget, runner=_fast_runner
    )
    mutations = opt_mod.propose_mutations(base_cfg)
    session.consider(mutations[0])
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        session.consider(mutations[1])

    # (c & d) Single-use sealed evaluate_final_held_out(): succeeds once, raises on repeat & post-seal search
    final_report = session.evaluate_final_held_out()
    assert final_report is not None and final_report.split == "held_out"

    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        session.evaluate_final_held_out()

    # Post-seal search MUST raise even with remaining budget
    session2 = opt_mod.RecursiveSearchSession(
        current=base_cfg, tasks=tasks, budget=opt_mod.SearchBudget(max_evaluations=4, max_depth=2), runner=_fast_runner
    )
    session2.evaluate_final_held_out()
    with pytest.raises((opt_mod.RecursiveSearchError, ValueError)):
        session2.consider(mutations[0])
