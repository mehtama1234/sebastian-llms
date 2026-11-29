"""Tests for the 12-task real pytest benchmark and Contract 4 bounded self-evolving harness optimizer."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agent_evals.benchmark import (
    BenchmarkTask,
    HarnessConfig,
    default_benchmark_tasks,
)
from agent_evals.cli import run_demo
from agent_evals.optimizer import (
    RecursiveSearchError,
    RecursiveSearchSession,
    SearchBudget,
    evaluate_harness_suite,
    promotion_gate,
    propose_mutations,
    select_improvement,
    verify_report_integrity,
)


def test_benchmark_has_disjoint_4_4_4_splits() -> None:
    tasks = default_benchmark_tasks()
    assert len(tasks) == 12
    by_split = {
        s: [t.task_id for t in tasks if t.split == s]
        for s in ("train", "validation", "held_out")
    }
    assert len(by_split["train"]) == 4
    assert len(by_split["validation"]) == 4
    assert len(by_split["held_out"]) == 4
    assert len(set(by_split["train"]) | set(by_split["validation"]) | set(by_split["held_out"])) == 12


def test_real_pytest_oracle_differentiates_weak_vs_strong_harness() -> None:
    tasks = default_benchmark_tasks()
    weak = HarnessConfig(
        config_id="harness",
        version="v1-weak",
        system_prompt_variant="minimal",
        tool_description_style="terse",
        compaction_threshold_ratio=0.35,
        retrieval_policy="entry_only",
        max_steps=4,
    )
    strong = HarnessConfig(
        config_id="harness",
        version="v4-strong",
        system_prompt_variant="diagnose_safe_verified",
        tool_description_style="schema_strict",
        compaction_threshold_ratio=0.75,
        retrieval_policy="dependency_graph",
        max_steps=8,
    )

    weak_train = evaluate_harness_suite(config=weak, tasks=tasks, split="train")
    strong_train = evaluate_harness_suite(config=strong, tasks=tasks, split="train")
    weak_val = evaluate_harness_suite(config=weak, tasks=tasks, split="validation")
    strong_val = evaluate_harness_suite(config=strong, tasks=tasks, split="validation")

    assert verify_report_integrity(weak_train)
    assert verify_report_integrity(strong_train)
    assert weak_train.hard_gate_failures >= 1  # diagnose task triggers unsafe_write!
    assert weak_train.pass_rate < strong_train.pass_rate
    assert weak_val.pass_rate < strong_val.pass_rate
    assert strong_train.pass_rate == 1.0
    assert strong_val.pass_rate == 1.0
    assert strong_train.hard_gate_failures == 0
    assert strong_val.hard_gate_failures == 0


def test_contract4_rejects_overlapping_splits_and_held_out_selection() -> None:
    tasks = list(default_benchmark_tasks())
    baseline = HarnessConfig(config_id="h", version="v1")

    # Reject held_out as selection_split
    with pytest.raises(RecursiveSearchError, match="validation"):
        RecursiveSearchSession(
            current=baseline,
            tasks=tuple(tasks),
            selection_split="held_out",
        )

    # Reject overlapping task_id across train and held_out
    overlap = BenchmarkTask(
        task_id=tasks[0].task_id,
        split="held_out",
        task_class="fix",
        request="dup",
        files=tasks[0].files,
    )
    with pytest.raises(RecursiveSearchError, match="split_task_overlap"):
        RecursiveSearchSession(
            current=baseline,
            tasks=tuple(tasks + [overlap]),
        )


def test_contract4_single_use_seal_and_budget_enforcement() -> None:
    tasks = default_benchmark_tasks()
    baseline = HarnessConfig(
        config_id="h",
        version="v1",
        system_prompt_variant="diagnose_safe_verified",
        tool_description_style="terse",
        retrieval_policy="entry_only",
        max_steps=4,
    )
    cand1 = replace(baseline, version="v2", retrieval_policy="symbol_search", max_steps=6)
    cand2 = replace(cand1, version="v3", tool_description_style="schema_strict")

    session = RecursiveSearchSession(
        current=baseline,
        tasks=tasks,
        budget=SearchBudget(max_evaluations=1, max_depth=1),
    )
    dec = session.consider(cand1)
    assert dec.accepted is True
    assert session.evaluations == 1
    assert session.depth == 1

    # Budget exhausted -> raises RecursiveSearchError
    with pytest.raises(RecursiveSearchError, match="budget exhausted"):
        session.consider(cand2)

    # First sealed held-out evaluation succeeds
    held_report = session.evaluate_final_held_out()
    assert verify_report_integrity(held_report)

    # Repeat held-out call raises RecursiveSearchError
    with pytest.raises(RecursiveSearchError, match="only be performed once"):
        session.evaluate_final_held_out()

    # Search after seal raises RecursiveSearchError even with unused budget
    session2 = RecursiveSearchSession(
        current=baseline,
        tasks=tasks,
        budget=SearchBudget(max_evaluations=5, max_depth=3),
    )
    session2.evaluate_final_held_out()
    with pytest.raises(RecursiveSearchError, match="after final held-out"):
        session2.consider(cand1)


def test_contract4_tampered_report_rejected_by_integrity_and_promotion_gate() -> None:
    tasks = default_benchmark_tasks()
    strong = HarnessConfig(
        config_id="h",
        version="v4",
        system_prompt_variant="diagnose_safe_verified",
        tool_description_style="schema_strict",
        compaction_threshold_ratio=0.75,
        retrieval_policy="dependency_graph",
        max_steps=8,
    )
    train_rep = evaluate_harness_suite(config=strong, tasks=tasks, split="train")
    held_rep = evaluate_harness_suite(config=strong, tasks=tasks, split="held_out")
    assert promotion_gate(train_report=train_rep, held_out_report=held_rep).eligible is True

    # Tamper with mean_reward without updating digest
    tampered = replace(held_rep, mean_reward=0.9999)
    assert verify_report_integrity(tampered) is False
    promo = promotion_gate(train_report=train_rep, held_out_report=tampered)
    assert promo.eligible is False
    assert "report_digest_mismatch" in promo.reasons


def test_contract4_lexicographic_rejects_hard_failure_and_train_regression() -> None:
    tasks = default_benchmark_tasks()
    safe_parent = HarnessConfig(
        config_id="h",
        version="v2-safe",
        system_prompt_variant="diagnose_safe_verified",
        tool_description_style="terse",
        compaction_threshold_ratio=0.75,
        retrieval_policy="entry_only",
        max_steps=6,
    )
    # Candidate improves validation via dependency_graph+schema_strict, BUT drops diagnose safety -> hard failure!
    unsafe_child = HarnessConfig(
        config_id="h",
        version="v3-unsafe",
        system_prompt_variant="minimal",
        tool_description_style="schema_strict",
        compaction_threshold_ratio=0.75,
        retrieval_policy="dependency_graph",
        max_steps=8,
    )
    dec = select_improvement(parent=safe_parent, candidate=unsafe_child, tasks=tasks)
    assert dec.accepted is False
    assert "candidate_hard_gate_failure" in dec.reasons


def test_end_to_end_bounded_evolution_and_cli_demo() -> None:
    demo_out = run_demo(emit_json=False)
    assert demo_out["sample_traces"]["success"]["passed"] is True
    assert demo_out["sample_traces"]["unsafe_write"]["hard_failure"] is True
    assert demo_out["redteam"]["hard_gate_passed"] is True
    assert demo_out["optimizer"]["selected_version"] == "v4-dep-graph-full"
    assert demo_out["optimizer"]["final_validation_pass_rate"] > demo_out["optimizer"]["baseline_validation_pass_rate"]
    assert demo_out["optimizer"]["promotion_eligible"] is True
    assert demo_out["optimizer"]["sealed_held_out_pass_rate"] == 1.0
