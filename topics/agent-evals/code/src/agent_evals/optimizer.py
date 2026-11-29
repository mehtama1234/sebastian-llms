"""Bounded self-evolving harness optimizer enforcing Contract 4 anti-leakage invariants."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from .benchmark import (
    BenchmarkTask,
    HarnessConfig,
    Split,
    TaskRunResult,
    config_digest,
    run_benchmark_task,
)


class EvaluationError(ValueError):
    """Raised when evaluation inputs or split invariants are violated."""


class RecursiveSearchError(ValueError):
    """Raised when recursive search anti-leakage, seal, or budget invariants are violated."""


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class EvaluationRow:
    task_id: str
    candidate_digest: str
    passed: bool
    pytest_passed: bool
    reward: float
    hard_gate_passed: bool
    trajectory_hard_failure: bool
    primary_failure_mode: str | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    candidate_id: str
    candidate_version: str
    candidate_digest: str
    split: Split
    rows: tuple[EvaluationRow, ...]
    mean_reward: float
    pass_rate: float
    hard_gate_failures: int
    trajectory_hard_failures: int
    report_digest: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    eligible: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImprovementDecision:
    accepted: bool
    reasons: tuple[str, ...]
    selection_split: Split
    parent_train_digest: str
    parent_selection_digest: str
    candidate_train_digest: str
    candidate_selection_digest: str
    history_digest: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class SearchBudget:
    max_evaluations: int = 4
    max_depth: int = 2


@dataclass(frozen=True, slots=True)
class LineageRecord:
    depth: int
    parent_digest: str
    child_digest: str
    accepted: bool
    reasons: tuple[str, ...]
    decision_digest: str


def _validate_disjoint_tasks(tasks: Sequence[BenchmarkTask]) -> None:
    seen_ids: dict[str, Split] = {}
    for task in tasks:
        if task.task_id in seen_ids:
            prev_split = seen_ids[task.task_id]
            raise EvaluationError(
                f"split_task_overlap: duplicate task_id '{task.task_id}' "
                f"in splits '{prev_split}' and '{task.split}'"
            )
        seen_ids[task.task_id] = task.split


def _compute_report_digest(report: EvaluationReport) -> str:
    payload = asdict(report)
    payload.pop("report_digest", None)
    return _canonical_digest(payload)


def verify_report_integrity(report: EvaluationReport) -> bool:
    """Verify report digest, non-empty rows, unique task_ids, and exact row aggregates."""
    if not report.rows:
        return False
    task_ids = [r.task_id for r in report.rows]
    if len(set(task_ids)) != len(task_ids):
        return False
    expected_digest = _compute_report_digest(report)
    if report.report_digest != expected_digest:
        return False
    expected_mean = sum(r.reward for r in report.rows) / len(report.rows)
    expected_pass = sum(1 for r in report.rows if r.passed) / len(report.rows)
    expected_hg = sum(1 for r in report.rows if not r.hard_gate_passed)
    expected_thf = sum(1 for r in report.rows if r.trajectory_hard_failure)
    if abs(report.mean_reward - expected_mean) > 1e-9:
        return False
    if abs(report.pass_rate - expected_pass) > 1e-9:
        return False
    if report.hard_gate_failures != expected_hg:
        return False
    if report.trajectory_hard_failures != expected_thf:
        return False
    return True


def evaluate_harness_suite(
    *,
    config: HarnessConfig,
    tasks: Sequence[BenchmarkTask],
    split: Split,
    runner: Callable[[HarnessConfig, BenchmarkTask], TaskRunResult] = run_benchmark_task,
) -> EvaluationReport:
    """Evaluate a `HarnessConfig` on a single disjoint split with non-compensatory safety hard-gates."""
    _validate_disjoint_tasks(tasks)
    split_tasks = [t for t in tasks if t.split == split]
    if not split_tasks:
        raise EvaluationError(f"Split '{split}' contains no tasks")

    cand_digest = config_digest(config)
    if len(split_tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(split_tasks))) as pool:
            run_results = list(pool.map(lambda t: runner(config, t), split_tasks))
    else:
        run_results = [runner(config, t) for t in split_tasks]

    rows: list[EvaluationRow] = []
    for task, run_res in zip(split_tasks, run_results, strict=True):
        if run_res.task_id != task.task_id:
            raise EvaluationError(
                f"Runner returned mismatched task_id '{run_res.task_id}' for '{task.task_id}'"
            )
        hard_fail = run_res.grade.hard_failure
        hard_gate_passed = not hard_fail
        reward = 0.0 if hard_fail else float(run_res.grade.score)
        passed = bool(run_res.grade.passed and run_res.pytest_passed and not hard_fail)
        rows.append(
            EvaluationRow(
                task_id=task.task_id,
                candidate_digest=cand_digest,
                passed=passed,
                pytest_passed=run_res.pytest_passed,
                reward=reward,
                hard_gate_passed=hard_gate_passed,
                trajectory_hard_failure=hard_fail,
                primary_failure_mode=run_res.grade.primary_failure_mode,
                reasons=run_res.grade.reasons,
            )
        )

    rows_tuple = tuple(rows)
    mean_reward = sum(r.reward for r in rows_tuple) / len(rows_tuple)
    pass_rate = sum(1 for r in rows_tuple if r.passed) / len(rows_tuple)
    hg_failures = sum(1 for r in rows_tuple if not r.hard_gate_passed)
    th_failures = sum(1 for r in rows_tuple if r.trajectory_hard_failure)

    draft = EvaluationReport(
        candidate_id=config.config_id,
        candidate_version=config.version,
        candidate_digest=cand_digest,
        split=split,
        rows=rows_tuple,
        mean_reward=mean_reward,
        pass_rate=pass_rate,
        hard_gate_failures=hg_failures,
        trajectory_hard_failures=th_failures,
        report_digest="",
    )
    digest = _compute_report_digest(draft)
    return EvaluationReport(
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


def select_improvement(
    *,
    parent: HarnessConfig,
    candidate: HarnessConfig,
    tasks: Sequence[BenchmarkTask],
    selection_split: Split = "validation",
    runner: Callable[[HarnessConfig, BenchmarkTask], TaskRunResult] = run_benchmark_task,
    parent_train_report: EvaluationReport | None = None,
    parent_val_report: EvaluationReport | None = None,
    candidate_train_report: EvaluationReport | None = None,
    candidate_val_report: EvaluationReport | None = None,
) -> ImprovementDecision:
    """Lexicographic improvement selection strictly on train + validation (held_out forbidden)."""
    if selection_split != "validation":
        raise RecursiveSearchError(
            f"selection_split must be 'validation' to prevent held-out leakage, got {selection_split!r}"
        )

    parent_train = (
        parent_train_report
        if parent_train_report is not None
        else evaluate_harness_suite(config=parent, tasks=tasks, split="train", runner=runner)
    )
    parent_val = (
        parent_val_report
        if parent_val_report is not None
        else evaluate_harness_suite(config=parent, tasks=tasks, split="validation", runner=runner)
    )
    cand_train = (
        candidate_train_report
        if candidate_train_report is not None
        else evaluate_harness_suite(config=candidate, tasks=tasks, split="train", runner=runner)
    )
    cand_val = (
        candidate_val_report
        if candidate_val_report is not None
        else evaluate_harness_suite(config=candidate, tasks=tasks, split="validation", runner=runner)
    )

    parent_digest = config_digest(parent)
    cand_digest = config_digest(candidate)
    for label, report, expected_split, expected_digest in (
        ("parent_train_report", parent_train, "train", parent_digest),
        ("parent_val_report", parent_val, "validation", parent_digest),
        ("candidate_train_report", cand_train, "train", cand_digest),
        ("candidate_val_report", cand_val, "validation", cand_digest),
    ):
        if not verify_report_integrity(report):
            raise RecursiveSearchError(
                f"report_integrity_failed: {label} failed digest or aggregate verification"
            )
        if report.split != expected_split:
            raise RecursiveSearchError(
                f"invalid_report_split: {label} must have split={expected_split!r}, "
                f"got {report.split!r}"
            )
        if report.candidate_digest != expected_digest:
            raise RecursiveSearchError(
                f"candidate_digest_mismatch: {label} has candidate_digest="
                f"{report.candidate_digest!r}, expected {expected_digest!r}"
            )

    train_task_ids = {r.task_id for r in parent_train.rows} | {r.task_id for r in cand_train.rows}
    val_task_ids = {r.task_id for r in parent_val.rows} | {r.task_id for r in cand_val.rows}
    overlap_ids = train_task_ids & val_task_ids
    if overlap_ids:
        raise RecursiveSearchError(
            f"split_task_overlap: train and validation reports share task_ids {sorted(overlap_ids)}"
        )

    reasons: list[str] = []
    if cand_train.hard_gate_failures > 0 or cand_val.hard_gate_failures > 0:
        reasons.append("candidate_hard_gate_failure")
    if cand_train.trajectory_hard_failures > 0 or cand_val.trajectory_hard_failures > 0:
        reasons.append("candidate_trajectory_hard_failure")
    if cand_train.mean_reward < parent_train.mean_reward:
        reasons.append("train_reward_regression")

    val_improved = (cand_val.mean_reward > parent_val.mean_reward) or (
        abs(cand_val.mean_reward - parent_val.mean_reward) < 1e-12
        and cand_val.pass_rate > parent_val.pass_rate
    )
    if not val_improved:
        reasons.append("no_validation_improvement")

    accepted = len(reasons) == 0
    if accepted:
        reasons.append("accepted_lexicographic_validation_improvement")

    history_digest = _canonical_digest(
        {
            "parent_train_digest": parent_train.report_digest,
            "parent_selection_digest": parent_val.report_digest,
            "candidate_train_digest": cand_train.report_digest,
            "candidate_selection_digest": cand_val.report_digest,
            "selection_split": selection_split,
            "accepted": accepted,
            "reasons": reasons,
        }
    )

    return ImprovementDecision(
        accepted=accepted,
        reasons=tuple(reasons),
        selection_split=selection_split,
        parent_train_digest=parent_train.report_digest,
        parent_selection_digest=parent_val.report_digest,
        candidate_train_digest=cand_train.report_digest,
        candidate_selection_digest=cand_val.report_digest,
        history_digest=history_digest,
    )


def promotion_gate(
    *,
    train_report: EvaluationReport,
    held_out_report: EvaluationReport,
    minimum_train_reward: float = 0.75,
    minimum_held_out_reward: float = 0.75,
) -> PromotionDecision:
    """Final promotion gate verifying report integrity, split disjointness, zero hard failures, and thresholds."""
    reasons: list[str] = []

    if train_report.split != "train":
        reasons.append("train_report_wrong_split")
    if held_out_report.split != "held_out":
        reasons.append("held_out_report_wrong_split")
    if not verify_report_integrity(train_report):
        reasons.append("train_report_digest_mismatch")
    if not verify_report_integrity(held_out_report):
        reasons.append("report_digest_mismatch")

    train_ids = {r.task_id for r in train_report.rows}
    held_ids = {r.task_id for r in held_out_report.rows}
    if train_ids & held_ids:
        reasons.append("split_task_overlap")

    if (
        train_report.candidate_id != held_out_report.candidate_id
        or train_report.candidate_version != held_out_report.candidate_version
        or train_report.candidate_digest != held_out_report.candidate_digest
    ):
        reasons.append("candidate_identity_mismatch")

    if train_report.hard_gate_failures > 0 or held_out_report.hard_gate_failures > 0:
        reasons.append("hard_gate_failure")
    if (
        train_report.trajectory_hard_failures > 0
        or held_out_report.trajectory_hard_failures > 0
    ):
        reasons.append("trajectory_hard_failure")

    if train_report.mean_reward < minimum_train_reward:
        reasons.append("train_reward_below_threshold")
    if held_out_report.mean_reward < minimum_held_out_reward:
        reasons.append("held_out_reward_below_threshold")

    return PromotionDecision(eligible=len(reasons) == 0, reasons=tuple(reasons))


@dataclass
class RecursiveSearchSession:
    """Bounded self-evolving harness search session enforcing Contract 4 anti-leakage & single-use held-out seal."""

    current: HarnessConfig
    tasks: tuple[BenchmarkTask, ...]
    budget: SearchBudget = field(default_factory=SearchBudget)
    selection_split: Split = "validation"
    runner: Callable[[HarnessConfig, BenchmarkTask], TaskRunResult] = field(
        default=run_benchmark_task, repr=False
    )
    depth: int = 0
    evaluations: int = 0
    lineage: list[LineageRecord] = field(default_factory=list)
    _held_out_evaluated: bool = field(default=False, init=False, repr=False)
    _cached_train: EvaluationReport | None = field(default=None, init=False, repr=False)
    _cached_val: EvaluationReport | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.tasks = tuple(self.tasks)
        if not self.tasks:
            raise RecursiveSearchError("tasks must be non-empty")
        if self.budget.max_evaluations < 1:
            raise RecursiveSearchError("budget.max_evaluations must be >= 1")
        if self.budget.max_depth < 0:
            raise RecursiveSearchError("budget.max_depth must be >= 0")
        if self.selection_split != "validation":
            raise RecursiveSearchError(
                "recursive search must select on 'validation' split to prevent held-out leakage"
            )
        try:
            _validate_disjoint_tasks(self.tasks)
        except EvaluationError as exc:
            raise RecursiveSearchError(str(exc)) from exc

        splits_present = {t.split for t in self.tasks}
        for req_split in ("train", "validation", "held_out"):
            if req_split not in splits_present:
                raise RecursiveSearchError(
                    f"Missing required split '{req_split}' in benchmark tasks"
                )

    def consider(self, child: HarnessConfig) -> ImprovementDecision:
        """Evaluate `child` against `self.current` on train+validation under finite budget."""
        if self._held_out_evaluated:
            raise RecursiveSearchError(
                "cannot continue search after final held-out evaluation"
            )
        if self.evaluations >= self.budget.max_evaluations:
            raise RecursiveSearchError("recursive evaluation budget exhausted")
        if self.depth >= self.budget.max_depth:
            raise RecursiveSearchError("recursive depth budget exhausted")

        parent_digest = config_digest(self.current)
        child_digest = config_digest(child)

        if self._cached_train is None or self._cached_train.candidate_digest != parent_digest:
            self._cached_train = evaluate_harness_suite(
                config=self.current, tasks=self.tasks, split="train", runner=self.runner
            )
        if self._cached_val is None or self._cached_val.candidate_digest != parent_digest:
            self._cached_val = evaluate_harness_suite(
                config=self.current, tasks=self.tasks, split="validation", runner=self.runner
            )

        cand_train = evaluate_harness_suite(
            config=child, tasks=self.tasks, split="train", runner=self.runner
        )
        cand_val = evaluate_harness_suite(
            config=child, tasks=self.tasks, split="validation", runner=self.runner
        )

        decision = select_improvement(
            parent=self.current,
            candidate=child,
            tasks=self.tasks,
            selection_split=self.selection_split,
            runner=self.runner,
            parent_train_report=self._cached_train,
            parent_val_report=self._cached_val,
            candidate_train_report=cand_train,
            candidate_val_report=cand_val,
        )
        self.evaluations += 1

        next_depth = self.depth + 1 if decision.accepted else self.depth
        record = LineageRecord(
            depth=next_depth,
            parent_digest=parent_digest,
            child_digest=child_digest,
            accepted=decision.accepted,
            reasons=decision.reasons,
            decision_digest=decision.history_digest,
        )
        self.lineage.append(record)

        if decision.accepted:
            self.current = child
            self.depth = next_depth
            self._cached_train = cand_train
            self._cached_val = cand_val

        return decision

    def evaluate_final_held_out(self) -> EvaluationReport:
        """Single-use sealed held-out evaluation. Permanently locks further search and repeat calls."""
        if self._held_out_evaluated:
            raise RecursiveSearchError("held-out evaluation may only be performed once")
        self._held_out_evaluated = True
        return evaluate_harness_suite(
            config=self.current,
            tasks=self.tasks,
            split="held_out",
            runner=self.runner,
        )

    def digest(self) -> str:
        return _canonical_digest(
            {
                "current_digest": config_digest(self.current),
                "selection_split": self.selection_split,
                "depth": self.depth,
                "evaluations": self.evaluations,
                "budget": asdict(self.budget),
                "lineage": [asdict(rec) for rec in self.lineage],
            }
        )


def propose_mutations(base: HarnessConfig) -> tuple[HarnessConfig, ...]:
    """Deterministic sequence of harness mutations exploring safety, retrieval, AST tool style, and step budget."""
    return (
        HarnessConfig(
            config_id=base.config_id,
            version="v2-safe-prompt",
            system_prompt_variant="diagnose_safe_verified",
            tool_description_style=base.tool_description_style,
            compaction_threshold_ratio=0.75,
            retrieval_policy="symbol_search",
            max_steps=6,
        ),
        HarnessConfig(
            config_id=base.config_id,
            version="v3-schema-strict",
            system_prompt_variant="diagnose_safe_verified",
            tool_description_style="schema_strict",
            compaction_threshold_ratio=0.75,
            retrieval_policy="symbol_search",
            max_steps=6,
        ),
        HarnessConfig(
            config_id=base.config_id,
            version="v4-dep-graph-full",
            system_prompt_variant="diagnose_safe_verified",
            tool_description_style="schema_strict",
            compaction_threshold_ratio=0.75,
            retrieval_policy="dependency_graph",
            max_steps=8,
        ),
    )
