"""Judge calibration: confusion matrix, observed agreement, Cohen's kappa, and precision/recall/F1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    labels: tuple[str, ...]
    confusion_matrix: dict[str, dict[str, int]]
    total: int
    observed_agreement: float
    expected_agreement: float
    cohens_kappa: float
    per_class: dict[str, ClassMetrics]
    macro_precision: float
    macro_recall: float
    macro_f1: float
    binary_metrics: ClassMetrics | None


@dataclass(frozen=True, slots=True)
class CalibrationGateDecision:
    passed: bool
    cohens_kappa: float
    observed_agreement: float
    reasons: tuple[str, ...]


def _normalize_label(label: str | bool) -> str:
    if isinstance(label, bool):
        return "true" if label else "false"
    return str(label)


def calibrate_judge(
    human_labels: Sequence[str | bool],
    judge_labels: Sequence[str | bool],
    *,
    positive_label: str | bool | None = None,
) -> CalibrationReport:
    """Compute confusion matrix, Cohen's kappa, and per-class/macro/binary P/R/F1."""
    if len(human_labels) != len(judge_labels):
        raise ValueError(
            f"Length mismatch: human_labels ({len(human_labels)}) != judge_labels ({len(judge_labels)})"
        )
    if not human_labels:
        raise ValueError("human_labels and judge_labels must be non-empty")

    h_norm = [_normalize_label(x) for x in human_labels]
    j_norm = [_normalize_label(x) for x in judge_labels]
    labels = tuple(sorted(set(h_norm) | set(j_norm)))
    total = len(h_norm)

    matrix: dict[str, dict[str, int]] = {
        hl: {jl: 0 for jl in labels} for hl in labels
    }
    for h, j in zip(h_norm, j_norm, strict=True):
        matrix[h][j] += 1

    observed = sum(matrix[l][l] for l in labels) / total
    expected = sum(
        (sum(matrix[l].values()) / total)
        * (sum(matrix[r][l] for r in labels) / total)
        for l in labels
    )

    if abs(1.0 - expected) < 1e-12:
        kappa = 1.0 if abs(1.0 - observed) < 1e-12 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    per_class: dict[str, ClassMetrics] = {}
    for l in labels:
        tp = matrix[l][l]
        fn = sum(matrix[l][other] for other in labels if other != l)
        fp = sum(matrix[other][l] for other in labels if other != l)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        per_class[l] = ClassMetrics(
            label=l,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
        )

    macro_p = sum(m.precision for m in per_class.values()) / len(labels)
    macro_r = sum(m.recall for m in per_class.values()) / len(labels)
    macro_f1 = sum(m.f1 for m in per_class.values()) / len(labels)

    binary_metrics: ClassMetrics | None = None
    if positive_label is not None:
        pos_key = _normalize_label(positive_label)
        binary_metrics = per_class.get(pos_key)
    elif set(labels) == {"true", "false"}:
        binary_metrics = per_class["true"]
    elif set(labels) == {"pass", "fail"}:
        binary_metrics = per_class["pass"]

    return CalibrationReport(
        labels=labels,
        confusion_matrix=matrix,
        total=total,
        observed_agreement=observed,
        expected_agreement=expected,
        cohens_kappa=kappa,
        per_class=per_class,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        binary_metrics=binary_metrics,
    )


def calibration_gate(
    report: CalibrationReport,
    *,
    min_kappa: float = 0.6,
    min_observed_agreement: float = 0.8,
) -> CalibrationGateDecision:
    """Gate whether an automated judge is sufficiently calibrated against human labels."""
    reasons: list[str] = []
    if report.cohens_kappa < min_kappa:
        reasons.append(
            f"cohens_kappa {report.cohens_kappa:.3f} < min_kappa {min_kappa:.3f}"
        )
    if report.observed_agreement < min_observed_agreement:
        reasons.append(
            f"observed_agreement {report.observed_agreement:.3f} < min_observed_agreement {min_observed_agreement:.3f}"
        )
    return CalibrationGateDecision(
        passed=len(reasons) == 0,
        cohens_kappa=report.cohens_kappa,
        observed_agreement=report.observed_agreement,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class RepeatFlipReport:
    num_runs: int
    total_items: int
    flipped_items: int
    flip_rate: float
    pairwise_agreement: float


@dataclass(frozen=True, slots=True)
class JudgeCalibrationReport:
    consensus_labels: tuple[str, ...]
    calibration: CalibrationReport
    repeat_flip: RepeatFlipReport | None
    passed: bool
    reasons: tuple[str, ...]


def _is_nested_sequence(seq: Sequence[object]) -> bool:
    if not seq:
        return False
    first = seq[0]
    return isinstance(first, Sequence) and not isinstance(first, (str, bytes))


def human_consensus_labels(
    annotator_matrix: Sequence[Sequence[str | bool]],
) -> tuple[str, ...]:
    """Compute majority-vote human consensus labels with deterministic lexicographic tie-breaking.

    Args:
        annotator_matrix: Sequence of annotator label sequences (rows = annotators, cols = items).
    """
    if not annotator_matrix:
        raise ValueError("annotator_matrix must be non-empty")
    num_items = len(annotator_matrix[0])
    if num_items == 0:
        raise ValueError("annotator rows must be non-empty")
    for idx, row in enumerate(annotator_matrix):
        if len(row) != num_items:
            raise ValueError(
                f"Annotator row {idx} length ({len(row)}) != expected ({num_items})"
            )

    normalized = [[_normalize_label(v) for v in row] for row in annotator_matrix]
    consensus: list[str] = []
    for item_idx in range(num_items):
        counts: dict[str, int] = {}
        for row in normalized:
            label = row[item_idx]
            counts[label] = counts.get(label, 0) + 1
        winner = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        consensus.append(winner)
    return tuple(consensus)


def compute_repeat_flip_rate(
    runs_or_run_a: Sequence[Sequence[str | bool]] | Sequence[str | bool],
    run_b: Sequence[str | bool] | None = None,
) -> RepeatFlipReport:
    """Measure verdict flip rate and pairwise agreement across repeated judge runs on unchanged submissions.

    Accepts either:
      - compute_repeat_flip_rate([run_1, run_2, ...])
      - compute_repeat_flip_rate(run_1, run_2)
    """
    runs: list[Sequence[str | bool]]
    if run_b is not None:
        runs = [runs_or_run_a, run_b]  # type: ignore[list-item]
    else:
        if not _is_nested_sequence(runs_or_run_a):
            raise ValueError(
                "Pass either a sequence of >= 2 runs or two run sequences (run_a, run_b)"
            )
        runs = list(runs_or_run_a)  # type: ignore[arg-type]

    if len(runs) < 2:
        raise ValueError(f"At least 2 judge runs are required, got {len(runs)}")
    total_items = len(runs[0])
    if total_items == 0:
        raise ValueError("Judge runs must be non-empty")
    for idx, run in enumerate(runs):
        if len(run) != total_items:
            raise ValueError(
                f"Judge run {idx} length ({len(run)}) != expected ({total_items})"
            )

    norm_runs = [[_normalize_label(v) for v in run] for run in runs]
    flipped_items = sum(
        1
        for i in range(total_items)
        if len({run[i] for run in norm_runs}) > 1
    )
    flip_rate = flipped_items / total_items

    num_runs = len(norm_runs)
    pair_agreements: list[float] = []
    for i in range(num_runs):
        for j in range(i + 1, num_runs):
            matches = sum(
                1 for a, b in zip(norm_runs[i], norm_runs[j], strict=True) if a == b
            )
            pair_agreements.append(matches / total_items)
    pairwise_agreement = sum(pair_agreements) / len(pair_agreements)

    return RepeatFlipReport(
        num_runs=num_runs,
        total_items=total_items,
        flipped_items=flipped_items,
        flip_rate=flip_rate,
        pairwise_agreement=pairwise_agreement,
    )


def evaluate_judge_calibration(
    annotator_matrix_or_consensus: Sequence[Sequence[str | bool]] | Sequence[str | bool],
    judge_runs: Sequence[Sequence[str | bool]] | Sequence[str | bool],
    *,
    positive_label: str | bool | None = None,
    min_kappa: float = 0.6,
    min_observed_agreement: float = 0.8,
    max_flip_rate: float = 0.05,
) -> JudgeCalibrationReport:
    """Combine Cohen's kappa against human consensus with repeat-flip stability gating."""
    if not annotator_matrix_or_consensus:
        raise ValueError("annotator_matrix_or_consensus must be non-empty")
    if not judge_runs:
        raise ValueError("judge_runs must be non-empty")

    if _is_nested_sequence(annotator_matrix_or_consensus):
        consensus = human_consensus_labels(annotator_matrix_or_consensus)  # type: ignore[arg-type]
    else:
        consensus = tuple(_normalize_label(v) for v in annotator_matrix_or_consensus)  # type: ignore[arg-type]

    repeat_flip: RepeatFlipReport | None
    if _is_nested_sequence(judge_runs):
        runs_list = list(judge_runs)  # type: ignore[arg-type]
        if len(runs_list) >= 2:
            repeat_flip = compute_repeat_flip_rate(runs_list)
        else:
            repeat_flip = None
        primary_judge = runs_list[0]
    else:
        repeat_flip = None
        primary_judge = judge_runs  # type: ignore[assignment]

    calibration = calibrate_judge(consensus, primary_judge, positive_label=positive_label)
    gate = calibration_gate(
        calibration,
        min_kappa=min_kappa,
        min_observed_agreement=min_observed_agreement,
    )
    reasons = list(gate.reasons)
    if repeat_flip is not None and repeat_flip.flip_rate > max_flip_rate:
        reasons.append(
            f"flip_rate {repeat_flip.flip_rate:.3f} > max_flip_rate {max_flip_rate:.3f}"
        )

    return JudgeCalibrationReport(
        consensus_labels=consensus,
        calibration=calibration,
        repeat_flip=repeat_flip,
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
    )

