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
