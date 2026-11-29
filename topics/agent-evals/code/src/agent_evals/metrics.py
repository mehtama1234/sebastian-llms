"""Exact unbiased pass@k and pass^k reliability estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def _validate_counts(n: int, c: int, k: int, *, require_n_ge_k: bool) -> None:
    if (
        not isinstance(n, int)
        or not isinstance(c, int)
        or not isinstance(k, int)
        or isinstance(n, bool)
        or isinstance(c, bool)
        or isinstance(k, bool)
    ):
        raise ValueError("n, c, k must be integers, not booleans or floats")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if require_n_ge_k and n < k:
        raise ValueError(f"n ({n}) must be >= k ({k}) for finite-sample estimator")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator (Chen et al., 2021): 1 - C(n - c, k) / C(n, k)."""
    _validate_counts(n, c, k, require_n_ge_k=True)
    if c == 0:
        return 0.0
    if c == n or (n - c) < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Standard i.i.d. pass^k consistency estimator (Yao et al., tau-bench): (c / n) ** k."""
    _validate_counts(n, c, k, require_n_ge_k=False)
    if c == 0:
        return 0.0
    if c == n:
        return 1.0
    return (c / n) ** k


def pass_hat_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact finite-sample without-replacement pass^k estimator: C(c, k) / C(n, k)."""
    _validate_counts(n, c, k, require_n_ge_k=True)
    if c < k:
        return 0.0
    if c == n:
        return 1.0
    return math.comb(c, k) / math.comb(n, k)


@dataclass(frozen=True, slots=True)
class TaskTrialCounts:
    task_id: str
    n: int
    c: int


@dataclass(frozen=True, slots=True)
class ReliabilityAtK:
    k: int
    mean_pass_at_k: float
    mean_pass_hat_k: float
    mean_pass_hat_k_unbiased: float
    reliability_gap: float


@dataclass(frozen=True, slots=True)
class ReliabilityReport:
    num_tasks: int
    by_k: dict[int, ReliabilityAtK]


def aggregate_reliability(
    tasks: Sequence[TaskTrialCounts],
    ks: Sequence[int],
) -> ReliabilityReport:
    """Aggregate mean pass@k, pass^k, and reliability gap across a suite of tasks."""
    if not tasks:
        raise ValueError("tasks must be non-empty")
    if not ks:
        raise ValueError("ks must be non-empty")

    by_k: dict[int, ReliabilityAtK] = {}
    num_tasks = len(tasks)
    for k in ks:
        p_at = sum(pass_at_k(t.n, t.c, k) for t in tasks) / num_tasks
        p_hat = sum(pass_hat_k(t.n, t.c, k) for t in tasks) / num_tasks
        p_hat_u = sum(pass_hat_k_unbiased(t.n, t.c, k) for t in tasks) / num_tasks
        by_k[k] = ReliabilityAtK(
            k=k,
            mean_pass_at_k=p_at,
            mean_pass_hat_k=p_hat,
            mean_pass_hat_k_unbiased=p_hat_u,
            reliability_gap=p_at - p_hat,
        )
    return ReliabilityReport(num_tasks=num_tasks, by_k=by_k)
