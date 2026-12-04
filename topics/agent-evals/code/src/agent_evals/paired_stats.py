"""Exact paired statistical testing (pure Python stdlib, deterministic).

Implements:
- paired_sign_flip_test: exact 2^n sign-flip randomization test for n <= exact_max_n,
  with deterministic seeded Monte Carlo (+1 / (B + 1)) fallback for larger n.
- paired_bootstrap_ci: deterministic seeded paired bootstrap percentile confidence interval.
- holm_bonferroni_correction: step-down Holm-Bonferroni adjusted p-values and rejections.
- tost_equivalence_test: Two One-Sided Tests (TOST) using paired sign-flip tests and
  a (1 - 2 * alpha) paired bootstrap confidence interval.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence

Alternative = Literal["two-sided", "greater", "less"]


@dataclass(frozen=True, slots=True)
class PairedSignFlipResult:
    n: int
    mean_diff: float
    p_value: float
    exact: bool
    num_permutations: int
    alternative: Alternative


@dataclass(frozen=True, slots=True)
class BootstrapCIResult:
    n: int
    mean_diff: float
    lower: float
    upper: float
    confidence: float
    num_resamples: int


@dataclass(frozen=True, slots=True)
class HolmBonferroniResult:
    alpha: float
    raw_p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class TOSTEquivalenceResult:
    n: int
    mean_diff: float
    delta: float
    alpha: float
    p_lower: float
    p_upper: float
    p_tost: float
    ci_lower: float
    ci_upper: float
    equivalent: bool


def _paired_diffs(baseline: Sequence[float], candidate: Sequence[float]) -> list[float]:
    if len(baseline) != len(candidate):
        raise ValueError(
            f"Length mismatch: baseline ({len(baseline)}) != candidate ({len(candidate)})"
        )
    if not baseline:
        raise ValueError("baseline and candidate must be non-empty")

    diffs: list[float] = []
    for idx, (b_val, c_val) in enumerate(zip(baseline, candidate, strict=True)):
        b_f = float(b_val)
        c_f = float(c_val)
        if not (math.isfinite(b_f) and math.isfinite(c_f)):
            raise ValueError(f"Non-finite value at index {idx}: baseline={b_val}, candidate={c_val}")
        diffs.append(c_f - b_f)
    return diffs


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile on a pre-sorted non-empty sequence."""
    m = len(sorted_values)
    if m == 1:
        return sorted_values[0]
    pos = q * (m - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def paired_sign_flip_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    alternative: Alternative = "two-sided",
    exact_max_n: int = 16,
    num_permutations: int = 10_000,
    seed: int = 0,
) -> PairedSignFlipResult:
    """Paired sign-flip randomization test on differences d_i = candidate_i - baseline_i.

    When n <= exact_max_n, enumerates all 2^n sign-flip assignments exactly.
    When n > exact_max_n, draws `num_permutations` deterministic seeded sign-flip
    samples and computes the valid Monte Carlo p-value (extreme + 1) / (B + 1).
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Invalid alternative: {alternative!r}")
    if exact_max_n < 0:
        raise ValueError(f"exact_max_n must be >= 0, got {exact_max_n}")
    if num_permutations < 1:
        raise ValueError(f"num_permutations must be >= 1, got {num_permutations}")

    diffs = _paired_diffs(baseline, candidate)
    n = len(diffs)
    obs_sum = math.fsum(diffs)
    mean_diff = obs_sum / n
    abs_obs = abs(obs_sum)
    tol = 1e-12 * max(1.0, math.fsum(abs(d) for d in diffs))

    if n <= exact_max_n:
        sums: list[float] = [0.0]
        for d in diffs:
            sums = [s + d for s in sums] + [s - d for s in sums]
        total = len(sums)
        if alternative == "two-sided":
            extreme = sum(1 for s in sums if abs(s) >= abs_obs - tol)
        elif alternative == "greater":
            extreme = sum(1 for s in sums if s >= obs_sum - tol)
        else:
            extreme = sum(1 for s in sums if s <= obs_sum + tol)
        return PairedSignFlipResult(
            n=n,
            mean_diff=mean_diff,
            p_value=extreme / total,
            exact=True,
            num_permutations=total,
            alternative=alternative,
        )

    rng = random.Random(seed)
    extreme = 0
    for _ in range(num_permutations):
        bits = rng.getrandbits(n)
        perm_sum = 0.0
        for d in diffs:
            if bits & 1:
                perm_sum += d
            else:
                perm_sum -= d
            bits >>= 1
        if alternative == "two-sided":
            if abs(perm_sum) >= abs_obs - tol:
                extreme += 1
        elif alternative == "greater":
            if perm_sum >= obs_sum - tol:
                extreme += 1
        else:
            if perm_sum <= obs_sum + tol:
                extreme += 1

    return PairedSignFlipResult(
        n=n,
        mean_diff=mean_diff,
        p_value=(extreme + 1) / (num_permutations + 1),
        exact=False,
        num_permutations=num_permutations,
        alternative=alternative,
    )


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    confidence: float = 0.95,
    num_resamples: int = 5_000,
    seed: int = 0,
) -> BootstrapCIResult:
    """Deterministic seeded paired bootstrap percentile CI for mean(candidate - baseline)."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    if num_resamples < 1:
        raise ValueError(f"num_resamples must be >= 1, got {num_resamples}")

    diffs = _paired_diffs(baseline, candidate)
    n = len(diffs)
    mean_diff = math.fsum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    inv_n = 1.0 / n
    for _ in range(num_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot_means.append(total * inv_n)
    boot_means.sort()

    alpha = 1.0 - confidence
    lower = _percentile(boot_means, alpha / 2.0)
    upper = _percentile(boot_means, 1.0 - alpha / 2.0)
    return BootstrapCIResult(
        n=n,
        mean_diff=mean_diff,
        lower=lower,
        upper=upper,
        confidence=confidence,
        num_resamples=num_resamples,
    )


def holm_bonferroni_correction(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> HolmBonferroniResult:
    """Step-down Holm-Bonferroni multiple-testing correction (monotonicity-enforced, clamped to [0, 1])."""
    if not p_values:
        raise ValueError("p_values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    raw: list[float] = []
    for idx, p in enumerate(p_values):
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"p_value at index {idx} must lie in [0, 1], got {p}")
        raw.append(pf)

    m = len(raw)
    order = sorted(range(m), key=lambda i: raw[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(running_max, raw[idx] * (m - rank)))
        running_max = adj
        adjusted[idx] = adj

    rejected = tuple(adj <= alpha for adj in adjusted)
    return HolmBonferroniResult(
        alpha=alpha,
        raw_p_values=tuple(raw),
        adjusted_p_values=tuple(adjusted),
        rejected=rejected,
    )


def tost_equivalence_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    delta: float = 0.10,
    alpha: float = 0.05,
    exact_max_n: int = 16,
    num_permutations: int = 10_000,
    seed: int = 0,
) -> TOSTEquivalenceResult:
    """Two One-Sided Paired Sign-Flip Equivalence Test (TOST) with margin [-delta, +delta].

    Tests:
      H01: mean(candidate - baseline) <= -delta  vs  H11: mean > -delta  (on d_i + delta, greater)
      H02: mean(candidate - baseline) >= +delta  vs  H12: mean < +delta  (on d_i - delta, less)

    Also reports the (1 - 2 * alpha) paired bootstrap confidence interval.
    Equivalence is declared iff p_lower < alpha and p_upper < alpha (i.e. p_tost < alpha).
    """
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError(f"delta must be finite and > 0, got {delta}")
    if not math.isfinite(alpha) or not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")

    diffs = _paired_diffs(baseline, candidate)
    n = len(diffs)
    mean_diff = math.fsum(diffs) / n
    zeros = [0.0] * n

    lower_res = paired_sign_flip_test(
        zeros,
        [d + delta for d in diffs],
        alternative="greater",
        exact_max_n=exact_max_n,
        num_permutations=num_permutations,
        seed=seed,
    )
    upper_res = paired_sign_flip_test(
        zeros,
        [d - delta for d in diffs],
        alternative="less",
        exact_max_n=exact_max_n,
        num_permutations=num_permutations,
        seed=seed + 1,
    )
    ci = paired_bootstrap_ci(
        baseline,
        candidate,
        confidence=1.0 - 2.0 * alpha,
        num_resamples=min(num_permutations, 5_000),
        seed=seed,
    )
    p_tost = max(lower_res.p_value, upper_res.p_value)
    equivalent = (lower_res.p_value < alpha) and (upper_res.p_value < alpha)
    return TOSTEquivalenceResult(
        n=n,
        mean_diff=mean_diff,
        delta=delta,
        alpha=alpha,
        p_lower=lower_res.p_value,
        p_upper=upper_res.p_value,
        p_tost=p_tost,
        ci_lower=ci.lower,
        ci_upper=ci.upper,
        equivalent=equivalent,
    )
