"""Unit tests for exact paired statistical testing (sign-flip, bootstrap CI, Holm-Bonferroni, TOST)."""

from __future__ import annotations

import math

import pytest

import agent_evals
from agent_evals.paired_stats import (
    BootstrapCIResult,
    HolmBonferroniResult,
    PairedSignFlipResult,
    TOSTEquivalenceResult,
    holm_bonferroni_correction,
    paired_bootstrap_ci,
    paired_sign_flip_test,
    tost_equivalence_test,
)


def test_paired_sign_flip_exact_enumeration_known_values() -> None:
    # n=6, all positive diffs -> exact 2^6 = 64 permutations
    # Two-sided: (+sum and -sum) => 2 / 64 = 0.03125
    # Greater: only +sum => 1 / 64 = 0.015625
    # Less: all 64 sums <= +sum => 64 / 64 = 1.0
    baseline = [0.5, 0.6, 0.4, 0.7, 0.5, 0.6]
    candidate = [0.7, 0.8, 0.6, 0.9, 0.7, 0.8]

    res_two = paired_sign_flip_test(baseline, candidate, alternative="two-sided")
    assert isinstance(res_two, PairedSignFlipResult)
    assert res_two.exact is True
    assert res_two.n == 6
    assert res_two.num_permutations == 64
    assert math.isclose(res_two.mean_diff, 0.2, rel_tol=1e-12)
    assert math.isclose(res_two.p_value, 2 / 64, rel_tol=1e-12)

    res_gt = paired_sign_flip_test(baseline, candidate, alternative="greater")
    assert math.isclose(res_gt.p_value, 1 / 64, rel_tol=1e-12)

    res_lt = paired_sign_flip_test(baseline, candidate, alternative="less")
    assert math.isclose(res_lt.p_value, 1.0, rel_tol=1e-12)

    # Identical series -> p_value == 1.0
    res_eq = paired_sign_flip_test(baseline, baseline)
    assert res_eq.mean_diff == 0.0
    assert res_eq.p_value == 1.0


def test_paired_sign_flip_monte_carlo_fallback_deterministic() -> None:
    # Force Monte Carlo by setting exact_max_n=5 for n=20
    baseline = [0.40] * 20
    candidate = [0.65] * 20

    r1 = paired_sign_flip_test(baseline, candidate, exact_max_n=5, num_permutations=2_000, seed=42)
    r2 = paired_sign_flip_test(baseline, candidate, exact_max_n=5, num_permutations=2_000, seed=42)
    assert r1 == r2
    assert r1.exact is False
    assert r1.num_permutations == 2_000
    # Valid +1/(B+1) p-value: strictly > 0 and <= 1
    assert r1.p_value >= 1 / 2001
    assert r1.p_value < 0.01


def test_paired_bootstrap_ci_deterministic_and_bounds() -> None:
    baseline = [0.5, 0.52, 0.48, 0.51, 0.49, 0.50, 0.53, 0.47]
    candidate = [0.7, 0.72, 0.68, 0.71, 0.69, 0.70, 0.73, 0.67]

    ci1 = paired_bootstrap_ci(baseline, candidate, confidence=0.95, num_resamples=2_000, seed=7)
    ci2 = paired_bootstrap_ci(baseline, candidate, confidence=0.95, num_resamples=2_000, seed=7)
    assert ci1 == ci2
    assert isinstance(ci1, BootstrapCIResult)
    assert math.isclose(ci1.mean_diff, 0.20, rel_tol=1e-12)
    # Constant +0.20 diff => degenerate CI [0.20, 0.20]
    assert math.isclose(ci1.lower, 0.20, abs_tol=1e-12)
    assert math.isclose(ci1.upper, 0.20, abs_tol=1e-12)

    # Non-constant diffs: lower < mean_diff < upper
    noisy_cand = [0.6, 0.9, 0.55, 0.85, 0.62, 0.78, 0.65, 0.80]
    ci_noisy = paired_bootstrap_ci(baseline, noisy_cand, confidence=0.95, num_resamples=3_000, seed=0)
    assert ci_noisy.lower < ci_noisy.mean_diff < ci_noisy.upper


def test_holm_bonferroni_correction_stepdown_and_monotonicity() -> None:
    # Unordered p-values: [0.04, 0.01, 0.20, 0.005]
    # Sorted: (0.005 * 4 = 0.02), (0.01 * 3 = 0.03), (0.04 * 2 = 0.08), (0.20 * 1 = 0.20)
    res = holm_bonferroni_correction([0.04, 0.01, 0.20, 0.005], alpha=0.05)
    assert isinstance(res, HolmBonferroniResult)
    assert [round(p, 6) for p in res.adjusted_p_values] == [0.08, 0.03, 0.20, 0.02]
    assert res.rejected == (False, True, False, True)

    # Monotonicity & clamping to 1.0: [0.01, 0.40, 0.50] -> [0.03, 0.80, 0.80]
    res_mono = holm_bonferroni_correction([0.01, 0.40, 0.50], alpha=0.05)
    assert math.isclose(res_mono.adjusted_p_values[0], 0.03, rel_tol=1e-12)
    assert math.isclose(res_mono.adjusted_p_values[1], 0.80, rel_tol=1e-12)
    assert math.isclose(res_mono.adjusted_p_values[2], 0.80, rel_tol=1e-12)
    assert all(0.0 <= p <= 1.0 for p in res_mono.adjusted_p_values)


def test_tost_equivalence_test_equivalent_and_non_equivalent() -> None:
    # Equivalent within +/- 0.10 (zero diff across 10 paired tasks)
    baseline = [0.80] * 10
    candidate_eq = [0.805, 0.795, 0.80, 0.802, 0.798, 0.801, 0.799, 0.80, 0.803, 0.797]
    eq_res = tost_equivalence_test(baseline, candidate_eq, delta=0.10, alpha=0.05)
    assert isinstance(eq_res, TOSTEquivalenceResult)
    assert eq_res.equivalent is True
    assert eq_res.p_tost == max(eq_res.p_lower, eq_res.p_upper)
    assert eq_res.p_tost < 0.05
    assert -0.10 < eq_res.ci_lower <= eq_res.ci_upper < 0.10

    # Clearly non-equivalent (+0.20 shift outside +/- 0.10)
    candidate_far = [1.0] * 10
    far_res = tost_equivalence_test(baseline, candidate_far, delta=0.10, alpha=0.05)
    assert far_res.equivalent is False
    assert far_res.p_upper >= 0.05
    assert far_res.p_tost >= 0.05


def test_paired_stats_validation_and_package_exports() -> None:
    with pytest.raises(ValueError):
        paired_sign_flip_test([], [])
    with pytest.raises(ValueError):
        paired_sign_flip_test([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_sign_flip_test([1.0], [math.nan])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [1.0], confidence=1.0)
    with pytest.raises(ValueError):
        holm_bonferroni_correction([1.2])
    with pytest.raises(ValueError):
        tost_equivalence_test([1.0, 2.0], [1.0, 2.0], delta=0.0)
    with pytest.raises(ValueError):
        tost_equivalence_test([1.0, 2.0], [1.0, 2.0], alpha=0.5)

    assert agent_evals.paired_sign_flip_test is paired_sign_flip_test
    assert agent_evals.paired_bootstrap_ci is paired_bootstrap_ci
    assert agent_evals.holm_bonferroni_correction is holm_bonferroni_correction
    assert agent_evals.tost_equivalence_test is tost_equivalence_test
