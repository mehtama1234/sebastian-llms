"""Unit and statistical verification tests for inference_systems_lab.speculative (F19)."""

from __future__ import annotations

import numpy as np
import pytest

from inference_systems_lab.speculative import (
    MarkovLanguageModel,
    SpeculativeDecoder,
    chi_squared_goodness_of_fit,
    exact_speculative_marginal,
    expected_speedup,
    expected_tokens_per_step,
    make_mtp_draft_model,
    make_target_and_draft_models,
    optimal_speculation_depth,
    residual_distribution,
    speculative_step,
    sweep_speculative_speedup,
    theoretical_acceptance_rate,
    total_variation_distance,
    verify_distribution_equivalence,
)


def test_exact_speculative_marginal_equality_including_disjoint_and_partial_support() -> None:
    cases = [
        # Overlapping generic distributions
        (np.array([0.5, 0.3, 0.15, 0.05]), np.array([0.2, 0.4, 0.3, 0.1])),
        # Identical distributions (beta = 1)
        (np.array([0.25, 0.25, 0.5]), np.array([0.25, 0.25, 0.5])),
        # Disjoint supports (q(x)=0 where p(x)>0 and vice versa, beta = 0)
        (np.array([0.6, 0.4, 0.0, 0.0]), np.array([0.0, 0.0, 0.3, 0.7])),
        # Partial zero support in q
        (np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.0, 0.5, 0.5, 0.0])),
    ]
    for p, q in cases:
        marginal = exact_speculative_marginal(p, q)
        np.testing.assert_allclose(marginal, p, atol=1e-14, rtol=1e-14)
        beta = theoretical_acceptance_rate(p, q)
        tv = total_variation_distance(p, q)
        assert beta == pytest.approx(1.0 - tv, abs=1e-14)


def test_residual_distribution_properties() -> None:
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.2, 0.6, 0.2])
    res = residual_distribution(p, q)
    # Only index 0 has p > q
    np.testing.assert_allclose(res, np.array([1.0, 0.0, 0.0]), atol=1e-14)

    # Identical p == q returns valid distribution
    res_same = residual_distribution(p, p)
    np.testing.assert_allclose(res_same, p, atol=1e-14)


def test_multi_step_monte_carlo_distribution_equivalence_standard_and_mtp() -> None:
    target, draft = make_target_and_draft_models(vocab_size=5, quality=0.72, seed=42)
    report = verify_distribution_equivalence(
        target_model=target,
        draft_model=draft,
        prefix=(0,),
        seq_len=2,
        k=3,
        n_samples=18_000,
        seed=101,
    )
    assert report.max_single_step_marginal_error < 1e-14
    assert report.empirical_tv_distance < 0.025
    assert report.chi_squared.passed_alpha_001
    assert report.chi_squared.p_value > 0.01

    # Also verify DeepSeek-V3 style MTP position-dependent draft heads are strictly lossless!
    mtp = make_mtp_draft_model(target, num_heads=3, base_quality=0.85, quality_decay=0.1, seed=202)
    mtp_report = verify_distribution_equivalence(
        target_model=target,
        draft_model=mtp,
        prefix=(1,),
        seq_len=2,
        k=3,
        n_samples=18_000,
        seed=303,
    )
    assert mtp_report.max_single_step_marginal_error < 1e-14
    assert mtp_report.empirical_tv_distance < 0.025
    assert mtp_report.chi_squared.passed_alpha_001
    assert mtp_report.chi_squared.p_value > 0.01


def test_analytical_vs_empirical_acceptance_and_tokens_per_step() -> None:
    # i.i.d. target and draft (identical rows) so beta is constant at every step
    p = np.array([0.45, 0.25, 0.20, 0.10])
    q = np.array([0.35, 0.30, 0.20, 0.15])
    beta_true = theoretical_acceptance_rate(p, q)
    target = MarkovLanguageModel(np.tile(p, (4, 1)), init_probs=p)
    draft = MarkovLanguageModel(np.tile(q, (4, 1)), init_probs=q)

    k = 4
    rng = np.random.default_rng(7)
    n_steps = 8000
    emitted_counts = []
    for _ in range(n_steps):
        res = speculative_step(target.next_distribution, draft.next_distribution, [0], k=k, rng=rng)
        emitted_counts.append(len(res.emitted_tokens))

    emp_tps = float(np.mean(emitted_counts))
    ana_tps = expected_tokens_per_step(beta_true, k)
    assert emp_tps == pytest.approx(ana_tps, rel=0.03)


def test_speculative_decoder_perfect_draft_accepts_all() -> None:
    target, _ = make_target_and_draft_models(vocab_size=6, quality=1.0, seed=1)
    decoder = SpeculativeDecoder(target, target)
    res = decoder.generate(prefix=(0,), max_new_tokens=20, k=4, rng=np.random.default_rng(0))
    assert len(res.tokens) == 20
    assert res.empirical_acceptance_rate == pytest.approx(1.0)
    assert res.empirical_tokens_per_step == pytest.approx(5.0)
    assert res.total_steps == 4  # 4 * (4 + 1) == 20


def test_analytical_speedup_and_mtp_regime() -> None:
    # beta = 1.0 -> E[tokens] = k + 1
    assert expected_tokens_per_step(1.0, 4) == pytest.approx(5.0)
    # beta = 0.0 -> E[tokens] = 1.0
    assert expected_tokens_per_step(0.0, 4) == pytest.approx(1.0)

    # MTP low draft cost (c=0.05) achieves higher speedup & deeper optimal K* than heavy draft (c=0.25)
    k_mtp, sp_mtp = optimal_speculation_depth(beta=0.85, draft_cost_ratio=0.05)
    k_heavy, sp_heavy = optimal_speculation_depth(beta=0.85, draft_cost_ratio=0.25)
    assert sp_mtp > sp_heavy > 1.5
    assert k_mtp >= k_heavy

    sweep = sweep_speculative_speedup(betas=(0.6, 0.85), ks=(1, 4), draft_cost_ratios=(0.05, 0.25))
    assert len(sweep) == 8
    assert sweep[0].expected_speedup == pytest.approx(expected_speedup(0.6, 1, 0.05))


def test_chi_squared_goodness_of_fit_detects_mismatched_distribution() -> None:
    probs = np.array([0.5, 0.3, 0.2])
    good = chi_squared_goodness_of_fit(np.array([502, 297, 201]), probs)
    assert good.passed_alpha_001
    assert good.p_value > 0.5

    bad = chi_squared_goodness_of_fit(np.array([200, 300, 500]), probs)
    assert not bad.passed_alpha_001
    assert bad.p_value < 1e-10


def test_unbiased_empirical_acceptance_rate_and_analytical_tps_consistency() -> None:
    """Regression test: Wald's identity makes empirical_acceptance_rate unbiased for all K >= 1."""
    p = np.array([0.75, 0.25])
    q = np.array([0.25, 0.75])
    target = MarkovLanguageModel(np.vstack([p, p]))
    draft = MarkovLanguageModel(np.vstack([q, q]))

    for k in (1, 4, 6):
        rep = verify_distribution_equivalence(
            target, draft, prefix=(0,), seq_len=1, k=k, n_samples=8_000, seed=999 + k
        )
        true_tps = expected_tokens_per_step(0.5, k)
        assert rep.empirical_acceptance_rate == pytest.approx(0.5, abs=0.025)
        assert rep.empirical_tokens_per_step == pytest.approx(true_tps, rel=0.03)
        assert rep.analytical_tokens_per_step == pytest.approx(rep.empirical_tokens_per_step, rel=0.03)

    decoder = SpeculativeDecoder(target, draft)
    gen = decoder.generate(prefix=(0,), max_new_tokens=200, k=6, rng=np.random.default_rng(123))
    assert 0 < gen.total_verified_tokens <= gen.total_draft_tokens
    assert gen.empirical_acceptance_rate == pytest.approx(
        gen.total_accepted_tokens / gen.total_verified_tokens
    )


def test_chi_squared_rejects_negative_observed_counts() -> None:
    """Defensive hardening: negative observed counts must raise ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        chi_squared_goodness_of_fit(np.array([-5, 105]), np.array([0.5, 0.5]))


def test_exact_speculative_marginal_subnormal_q_no_warning() -> None:
    """Defensive hardening: subnormal q must not emit RuntimeWarning on divide."""
    import warnings

    p = np.array([0.5, 0.5])
    q = np.array([1.0, 1e-320])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        marg = exact_speculative_marginal(p, q)
    np.testing.assert_allclose(marg, p, atol=1e-14, rtol=1e-14)

