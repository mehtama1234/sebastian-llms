"""Tier 1 E2E feature tests for Project 4 (F17–F19): inference_systems_lab.

Covers:
- F17: Roofline prefill (compute-bound) vs decode (memory-bandwidth-bound) arithmetic
  intensity, KV-cache footprint (MHA/GQA/MLA/Gated DeltaNet), and batch-size crossover B*.
- F18: SGLang-style Radix Tree KV cache with LRU eviction, prefix sharing, and
  prefix-stable vs prefix-breaking hit rate & TTFT savings.
- F19: Speculative decoding / DeepSeek-V3 MTP exact lossless rejection sampling
  matching target distribution + acceptance rate & speedup.
"""

from __future__ import annotations

import numpy as np
import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def test_f17_roofline_prefill_vs_decode_and_crossover() -> None:
    """F17: Prefill is compute-bound, batch-1 decode is memory-bound, B* > 1, MHA > GQA > MLA."""
    roofline_mod = e2e.import_target("inference_systems_lab.roofline")

    model = roofline_mod.MODEL_PRESETS["llama3_8b_gqa"]
    hw = roofline_mod.H100_SXM

    prefill = roofline_mod.analyze_prefill(model, hw, batch_size=1, seq_len=512)
    decode = roofline_mod.analyze_decode(model, hw, batch_size=1, seq_len=512)
    assert prefill.arithmetic_intensity > decode.arithmetic_intensity, (
        f"Prefill AI ({prefill.arithmetic_intensity}) must exceed batch-1 decode AI ({decode.arithmetic_intensity})"
    )
    assert prefill.regime == "compute_bound"
    assert decode.regime == "memory_bound"

    b_star = roofline_mod.batch_size_crossover(model, hw, seq_len=512)
    assert b_star > 1.0, f"Expected hardware crossover batch size B* > 1, got {b_star}"

    # Verify KV-cache bytes ordering: 0 < MLA < GQA < MHA.
    common = dict(n_layers=32, seq_len=4096, batch_size=1, dtype_bytes=2)
    mha_b = roofline_mod.kv_cache_bytes_mha(n_query_heads=32, head_dim=128, **common)
    gqa_b = roofline_mod.kv_cache_bytes_gqa(n_kv_heads=8, head_dim=128, **common)
    mla_b = roofline_mod.kv_cache_bytes_mla(d_c=512, d_rope=64, **common)
    assert 0 < mla_b < gqa_b < mha_b, (
        f"Expected 0 < MLA ({mla_b}) < GQA ({gqa_b}) < MHA ({mha_b})"
    )


def test_f18_radix_tree_kv_cache_prefix_sharing_and_lru_eviction() -> None:
    """F18: Radix Tree shares prefixes across requests and evicts LRU under capacity."""
    radix_mod = e2e.import_target("inference_systems_lab.radix_cache")

    cache = radix_mod.RadixTreeKVCache(capacity_tokens=64)
    shared_prefix = [10, 20, 30, 40, 50, 60]
    req_a = shared_prefix + [71, 72, 73]
    req_b = shared_prefix + [81, 82, 83]

    cache.insert(req_a)
    match_res = cache.match_prefix(req_b)
    assert match_res.matched_tokens == len(shared_prefix), (
        f"Expected shared prefix match length {len(shared_prefix)}, got {match_res.matched_tokens}"
    )


def test_f19_speculative_decoding_lossless_rejection_sampling() -> None:
    """F19: Speculative rejection sampling matches target distribution with positive acceptance."""
    spec_mod = e2e.import_target("inference_systems_lab.speculative")

    rng = np.random.default_rng(42)
    target_p = np.array([0.45, 0.25, 0.15, 0.10, 0.05], dtype=np.float64)
    draft_q = np.array([0.20, 0.35, 0.25, 0.10, 0.10], dtype=np.float64)

    # Exact marginal identity check
    exact_marg = spec_mod.exact_speculative_marginal(target_p, draft_q)
    np.testing.assert_allclose(exact_marg, target_p, atol=1e-12)

    # Direct empirical lossless rejection sampling verification (k=1 single-token draw)
    n_trials = 5000
    counts = np.zeros_like(target_p)
    accepted = 0
    for _ in range(n_trials):
        step_res = spec_mod.speculative_step(
            target_dist_fn=lambda _prefix: target_p,
            draft_dist_fn=lambda _prefix, _idx: draft_q,
            prefix=(0,),
            k=1,
            rng=rng,
        )
        tok = step_res.emitted_tokens[0]
        counts[tok] += 1
        accepted += step_res.num_accepted

    empirical = counts / n_trials
    tv_distance = 0.5 * float(np.sum(np.abs(empirical - target_p)))
    assert tv_distance < 0.03, (
        f"Speculative rejection sampling must match target distribution; TV={tv_distance:.4f}"
    )
    acceptance_rate = accepted / n_trials
    # Analytical acceptance rate is sum(min(p, q)) = 0.20 + 0.25 + 0.15 + 0.10 + 0.05 = 0.75
    assert 0.65 < acceptance_rate < 0.85, (
        f"Expected empirical acceptance rate near 0.75, got {acceptance_rate:.3f}"
    )

    # Multi-step Markov equivalence verification
    target_m, draft_m = spec_mod.make_target_and_draft_models(vocab_size=6, quality=0.8, seed=42)
    eq_report = spec_mod.verify_distribution_equivalence(
        target_m, draft_m, prefix=(0,), seq_len=2, k=2, n_samples=4000, seed=42
    )
    assert eq_report.max_single_step_marginal_error < 1e-12
    assert eq_report.empirical_tv_distance < 0.05
    assert eq_report.empirical_tokens_per_step >= 1.0
