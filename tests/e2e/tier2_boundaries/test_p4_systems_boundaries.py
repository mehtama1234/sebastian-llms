"""Tier 2 E2E boundary tests for Project 4 (F17–F19): inference_systems_lab.

Covers:
- Radix KV cache capacity-1 LRU eviction and zero-overlap prefixes (0% hit rate).
- Speculative decoding with identical draft==target (100% acceptance rate) and
  disjoint/zero-overlap draft vs target (exact target distribution recovery via residual).
"""

from __future__ import annotations

import numpy as np
import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier2


def _extract_matched_len(match_res) -> int:
    if isinstance(match_res, int):
        return match_res
    if isinstance(match_res, tuple):
        return int(match_res[0]) if isinstance(match_res[0], int) else len(match_res[0])
    if isinstance(match_res, dict):
        return int(match_res.get("matched_tokens", match_res.get("matched_len", 0)))
    return int(getattr(match_res, "matched_tokens", getattr(match_res, "matched_len", 0)))


def test_p4_radix_cache_capacity_one_lru_and_zero_overlap() -> None:
    """Radix cache with capacity=1 evicts old entry; disjoint prefixes have 0% hit rate."""
    radix_mod = e2e.import_target("inference_systems_lab.radix_cache")
    cache_cls = e2e.resolve_attr(
        radix_mod,
        ("RadixKVCache", "RadixCache", "RadixTreeKVCache"),
        description="Radix Tree KV cache",
    )

    # 1. Zero-overlap prefixes -> 0 matched tokens
    cache = e2e.call_with_accepted_kwargs(
        cache_cls, capacity_tokens=64, max_tokens=64, max_blocks=64, capacity=64
    )
    insert_fn = e2e.resolve_attr(
        cache, ("insert", "put", "cache_prefix", "admit"), description="RadixCache.insert()"
    )
    match_fn = e2e.resolve_attr(
        cache,
        ("match_prefix", "lookup", "longest_prefix_match", "match"),
        description="RadixCache.match_prefix()",
    )
    insert_fn([1, 2, 3, 4])
    assert _extract_matched_len(match_fn([99, 98, 97, 96])) == 0

    # 2. Capacity-1 LRU eviction: inserting [20] after [10] must evict [10]
    tiny_cache = e2e.call_with_accepted_kwargs(
        cache_cls, capacity_tokens=1, max_tokens=1, max_blocks=1, capacity=1
    )
    tiny_insert = e2e.resolve_attr(
        tiny_cache, ("insert", "put", "cache_prefix", "admit"), description="insert"
    )
    tiny_match = e2e.resolve_attr(
        tiny_cache,
        ("match_prefix", "lookup", "longest_prefix_match", "match"),
        description="match_prefix",
    )
    tiny_insert([10])
    assert _extract_matched_len(tiny_match([10])) == 1
    tiny_insert([20])
    assert _extract_matched_len(tiny_match([20])) == 1
    assert _extract_matched_len(tiny_match([10])) == 0, (
        "Capacity-1 Radix cache should have evicted LRU token [10] after inserting [20]"
    )


def test_p4_speculative_identical_draft_target_and_disjoint_recovery() -> None:
    """Identical draft==target gives 100% acceptance; disjoint draft recovers target exactly."""
    spec_mod = e2e.import_target("inference_systems_lab.speculative")

    rng = np.random.default_rng(77)

    # 1. Identical draft == target -> 100% acceptance rate
    p_same = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    accepted_count = 0
    for _ in range(300):
        step_res = spec_mod.speculative_step(
            target_dist_fn=lambda _prefix: p_same,
            draft_dist_fn=lambda _prefix, _idx: p_same,
            prefix=(0,),
            k=1,
            rng=rng,
        )
        accepted_count += step_res.num_accepted
    assert accepted_count == 300, (
        f"Identical draft==target must accept 100% of proposals, got {accepted_count}/300"
    )

    # 2. Disjoint support: target=[0.5, 0.5, 0, 0], draft=[0, 0, 0.6, 0.4]
    # Every draft proposal must be rejected and resampled from residual == target!
    p_disjoint = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64)
    q_disjoint = np.array([0.0, 0.0, 0.6, 0.4], dtype=np.float64)
    counts = np.zeros(4, dtype=np.float64)
    n_trials = 4000
    for _ in range(n_trials):
        step_res = spec_mod.speculative_step(
            target_dist_fn=lambda _prefix: p_disjoint,
            draft_dist_fn=lambda _prefix, _idx: q_disjoint,
            prefix=(0,),
            k=1,
            rng=rng,
        )
        assert step_res.num_accepted == 0
        counts[step_res.emitted_tokens[0]] += 1

    empirical = counts / n_trials
    assert counts[2] == 0 and counts[3] == 0, (
        f"Disjoint draft tokens with p==0 must never be emitted; counts={counts}"
    )
    tv = 0.5 * float(np.sum(np.abs(empirical - p_disjoint)))
    assert tv < 0.03, f"Disjoint residual sampling failed to recover target; TV={tv:.4f}"
