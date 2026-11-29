"""Unit and integration tests for inference_systems_lab.radix_cache (F18 + Contract 2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference_systems_lab.radix_cache import (
    AgentTurnTrace,
    EvictionError,
    PromptSegment,
    RadixTreeKVCache,
    benchmark_radix_workload,
    compare_prompt_layouts,
    generate_coding_agent_workload,
    load_prompt_traces,
    tokenize_text,
)


def test_radix_edge_splitting_and_prefix_matching() -> None:
    cache = RadixTreeKVCache(capacity_tokens=100)
    r1 = cache.insert([1, 2, 3, 4, 5])
    assert r1.cached_prefix_len == 0
    assert r1.new_tokens_inserted == 5
    assert cache.total_cached_tokens == 5
    cache.validate_invariants()

    # Partial prefix match splits edge (1,2,3,4,5) -> (1,2,3) -> {(4,5), (9,10)}
    r2 = cache.insert([1, 2, 3, 9, 10])
    assert r2.cached_prefix_len == 3
    assert r2.new_tokens_inserted == 2
    assert cache.total_cached_tokens == 7
    cache.validate_invariants()

    # Read-only prefix match
    m = cache.match_prefix([1, 2, 3, 4, 99])
    assert m.matched_tokens == 4
    assert m.remaining_tokens == (99,)
    assert m.partial_edge_offset == 1
    cache.validate_invariants()

    # Exact duplicate insertion adds 0 tokens
    r3 = cache.insert([1, 2, 3, 4, 5])
    assert r3.cached_prefix_len == 5
    assert r3.new_tokens_inserted == 0
    assert cache.total_cached_tokens == 7
    cache.validate_invariants()


def test_radix_lru_eviction_and_edge_coalescing() -> None:
    cache = RadixTreeKVCache(capacity_tokens=8)
    # Insert two branches sharing prefix (1, 2, 3): total 7 tokens
    cache.insert([1, 2, 3, 4, 5])  # leaf A (accessed at step 1)
    cache.insert([1, 2, 3, 6, 7])  # leaf B (accessed at step 2)
    assert cache.total_cached_tokens == 7
    assert cache.num_nodes() == 4  # root, (1,2,3), (4,5), (6,7)
    cache.validate_invariants()

    # Touch leaf A so leaf B becomes strict LRU victim
    m = cache.match_prefix([1, 2, 3, 4, 5], touch=True)
    assert m.matched_tokens == 5

    # Insert unrelated sequence of 3 tokens -> needs 7 + 3 - 8 = 2 tokens evicted -> evicts leaf B (6,7)
    # After evicting leaf B, internal node (1,2,3) has single child (4,5) -> must coalesce back to (1,2,3,4,5)!
    res = cache.insert([20, 21, 22])
    assert res.evicted_tokens == 2
    assert cache.total_cached_tokens == 8
    cache.validate_invariants()

    # Leaf A must still be fully cached, leaf B must only match prefix (1,2,3)
    assert cache.match_prefix([1, 2, 3, 4, 5]).matched_tokens == 5
    assert cache.match_prefix([1, 2, 3, 6, 7]).matched_tokens == 3
    # Coalescing means root has 2 direct children: (1,2,3,4,5) and (20,21,22) => 3 nodes total
    assert cache.num_nodes() == 3


def test_radix_pinning_unpinning_and_eviction_error() -> None:
    cache = RadixTreeKVCache(capacity_tokens=6)
    r1 = cache.insert([1, 2, 3], pin=True)
    r2 = cache.insert([4, 5, 6], pin=True)
    assert cache.total_cached_tokens == 6
    cache.validate_invariants()

    # Everything is pinned -> inserting new tokens must raise EvictionError and keep invariants intact
    with pytest.raises(EvictionError):
        cache.insert([7, 8])
    assert cache.total_cached_tokens == 6
    cache.validate_invariants()

    # Unpin first sequence -> now eviction succeeds on [1, 2, 3], keeping pinned [4, 5, 6]
    cache.unpin(r1.node)
    r3 = cache.insert([7, 8])
    assert r3.evicted_tokens == 3
    assert cache.total_cached_tokens == 5
    assert cache.match_prefix([4, 5, 6]).matched_tokens == 3
    assert cache.match_prefix([1, 2, 3]).matched_tokens == 0
    cache.validate_invariants()

    cache.unpin(r2.node)
    with pytest.raises(ValueError):
        cache.unpin(r2.node)


def test_radix_split_rollback_on_eviction_error() -> None:
    cache = RadixTreeKVCache(capacity_tokens=5)
    r1 = cache.insert([10, 20, 30, 40, 50], pin=True)
    assert cache.total_cached_tokens == 5
    # Attempting to branch off mid-edge when tree is full & pinned must fail cleanly and coalesce back
    with pytest.raises(EvictionError):
        cache.insert([10, 20, 99, 100])
    assert cache.total_cached_tokens == 5
    assert cache.num_nodes() == 2  # root + original unsplit edge
    cache.validate_invariants()
    cache.unpin(r1.node)


def test_tokenizer_is_deterministic_and_prefix_preserving() -> None:
    t1 = "System prompt: inspect files before editing."
    t2 = t1 + " Then run pytest."
    toks1 = tokenize_text(t1)
    toks2 = tokenize_text(t2)
    assert toks1 == tokenize_text(t1)
    assert len(toks1) > 0
    assert toks2[: len(toks1)] == toks1


def test_contract2_trace_serialization_and_loading(tmp_path: Path) -> None:
    traces = generate_coding_agent_workload(num_sessions=2, turns_per_session=3, layout_mode="prefix_stable", seed=11)
    assert len(traces) == 6
    sample = traces[0].to_dict()
    expected_keys = {
        "session_id",
        "turn_index",
        "layout_mode",
        "prefix_text",
        "full_prompt_text",
        "segments",
        "compacted",
    }
    assert set(sample.keys()) == expected_keys
    assert all(
        set(seg.keys()) == {"kind", "stable", "text", "est_tokens"}
        for seg in sample["segments"]
    )

    # Test JSON list file loading
    json_path = tmp_path / "traces.json"
    json_path.write_text(json.dumps([t.to_dict() for t in traces]), encoding="utf-8")
    loaded_json = load_prompt_traces(json_path)
    assert len(loaded_json) == len(traces)
    assert loaded_json[0].full_prompt_text == traces[0].full_prompt_text

    # Test JSONL file loading
    jsonl_path = tmp_path / "traces.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(t.to_dict()) for t in traces) + "\n", encoding="utf-8")
    loaded_jsonl = load_prompt_traces(jsonl_path)
    assert len(loaded_jsonl) == len(traces)
    assert loaded_jsonl[-1].session_id == traces[-1].session_id

    # Test dict-list loading
    loaded_dicts = load_prompt_traces([t.to_dict() for t in traces])
    assert len(loaded_dicts) == len(traces)


def test_prefix_stable_vs_prefix_breaking_benchmark() -> None:
    comp = compare_prompt_layouts(
        num_sessions=4,
        turns_per_session=6,
        capacity_tokens=8192,
        seed=42,
    )
    # Prefix-stable layout should achieve high prefix cache hit rate (>70%) and real TTFT savings
    # (Bounded by H100 weight-read memory floor when uncached suffix drops below ridge point)
    assert comp.prefix_stable.prefix_hit_rate > 0.70
    assert comp.prefix_stable.ttft_savings_pct > 35.0
    assert comp.prefix_stable.ttft_speedup > 1.5

    # Prefix-breaking layout should have near-zero hit rate (<5%)
    assert comp.prefix_breaking.prefix_hit_rate < 0.05
    assert comp.hit_rate_gain > 0.65
    assert comp.ttft_speedup_ratio > 1.6

    # Tight capacity forces evictions while preserving invariants
    traces = generate_coding_agent_workload(num_sessions=3, turns_per_session=5, layout_mode="prefix_stable", seed=5)
    tight = benchmark_radix_workload(traces, capacity_tokens=900)
    assert tight.eviction_events > 0
    assert tight.final_cached_tokens <= 900


def test_radix_eviction_error_coalesces_existing_internal_node() -> None:
    """Regression test: EvictionError on an existing unpinned internal node must coalesce."""
    cache = RadixTreeKVCache(capacity_tokens=10)
    r_pinned = cache.insert((1, 2, 3, 4), pin=True)  # 4 tokens, pinned
    cache.insert((1, 2, 5, 6), pin=False)  # splits (1, 2) -> unpinned internal node; total=6
    assert cache.num_nodes() == 4  # root, (1,2), (3,4), (5,6)

    with pytest.raises(EvictionError):
        cache.insert((1, 2, 7, 8, 9, 10, 11, 12, 13))

    # (5, 6) was evicted; unpinned internal node (1, 2) must coalesce into pinned child (3, 4)
    cache.validate_invariants()
    assert cache.total_cached_tokens == 4
    assert cache.num_nodes() == 2  # root + coalesced (1, 2, 3, 4)
    assert cache.match_prefix((1, 2, 3, 4)).matched_tokens == 4
    cache.unpin(r_pinned.node)
    cache.validate_invariants()


def test_radix_pin_rejects_detached_or_evicted_node() -> None:
    """Defensive hardening: pinning an already-evicted/detached RadixNode raises ValueError."""
    cache = RadixTreeKVCache(capacity_tokens=4)
    evictable = cache.insert((1, 2), pin=False).node
    cache.insert((3, 4, 5), pin=False)  # forces eviction of (1, 2)
    assert evictable.parent is None

    with pytest.raises(ValueError, match="detached or evicted"):
        cache.pin(evictable)
    assert evictable.ref_count == 0
    cache.validate_invariants()

