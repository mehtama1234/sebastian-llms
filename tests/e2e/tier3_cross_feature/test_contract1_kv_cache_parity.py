"""Tier 3 E2E Contract 1 tests: Exact KV-Cache Byte Accounting Parity (M1 <-> M4).

Verifies that M1 (arch_adv_2026) and M4 (inference_systems_lab.roofline) produce
identical byte footprints for MHA, GQA, MLA, and Gated DeltaNet across multiple
sequence lengths and batch sizes, matching the Contract 1 formulas in PROJECT.md.
"""

from __future__ import annotations

import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier3


def _call_kv_bytes(mod, candidate_names, **kwargs) -> int:
    fn = e2e.resolve_attr(
        mod, candidate_names, description=f"KV-cache byte formula {candidate_names[0]}"
    )
    return int(e2e.call_with_accepted_kwargs(fn, **kwargs))


@pytest.mark.parametrize("seq_len", [512, 2048, 8192])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_contract1_mha_gqa_mla_kv_cache_byte_parity(seq_len: int, batch_size: int) -> None:
    """M1 arch_adv_2026.mla and M4 inference_systems_lab.roofline match exact Contract 1 bytes."""
    mla_mod = e2e.import_target("arch_adv_2026.mla")
    roofline_mod = e2e.import_target("inference_systems_lab.roofline")

    n_layers = 32
    n_query_heads = 32
    n_kv_heads = 8
    head_dim = 128
    d_c = 512
    d_rope = 64
    dtype_bytes = 2

    expected_mha = 2 * n_layers * n_query_heads * head_dim * seq_len * batch_size * dtype_bytes
    expected_gqa = 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * dtype_bytes
    expected_mla = n_layers * (d_c + d_rope) * seq_len * batch_size * dtype_bytes

    mha_kwargs = dict(
        n_layers=n_layers,
        n_heads=n_query_heads,
        n_query_heads=n_query_heads,
        head_dim=head_dim,
        d_head=head_dim,
        seq_len=seq_len,
        batch_size=batch_size,
        dtype_bytes=dtype_bytes,
    )
    gqa_kwargs = dict(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_head=head_dim,
        seq_len=seq_len,
        batch_size=batch_size,
        dtype_bytes=dtype_bytes,
    )
    mla_kwargs = dict(
        n_layers=n_layers,
        d_c=d_c,
        kv_lora_rank=d_c,
        d_kv_latent=d_c,
        d_rope=d_rope,
        d_head_rope=d_rope,
        seq_len=seq_len,
        batch_size=batch_size,
        dtype_bytes=dtype_bytes,
    )

    m1_mha = _call_kv_bytes(
        mla_mod, ("mha_kv_cache_bytes", "kv_cache_bytes_mha", "compute_mha_kv_bytes"), **mha_kwargs
    )
    m4_mha = _call_kv_bytes(
        roofline_mod, ("mha_kv_cache_bytes", "kv_cache_bytes_mha", "compute_mha_kv_bytes"), **mha_kwargs
    )
    assert m1_mha == expected_mha == m4_mha

    m1_gqa = _call_kv_bytes(
        mla_mod, ("gqa_kv_cache_bytes", "kv_cache_bytes_gqa", "compute_gqa_kv_bytes"), **gqa_kwargs
    )
    m4_gqa = _call_kv_bytes(
        roofline_mod, ("gqa_kv_cache_bytes", "kv_cache_bytes_gqa", "compute_gqa_kv_bytes"), **gqa_kwargs
    )
    assert m1_gqa == expected_gqa == m4_gqa

    m1_mla = _call_kv_bytes(
        mla_mod, ("mla_kv_cache_bytes", "kv_cache_bytes_mla", "compute_mla_kv_bytes"), **mla_kwargs
    )
    m4_mla = _call_kv_bytes(
        roofline_mod, ("mla_kv_cache_bytes", "kv_cache_bytes_mla", "compute_mla_kv_bytes"), **mla_kwargs
    )
    assert m1_mla == expected_mla == m4_mla


def test_contract1_gated_deltanet_constant_state_byte_parity() -> None:
    """M1 moe_and_hybrid and M4 roofline agree on O(1) Gated DeltaNet state bytes."""
    moe_mod = e2e.import_target("arch_adv_2026.moe_and_hybrid")
    roofline_mod = e2e.import_target("inference_systems_lab.roofline")

    n_linear_layers = 24
    n_linear_heads = 16
    d_k = 128
    d_v = 128
    batch_size = 2
    state_dtype_bytes = 2
    expected = n_linear_layers * n_linear_heads * d_k * d_v * batch_size * state_dtype_bytes

    m1_bytes_512 = moe_mod.hybrid_memory_bytes(
        n_linear_layers=n_linear_layers,
        n_linear_heads=n_linear_heads,
        d_k=d_k,
        d_v=d_v,
        n_attn_layers=0,
        kv_attn_bytes_per_layer=lambda _s, _b: 0,
        seq_len=512,
        batch_size=batch_size,
        state_dtype_bytes=state_dtype_bytes,
    )
    m4_bytes_512 = roofline_mod.kv_cache_bytes_hybrid_deltanet(
        n_linear_layers=n_linear_layers,
        n_linear_heads=n_linear_heads,
        d_k=d_k,
        d_v=d_v,
        n_attn_layers=0,
        kv_attn_bytes_per_layer_per_token=0,
        seq_len=512,
        batch_size=batch_size,
        state_dtype_bytes=state_dtype_bytes,
    )
    m1_bytes_8192 = moe_mod.hybrid_memory_bytes(
        n_linear_layers=n_linear_layers,
        n_linear_heads=n_linear_heads,
        d_k=d_k,
        d_v=d_v,
        n_attn_layers=0,
        kv_attn_bytes_per_layer=lambda _s, _b: 0,
        seq_len=8192,
        batch_size=batch_size,
        state_dtype_bytes=state_dtype_bytes,
    )
    m4_bytes_8192 = roofline_mod.kv_cache_bytes_hybrid_deltanet(
        n_linear_layers=n_linear_layers,
        n_linear_heads=n_linear_heads,
        d_k=d_k,
        d_v=d_v,
        n_attn_layers=0,
        kv_attn_bytes_per_layer_per_token=0,
        seq_len=8192,
        batch_size=batch_size,
        state_dtype_bytes=state_dtype_bytes,
    )
    assert m1_bytes_512 == expected == m4_bytes_512
    assert m1_bytes_8192 == expected == m4_bytes_8192
    assert m1_bytes_512 == m1_bytes_8192, (
        f"Gated DeltaNet state bytes must be O(1) invariant across seq_len 512 vs 8192: "
        f"{m1_bytes_512} vs {m1_bytes_8192}"
    )
