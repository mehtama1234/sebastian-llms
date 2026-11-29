"""Tier 1 E2E feature tests for Project 1 (F1–F6): arch_adv_2026.

Covers:
- F1/F2: DeepSeek MLA compressed KV latent, decoupled RoPE, materialized vs
  weight-absorbed decode equivalence, and KV-cache byte footprint vs MHA/GQA.
- F3/F4: DSA Lightning Indexer causal top-k selection and detached KL-divergence
  distillation decreasing KL and improving top-k recall.
- F5: DeepSeekMoE routed + shared experts with auxiliary-loss-free bias load
  balancing improving load balance across steps.
- F6: Gated DeltaNet parallel vs recurrent equivalence and O(1) decode state size.
"""

from __future__ import annotations

import numpy as np
import pytest

import e2e_conftest as e2e

pytestmark = pytest.mark.tier1


def _build_mla_instance(mla_mod):
    cfg_cls = e2e.resolve_attr(
        mla_mod,
        ("MLAConfig", "DeepSeekMLAConfig", "Config"),
        description="MLA config class",
    )
    mla_cls = e2e.resolve_attr(
        mla_mod,
        ("MultiHeadLatentAttention", "DeepSeekMLA", "MLALayer", "MLA"),
        description="MLA attention class",
    )
    cfg = e2e.call_with_accepted_kwargs(
        cfg_cls,
        d_model=64,
        n_heads=4,
        d_head=16,
        d_nope=16,
        d_head_nope=16,
        d_rope=8,
        d_head_rope=8,
        d_c=16,
        kv_lora_rank=16,
        d_kv_latent=16,
        d_q_latent=24,
        q_lora_rank=24,
        max_seq_len=64,
        seed=42,
    )
    try:
        return cfg, e2e.call_with_accepted_kwargs(mla_cls, cfg, seed=42)
    except TypeError:
        return cfg, e2e.call_with_accepted_kwargs(mla_cls, config=cfg, seed=42)


def test_f1_f2_mla_materialized_vs_absorbed_equivalence() -> None:
    """F1/F2: Materialized prefill and weight-absorbed decode must match numerically."""
    mla_mod = e2e.import_target("arch_adv_2026.mla")
    cfg, mla = _build_mla_instance(mla_mod)

    # 1. Verify full-sequence and incremental decode weight absorption equivalence.
    eq_res = mla_mod.verify_absorption_equivalence(
        cfg, batch_size=1, prefill_len=8, decode_steps=4, seed=123, atol=1e-6
    )
    assert eq_res.allclose_full is True
    assert eq_res.allclose_decode is True
    assert eq_res.max_abs_diff_full < 1e-6, f"Full absorbed diff too large: {eq_res.max_abs_diff_full}"
    assert eq_res.max_abs_diff_decode < 1e-6, f"Decode absorbed diff too large: {eq_res.max_abs_diff_decode}"
    assert eq_res.cache_nbytes == eq_res.expected_cache_nbytes

    # 2. Directly compare forward_materialized vs forward_absorbed on a fresh random batch.
    rng = np.random.default_rng(123)
    seq_len = 8
    x = rng.standard_normal((1, seq_len, cfg.d_model)).astype(np.float64)
    out_mat = mla.forward_materialized(x)
    out_abs = mla.forward_absorbed(x)
    assert out_mat.shape == (1, seq_len, cfg.d_model)
    np.testing.assert_allclose(out_mat, out_abs, atol=1e-6, rtol=1e-6)


def test_f2_mla_kv_cache_footprint_vs_mha_and_gqa() -> None:
    """F2: MLA KV-cache footprint must be strictly smaller than MHA and GQA."""
    mla_mod = e2e.import_target("arch_adv_2026.mla")

    rows = mla_mod.benchmark_kv_cache_footprint(
        seq_lens=(1024, 4096),
        n_layers=32,
        n_query_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_c=512,
        d_rope=64,
        batch_size=1,
        dtype_bytes=2,
    )
    assert len(rows) == 2
    for row in rows:
        assert 0 < row.mla_bytes < row.gqa_bytes < row.mha_bytes
        assert row.mla_vs_mha_compression > 1.0
        assert row.mla_vs_gqa_compression > 1.0


def test_f3_f4_dsa_lightning_indexer_causal_topk_and_kl_distillation() -> None:
    """F3/F4: DSA Lightning Indexer obeys causality and KL distillation improves recall."""
    dsa_mod = e2e.import_target("arch_adv_2026.dsa_indexer")

    cfg = dsa_mod.LightningIndexerConfig(d_model=32, n_indexer_heads=4, d_indexer_head=16, top_k=6)
    _, _, result = dsa_mod.distill_lightning_indexer(
        config=cfg, batch_size=2, seq_len=24, n_attn_heads=4, steps=60, lr=0.01, seed=7
    )
    assert result.main_attention_frozen_verified is True
    assert result.final_kl < result.initial_kl, (
        f"Expected KL loss to decrease during distillation: {result.initial_kl} -> {result.final_kl}"
    )
    assert result.final_mass_recall >= result.initial_mass_recall, (
        f"Expected top-k mass recall to improve: {result.initial_mass_recall} -> {result.final_mass_recall}"
    )


def test_f5_deepseek_moe_aux_loss_free_bias_load_balancing() -> None:
    """F5: DeepSeekMoE routed+shared experts with bias updates improve load balance."""
    moe_mod = e2e.import_target("arch_adv_2026.moe_and_hybrid")

    cfg = moe_mod.DeepSeekMoEConfig(
        d_model=32,
        d_ff_routed=32,
        d_ff_shared=64,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        bias_update_speed=0.05,
    )
    moe, res = moe_mod.run_load_balancing_simulation(
        config=cfg, steps=40, batch_size=8, seq_len=32, seed=11
    )
    assert res.router_weights_unchanged is True
    assert res.final_cv < res.initial_cv, (
        f"Aux-loss-free bias balancing should reduce CV: {res.initial_cv:.4f} -> {res.final_cv:.4f}"
    )
    assert res.final_max_to_mean < res.initial_max_to_mean, (
        f"Aux-loss-free bias balancing should reduce max/mean: {res.initial_max_to_mean:.4f} -> {res.final_max_to_mean:.4f}"
    )
    assert not np.allclose(moe.router_bias, 0.0), "Expected router_bias to update across steps"


def test_f6_gated_deltanet_parallel_vs_recurrent_and_constant_state() -> None:
    """F6: Gated DeltaNet parallel vs recurrent forms match and state size is O(1)."""
    moe_mod = e2e.import_target("arch_adv_2026.moe_and_hybrid")

    cfg = moe_mod.GatedDeltaNetConfig(d_model=32, n_heads=4, d_k=8, d_v=8, chunk_size=8)
    dn = moe_mod.GatedDeltaNetLayer(cfg, seed=19)

    rng = np.random.default_rng(19)
    x_short = rng.standard_normal((1, 16, 32)).astype(np.float64)
    x_long = rng.standard_normal((1, 40, 32)).astype(np.float64)

    rec_y, rec_state_short = dn.forward_recurrent(x_short)
    par_y, _ = dn.forward_parallel(x_short)
    chunk_y, _ = dn.forward_chunkwise(x_short)

    assert rec_y.shape == par_y.shape == chunk_y.shape
    np.testing.assert_allclose(rec_y, par_y, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(rec_y, chunk_y, atol=1e-6, rtol=1e-6)

    # Verify O(1) constant decode state size across different sequence lengths.
    _, rec_state_long = dn.forward_recurrent(x_long)
    assert rec_state_short.state.shape == rec_state_long.state.shape
    assert rec_state_short.state.nbytes == rec_state_long.state.nbytes
