from __future__ import annotations

import json

import numpy as np
import pytest

from arch_adv_2026.dsa_indexer import (
    FrozenDenseAttention,
    LightningIndexer,
    LightningIndexerConfig,
    distill_lightning_indexer,
    main,
    select_topk_causal,
)


def test_lightning_indexer_causal_mask_and_topk_selection() -> None:
    cfg = LightningIndexerConfig(d_model=16, n_indexer_heads=3, d_indexer_head=8, top_k=4)
    indexer = LightningIndexer(cfg, seed=3)
    rng = np.random.default_rng(4)
    h = rng.standard_normal((2, 10, cfg.d_model))

    scores = indexer.forward(h)
    assert scores.shape == (2, 10, 10)
    # Upper triangle (future keys s > t) must be strictly -inf
    triu_i, triu_j = np.triu_indices(10, k=1)
    assert np.all(np.isneginf(scores[:, triu_i, triu_j]))

    mask, indices = select_topk_causal(scores, top_k=4)
    assert mask.shape == (2, 10, 10)
    assert indices.shape == (2, 10, 4)
    # Never select future keys
    assert not np.any(mask[:, triu_i, triu_j])
    for t in range(10):
        expected_k = min(4, t + 1)
        assert np.all(np.sum(mask[:, t, :], axis=-1) == expected_k)


def test_lightning_indexer_analytical_gradients_match_finite_differences() -> None:
    cfg = LightningIndexerConfig(d_model=8, n_indexer_heads=2, d_indexer_head=4, top_k=3)
    indexer = LightningIndexer(cfg, seed=11)
    teacher = FrozenDenseAttention(cfg.d_model, n_heads=2, seed=12)
    rng = np.random.default_rng(13)
    h = rng.standard_normal((2, 6, cfg.d_model))
    _, dense_attn = teacher.forward_dense(h)
    target_p = teacher.target_distribution(dense_attn)

    # Verify target_p is L1-normalized over causal positions
    assert np.allclose(np.sum(target_p, axis=-1), 1.0, atol=1e-12)
    triu_i, triu_j = np.triu_indices(6, k=1)
    assert np.all(target_p[:, triu_i, triu_j] == 0.0)

    _, grads, _ = indexer.kl_loss_and_grads(h, target_p)

    eps = 1e-6
    for name in ("w_q", "w_k", "w_w", "b_w"):
        param = getattr(indexer, name)
        grad_analytic = grads[name]
        assert grad_analytic.shape == param.shape
        # Check a deterministic subset of entries across the parameter tensor
        flat_size = param.size
        check_indices = np.linspace(0, flat_size - 1, num=min(flat_size, 12), dtype=int)
        for flat_idx in check_indices:
            idx = np.unravel_index(flat_idx, param.shape)
            orig = float(param[idx])
            param[idx] = orig + eps
            loss_plus, _, _ = indexer.kl_loss_and_grads(h, target_p)
            param[idx] = orig - eps
            loss_minus, _, _ = indexer.kl_loss_and_grads(h, target_p)
            param[idx] = orig
            grad_num = (loss_plus - loss_minus) / (2.0 * eps)
            assert grad_analytic[idx] == pytest.approx(grad_num, abs=1e-5, rel=1e-4)


def test_dsa_detached_kl_distillation_and_sparse_stage() -> None:
    cfg = LightningIndexerConfig(d_model=32, n_indexer_heads=4, d_indexer_head=16, top_k=8)
    indexer, teacher, res = distill_lightning_indexer(
        config=cfg, batch_size=2, seq_len=24, n_attn_heads=4, steps=120, lr=0.01, seed=17
    )

    # Main attention strictly frozen (detached distillation)
    assert res.main_attention_frozen_verified is True
    # KL divergence drops substantially
    assert res.final_kl < 0.2 * res.initial_kl
    # Top-k recall of high-attention tokens improves
    assert res.final_mass_recall > res.initial_mass_recall
    assert res.final_key_recall > res.initial_key_recall
    assert res.final_mass_recall > 0.85
    # Stage-2 sparse attention closely matches dense output
    assert res.sparse_vs_dense_cosine > 0.90

    # Verify sparse attention weights only attend to at most top_k keys per query
    rng = np.random.default_rng(99)
    h_test = rng.standard_normal((1, 16, cfg.d_model))
    mask, _ = select_topk_causal(indexer.forward(h_test), top_k=cfg.top_k)
    _, sparse_attn = teacher.forward_sparse(h_test, mask)
    nonzeros_per_row = np.sum(sparse_attn > 0.0, axis=-1)
    assert int(np.max(nonzeros_per_row)) <= cfg.top_k


def test_dsa_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--json", "--steps", "40", "--seq-len", "16", "--top-k", "6"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["main_attention_frozen_verified"] is True
    assert payload["final_kl"] < payload["initial_kl"]
