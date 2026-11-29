from __future__ import annotations

import json

import numpy as np
import pytest

from arch_adv_2026.moe_and_hybrid import (
    DeepSeekMoEConfig,
    DeepSeekMoELayer,
    GatedDeltaNetConfig,
    GatedDeltaNetLayer,
    hybrid_memory_bytes,
    main,
    run_load_balancing_simulation,
    verify_deltanet_equivalence,
)


def test_deepseek_moe_biased_selection_with_unbiased_gates() -> None:
    cfg = DeepSeekMoEConfig(
        d_model=16,
        d_ff_routed=16,
        d_ff_shared=24,
        n_shared_experts=1,
        n_routed_experts=6,
        top_k=2,
        bias_update_speed=0.1,
        scoring_func="sigmoid",
    )
    layer = DeepSeekMoELayer(cfg, seed=7)
    rng = np.random.default_rng(8)
    x = rng.standard_normal((2, 5, cfg.d_model))

    # Force routing to experts 0 and 1 via large positive bias
    layer.router_bias = np.array([10.0, 10.0, -10.0, -10.0, -10.0, -10.0])
    y_a, m_a = layer.forward(x, update_bias=False)
    assert m_a.expert_counts[0] == 10.0 and m_a.expert_counts[1] == 10.0

    # Increasing bias further (without changing selected expert set) MUST NOT change output
    # because gating weights are computed from UNBIASED affinities s_i.
    layer.router_bias = np.array([50.0, 40.0, -50.0, -50.0, -50.0, -50.0])
    y_b, _ = layer.forward(x, update_bias=False)
    assert np.allclose(y_a, y_b, atol=1e-12)


def test_deepseek_moe_aux_loss_free_load_balancing_improves() -> None:
    cfg = DeepSeekMoEConfig(
        d_model=32,
        d_ff_routed=24,
        d_ff_shared=48,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        bias_update_speed=0.04,
    )
    _, res = run_load_balancing_simulation(config=cfg, steps=60, batch_size=8, seq_len=24, seed=31)
    assert res.router_weights_unchanged is True
    assert res.final_max_to_mean < res.initial_max_to_mean
    assert res.final_cv < res.initial_cv
    assert res.final_entropy > res.initial_entropy


def test_deepseek_moe_softmax_scoring_mode() -> None:
    cfg = DeepSeekMoEConfig(d_model=16, n_routed_experts=4, top_k=2, scoring_func="softmax")
    layer = DeepSeekMoELayer(cfg, seed=1)
    x = np.random.default_rng(2).standard_normal((2, 4, 16))
    y, metrics = layer.forward(x, update_bias=True)
    assert y.shape == (2, 4, 16)
    assert float(np.sum(metrics.expert_counts)) == 2 * 4 * 2


def test_gated_deltanet_recurrent_chunkwise_parallel_and_decode_equivalence() -> None:
    cfg = GatedDeltaNetConfig(d_model=24, n_heads=4, d_k=8, d_v=6, chunk_size=5)
    layer = GatedDeltaNetLayer(cfg, seed=43)
    rng = np.random.default_rng(44)
    # Non-divisible seq_len (17 vs chunk_size=5) to test partial final chunk
    x = rng.standard_normal((2, 17, cfg.d_model))

    out_rec, state_rec = layer.forward_recurrent(x)
    out_chk, state_chk = layer.forward_chunkwise(x, chunk_size=5)
    out_par, state_par = layer.forward_parallel(x)

    assert np.allclose(out_rec, out_chk, atol=1e-10)
    assert np.allclose(out_rec, out_par, atol=1e-10)
    assert np.allclose(state_rec.state, state_chk.state, atol=1e-10)
    assert np.allclose(state_rec.state, state_par.state, atol=1e-10)

    # Token-by-token incremental decode_step matches full recurrent pass
    state = layer.init_state(batch_size=2)
    step_outs = []
    for t in range(17):
        y_t, state = layer.decode_step(x[:, t : t + 1, :], state)
        step_outs.append(y_t)
    out_steps = np.concatenate(step_outs, axis=1)
    assert np.allclose(out_rec, out_steps, atol=1e-10)
    assert np.allclose(state_rec.state, state.state, atol=1e-10)
    assert state.tokens_seen == 17


def test_gated_deltanet_causality_and_constant_state_size() -> None:
    cfg = GatedDeltaNetConfig(d_model=24, n_heads=4, d_k=8, d_v=8, chunk_size=4)
    layer = GatedDeltaNetLayer(cfg, seed=61)
    rng = np.random.default_rng(62)
    x = rng.standard_normal((1, 12, cfg.d_model))
    x_pert = x.copy()
    x_pert[:, 6:, :] += 3.0

    y1, _ = layer.forward_chunkwise(x)
    y2, _ = layer.forward_chunkwise(x_pert)
    assert np.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-12)
    assert not np.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-4)

    res = verify_deltanet_equivalence(cfg, batch_size=2, seq_len=16, seed=71)
    assert res.max_abs_diff_chunkwise < 1e-10
    assert res.max_abs_diff_parallel < 1e-10
    assert res.max_abs_diff_state < 1e-10
    assert res.constant_state_verified is True
    assert res.state_bytes_short == 2 * cfg.n_heads * cfg.d_k * cfg.d_v * 8


def test_contract1_hybrid_memory_accounting() -> None:
    gqa_per_layer = lambda seq, bs: 2 * 8 * 128 * seq * bs * 2
    total = hybrid_memory_bytes(
        n_linear_layers=24,
        n_linear_heads=16,
        d_k=128,
        d_v=128,
        n_attn_layers=8,
        kv_attn_bytes_per_layer=gqa_per_layer,
        seq_len=4096,
        batch_size=2,
        state_dtype_bytes=4,
    )
    expected = (24 * 16 * 128 * 128 * 2 * 4) + (8 * 2 * 8 * 128 * 4096 * 2 * 2)
    assert total == expected


def test_moe_and_hybrid_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--json", "--steps", "30", "--seq-len", "16"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["moe"]["router_weights_unchanged"] is True
    assert payload["moe"]["final_max_to_mean"] < payload["moe"]["initial_max_to_mean"]
    assert payload["gated_deltanet"]["constant_state_verified"] is True
    assert payload["gated_deltanet"]["max_abs_diff_chunkwise"] < 1e-10
